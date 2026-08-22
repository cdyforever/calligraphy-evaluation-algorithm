import copy
import math
import numpy as np

from calligraphy_evaluation.functions.utils.geom_func import get_points_center


class DotMatStrokes(object):
    """ 点阵笔划(dms)
        我们关注由起点到终点的一段轨迹，即笔划。因此，数据的最小单位是stroke，而非point
    """
    def __init__(self, arrays, page_id=None, paper_type=None,
                 offset_y=0, offset_x=0):
        self._arrays = arrays  # 点阵笔划轨迹 [y, x, press]
        self._page_id = page_id
        self._paper_type = paper_type
        # 当前轨迹偏移
        self._offset_y = offset_y
        self._offset_x = offset_x
        self._center = _get_stroke_center(self._arrays)

    def shift(self, y, x):
        for array in self._arrays:
            array[:, 0] += y
            array[:, 1] += x
        self._offset_y += y
        self._offset_x += x
        return self

    def normalize(self, region_h, region_w):
        arrays = copy.deepcopy(self._arrays)
        norm_arrays = []
        for array in arrays:
            array[:, 0] /= region_h
            array[:, 1] /= region_w
            norm_arrays.append(array)
        return norm_arrays

    def to_dmnt(self):
        pass

    @property
    def center(self):
        return self._center

    @property
    def arrays(self):
        return self._arrays

    @property
    def page_id(self):
        return self._page_id

    @property
    def paper_type(self):
        return self._paper_type

    @property
    def offset(self):
        return self._offset_y, self._offset_x


class DotMatNormTrack(object):
    """ 点阵相对轨迹(dmnt) """
    def __init__(self, arrays):
        self._arrays = [np.array(arr) for arr in arrays]
        self._center = _get_stroke_center(self._arrays) if len(self._arrays) else None

    def to_dms(self):
        pass

    @property
    def center(self):
        return self._center

    @property
    def arrays(self):
        return self._arrays


def _get_stroke_center(arrays):
    all_point = np.concatenate([array for array in arrays], axis=0)
    return get_points_center(all_point[:, :2])


class CopybookTemplate(object):

    def __init__(self,
                 regions: tuple,  # 区域xywh（像素）
                 box_size: tuple,  # 方格尺寸（像素）
                 line_quality: float,  # 线宽（像素）
                 interval: tuple,  # 行列间距（像素）
                 regions_size: tuple,  # 区域及区域方格行列数（nr, nc）
                 invalid_pos: tuple = None,  # 无效方格位置
                 other_regions: tuple = None,  # 其他可点击区域
                 regions_type: dict = None,  # 练习类型（生字、句子等）所包含区域
                 ):
        self.regions = regions
        self.box_h, self.box_w = box_size
        self._line_quality = line_quality
        self.h_interval, self.w_interval = interval
        self.regions_size = regions_size
        self.invalid_pos = invalid_pos
        self.other_regions = other_regions
        # 保留regions左上角起点，按regions_size更新regions右下角终点
        self.regions = self._get_regions()
        self.regions_type = regions_type
        self._region_type_matrices = None

    def _get_regions(self):
        regions = []
        for i, (region, region_size) in enumerate(zip(self.regions, self.regions_size)):
            H, C = region_size
            x1, y1, _, _ = region  # 区域起点
            _, _, x2, y2 = self.query_region_by_position((i, H - 1, C - 1))  # 区域终点
            w, h = x2 - x1, y2 - y1
            regions.append((x1, y1, w, h))
        return tuple(regions)

    def _get_region_type_matrices(self):
        matrix = []
        for region_size in self.regions_size:
            nrow, ncol = region_size
            matrix.append(np.asarray([[None] * ncol for _ in range(nrow)]))
        if self.regions_type:
            for wt, scopes in self.regions_type.items():
                for scope in scopes:
                    row_start, nrow, col_start, ncol, region_idx = scope
                    matrix[region_idx][row_start: row_start + nrow, col_start: col_start + ncol] = wt
        return matrix

    @property
    def box_size(self):
        return self.box_h, self.box_w

    @property
    def line_quality(self):
        return int(round(self._line_quality))

    @property
    def interval(self):
        return self.h_interval, self.w_interval

    @property
    def region_type_matrices(self):
        if self._region_type_matrices is None:
            self._region_type_matrices = self._get_region_type_matrices()
        return self._region_type_matrices

    @property
    def data(self):
        return {
            'regions': self.regions,
            'box_size': self.box_size,
            'line_quality': self._line_quality,
            'interval': self.interval,
            'regions_size': self.regions_size,
            'invalid_pos': self.invalid_pos,
            'other_regions': self.other_regions
        }

    def query_position_by_point(self, point):
        """ 按“像素点的坐标”查询“所属板块及其行列” """
        region_idx = None
        y, x = point
        for idx, rect in enumerate(self.regions):
            rect_x, rect_y, rect_w, rect_h = rect
            if rect_x <= x <= rect_x + rect_w and rect_y <= y <= rect_y + rect_h:
                region_idx = idx
        if region_idx is None:
            return None, None, None
        else:
            region = self.regions[region_idx]
            start_x, start_y, _, _ = region
            row = math.floor((y - start_y) / (self.box_h + self._line_quality + self.h_interval))
            col = math.floor((x - start_x) / (self.box_w + self._line_quality + self.w_interval))
            return region_idx, row, col

    def query_region_by_position(self, position):
        """ 按“米字格的行列”查询“米字格像素区域” """
        region_idx, row, col = position
        start_x, start_y, _, _ = self.regions[region_idx]
        y1 = start_y + row * (self.box_h + self._line_quality + self.h_interval)
        x1 = start_x + col * (self.box_w + self._line_quality + self.w_interval)
        y2 = y1 + self.box_h + 2 * self._line_quality - 1
        x2 = x1 + self.box_w + 2 * self._line_quality - 1
        x1, y1, x2, y2 = [int(round(n)) for n in [x1, y1, x2, y2]]
        return x1, y1, x2, y2

    def query_write_type_by_position(self, position):
        if self._region_type_matrices is None:
            self._region_type_matrices = self._get_region_type_matrices()
        region_idx, row, col = position
        matrix = self._region_type_matrices[region_idx]
        R, C = matrix.shape
        if 0 <= row < R and 0 <= col < C:
            return matrix[row, col]
        else:
            return None

    def query_other_region(self, i):
        if self.other_regions is None or i >= len(self.other_regions):
            return None
        else:
            return self.other_regions[i]

    def to_page(self,
                regions_label: list = None,
                page_id: str = None,
                writing_templates: dict = None):
        return CopybookPage(
            line_quality=self._line_quality,
            box_size=self.box_size,
            interval=(self.h_interval, self.w_interval),
            regions=self.regions,
            regions_size=self.regions_size,
            invalid_pos=self.invalid_pos,
            other_regions=self.other_regions,
            regions_label=regions_label,
            page_id=page_id,
            writing_templates=writing_templates
        )


# 多个常用标点符号连续出现时，摆放到同一个方格中
# 不同种类的符号，摆放的偏移方向
PunctuationAlignment = {
    '”': 'top', '“': 'top', '’': 'top', '‘': ' top', "'": 'top', '"': 'top',
    '！': 'bot', '？': 'bot', '!': 'bot', '?': 'bot', '（': 'mid', '）': 'mid', '(': 'mid', ')': 'mid',
    '，': 'bot', '。': 'bot', '、': 'bot', '；': 'bot', '：': 'bot',
    ',': 'bot', '.': 'bot', ';': 'bot', ':': 'bot',
}
PUNCTUATION = set(PunctuationAlignment.keys())

# font_matrix标记
TEXT_SKIP = '#'  # 跳过，空char_id
TEXT_INVALID = '%'  # 空白区域，不参与书写
TEXT_PUNC = '&'  # 复合符号


class CopybookPage(CopybookTemplate):

    def __init__(self,
                 regions: tuple,  # 区域xywh（像素）
                 box_size: tuple,  # 方格尺寸（像素）
                 line_quality: float,  # 线宽（像素）
                 interval: tuple,  # 行列间距（像素）
                 regions_size: tuple,  # 区域及区域方格行列数（nr, nc）
                 invalid_pos: tuple = None,  # 无效方格位置
                 other_regions: tuple = None,  # 其他可点击区域
                 regions_type: dict = None,  # 练习类型（生字、句子等）所包含区域
                 regions_label: list = None,
                 lesson_chars: list = None,
                 page_id: str = None,
                 writing_templates: dict = None,
                 book_id: str = None):
        _invalid_pos, _regions_label = self._get_invalid_pos_from_regions_label(regions_label)
        if isinstance(invalid_pos, tuple) or isinstance(invalid_pos, list):
            invalid_pos = tuple(list(invalid_pos) + _invalid_pos)
        else:
            invalid_pos = tuple(_invalid_pos)
        super(CopybookPage, self).__init__(regions=regions,
                                           box_size=box_size,
                                           line_quality=line_quality,
                                           interval=interval,
                                           regions_size=regions_size,
                                           invalid_pos=invalid_pos,
                                           other_regions=other_regions,
                                           regions_type=regions_type)
        self.page_id = page_id  # 点阵页码
        self.regions_label = regions_label
        self.lesson_chars = lesson_chars
        self.clean_regions_label = _regions_label
        self.writing_templates = writing_templates
        self.book_id = book_id
        self._font_matrices = None

    @staticmethod
    def _get_invalid_pos_from_regions_label(regions_label):
        invalid_pos, clean_regions_label = [], []
        for char_id, srow, nrow, scol, ncol, ridx in regions_label:
            if char_id == TEXT_INVALID:
                for i in range(nrow):
                    for j in range(ncol):
                       invalid_pos.append([ridx, srow + i, scol + j])
            else:
                clean_regions_label.append((char_id, srow, nrow, scol, ncol, ridx))
        return invalid_pos, clean_regions_label

    @property
    def font_matrices(self):
        if self._font_matrices is None:
            self._font_matrices = self._get_font_matrices()
        return self._font_matrices

    @property
    def data(self):
        return {
            'regions': self.regions,
            'box_size': self.box_size,
            'line_quality': self.line_quality,
            'interval': self.interval,
            'regions_size': self.regions_size,
            'invalid_pos': self.invalid_pos,
            'other_regions': self.other_regions,
            'page_id': self.page_id,
            'regions_label': self.clean_regions_label,
            'lesson_chars': self.lesson_chars,
            'book_id': self.book_id
        }

    def query_char_template_by_position(self, position):
        if self._font_matrices is None:
            self._font_matrices = self._get_font_matrices()
        region_idx, row, col = position
        font_matrix = self._font_matrices[region_idx]
        R, C = font_matrix.shape
        if 0 <= row < R and 0 <= col < C:
            cchar_id = font_matrix[row, col]
            if self.writing_templates is None:
                cchar_wd = None
            else:
                cchar_wd = self.writing_templates.get(cchar_id, None)
            return cchar_id, cchar_wd
        else:
            return None, None

    def _get_font_matrices(self):
        matrix = []
        for region_size in self.regions_size:
            nrow, ncol = region_size
            matrix.append(np.asarray([[None] * ncol for _ in range(nrow)]))
        if self.regions_label:
            for region_label in self.regions_label:
                char_id, row_start, nrow, col_start, ncol, region_idx = region_label
                if char_id != TEXT_SKIP:  # TEXT_INVALID，表示不覆盖已有char_id
                    if char_id in PUNCTUATION:
                        for i in range(nrow):
                            for j in range(ncol):
                                cur_char_id = matrix[region_idx][row_start + i, col_start + j]
                                if cur_char_id is None:
                                    matrix[region_idx][row_start + i, col_start + j] = TEXT_PUNC + char_id
                                elif cur_char_id.startswith(TEXT_PUNC):
                                    matrix[region_idx][row_start + i, col_start + j] = cur_char_id + char_id
                                else:
                                    matrix[region_idx][row_start + i, col_start + j] = char_id
                    else:
                        matrix[region_idx][row_start: row_start + nrow, col_start: col_start + ncol] = char_id
        return matrix

    def to_template(self):
        return CopybookTemplate(
            line_quality=self.line_quality,
            box_size=self.box_size,
            interval=(self.h_interval, self.w_interval),
            regions=self.regions,
            regions_size=self.regions_size,
            invalid_pos=self.invalid_pos,
            other_regions=self.other_regions,
        )
