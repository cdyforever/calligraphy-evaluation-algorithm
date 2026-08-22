

from calligraphy_evaluation.functions.preprocess import CopybookTemplate, TEXT_SKIP, TEXT_INVALID, PunctuationAlignment
from calligraphy_evaluation.functions.utils.gen_grid import CopybookGridGenerator

from PIL import Image
import numpy as np
from collections import defaultdict
from enum import Enum, unique
import pandas as pd
from tqdm import tqdm
import os
import json
from functools import partial
import shortuuid


@unique
class ScopeType(Enum):
    none = 1
    char = 2
    word = 3
    sentence = 4
    poetry = 5
    motto = 6
    enhancement = 7
    empty = 8


TEXT_FILTERED = ' '
TEXT_SPACE = '_'


class EnteringClassesPageGenerator(object):

    def __init__(self,
                 font_path: str,
                 font_margin: float,
                 line_color: tuple,
                 box_color: tuple,
                 regions,  # 区域xywh（像素）
                 box_size,  # 方格尺寸（像素）
                 line_quality,  # 线宽（像素）
                 interval,  # 行列间距（像素）
                 regions_size,  # 区域及区域方格行列数（i, r, c）
                 invalid_pos: list = None,  # 无效方格位置
                 other_regions: list = None,  # 其他可点击区域
                 ):
        self.cgg = CopybookGridGenerator(font_path=font_path, font_margin=font_margin)
        self.cb_temp = CopybookTemplate(
            regions, box_size, line_quality, interval, regions_size, invalid_pos, other_regions)
        self.line_color = line_color
        self.box_color = box_color
        self.bleed_line_mm = 3  # 出血线宽度，用于计算铺码后的点阵坐标系原点
        self._parse_func_map = {
            ScopeType.none: self._parse_none_scope,
            ScopeType.char: self._parse_char_scope,
            ScopeType.word: self._parse_word_scope,
            ScopeType.empty: self._parse_empty_scope,
        }

    def __call__(self, bg, data: list, anchor_info: list = None, page_id: str = None):
        # TODO: scope覆盖校验
        # TODO: 参数合规校验
        if isinstance(bg, Image.Image):
            W, H = bg.size
            bg = bg.convert('RGBA')
        else:
            H, W = bg
        scope_map = defaultdict(list)  # 每种区域类型的覆盖范围
        button_labels = []
        draw_labels, draw_colors, region_labels = [], [], []
        for scope_type, kargs in data:
            scope_map[scope_type].append(kargs['scope'])
            parse_func = self._parse_func_map[ScopeType[scope_type]]
            dl, dc, rl = parse_func(**kargs)
            draw_labels.extend(dl)
            draw_colors.extend(dc)
            region_labels.extend(rl)
            # if scope_type == 'char':
            #     button_labels.extend([label[0] for label in rl if label[0] != TEXT_INVALID])
        page = self._draw_page((H, W), draw_labels, draw_colors, anchor_info, page_id)
        if isinstance(bg, Image.Image):
            bg.paste(page, (0, 0), page)
            page = bg
        db_data = self._get_db_data(region_labels, scope_map, button_labels)
        return page, db_data

    def _draw_page(self, size, draw_labels: list, draw_colors: list, anchor_info: list, page_id: str):
        h, w = size
        color_map = self.map_label_to_pos(draw_colors)
        cb_page = self.cb_temp.to_page(regions_label=draw_labels, page_id=page_id)
        canvas = self.cgg(canvas_size=(h, w),
                          copybook_page=cb_page,
                          punctuation_map={},
                          color_map=color_map,
                          box_color=self.box_color,
                          line_color=self.line_color,
                          anchor_info=anchor_info,
                          guidelines='c')
        canvas = Image.fromarray(canvas)
        return canvas

    def _get_db_data(self, region_labels: list, scope_map, button_labels=None):
        temp_data = self.cb_temp.data
        # # 铺码平台会默认考虑出血线，原点为原图(3mm, 3mm)处
        # temp_data['regions'] = [[v - mm2pix(self.bleed_line_mm) for v in region[:2]] + list(region[2:])
        #                         for region in temp_data['regions']]
        temp_data['regions'] = temp_data['regions']
        cb_temp = CopybookTemplate(**temp_data)
        filtered_labels = []
        for label in region_labels:
            if label[0] != TEXT_SKIP:
                filtered_labels.append(label)
        cb_page = cb_temp.to_page(regions_label=filtered_labels)
        db_data = cb_page.data
        db_data['scope_map'] = scope_map
        db_data['button_label'] = button_labels
        return db_data

    @staticmethod
    def _parse_empty_scope(scope: tuple):
        srow, nrow, scol, ncol, ridx = scope
        draw_labels = [(TEXT_INVALID, srow, nrow, scol, ncol, ridx)]
        draw_colors = []
        region_labels = []
        return draw_labels, draw_colors, region_labels

    @staticmethod
    def _parse_none_scope(scope: tuple, char_id: str, color: tuple = None):
        """ 普通格式填字，若color==None，则不绘制汉字
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                char_id:
                color
        """
        srow, nrow, scol, ncol, ridx = scope
        draw_labels = [(char_id, srow, nrow, scol, ncol, ridx)] if color else []
        draw_colors = [(color, srow, nrow, scol, ncol, ridx)] if color else []
        region_labels = [(char_id, srow, nrow, scol, ncol, ridx)]
        return draw_labels, draw_colors, region_labels

    @staticmethod
    def _parse_char_scope(scope: tuple, char_id: str, text: str, color: tuple):
        """ 生字格式填字，区域内第一行绘制汉字，其它区域不绘制
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                char_id:
                color:
                example: 第一个字是否为例字
        """
        srow, nrow, scol, ncol, ridx = scope
        n_invalid = 3
        len_text = len(text)
        if nrow >= 1 and ncol >= n_invalid:
            text_start = ncol - 2 * len_text
            draw_labels = [(char_id, srow, 1, n_invalid, 1, ridx),
                           (TEXT_INVALID, srow, nrow, 0, n_invalid, ridx),
                           ]
            draw_colors = [(color, srow, 1, n_invalid, 1, ridx)]
            region_labels = [(char_id, srow, nrow, n_invalid, text_start - n_invalid, ridx),
                             (TEXT_INVALID, srow, nrow, 0, n_invalid, ridx)]
            for i, char_id in enumerate(text):
                draw_labels.append((char_id, srow, 1, text_start + i, 1, ridx))
                draw_colors.append((color, srow, 1, text_start + i, 1, ridx))
                region_labels.append((char_id, srow, 1, text_start + i, 1, ridx))
                region_labels.append((char_id, srow, 1, text_start + i + len_text, 1, ridx))
        else:
            draw_labels, draw_colors, region_labels = [], [], []
        return draw_labels, draw_colors, region_labels

    def _parse_word_scope(self, scope: tuple, texts: list, color_1: tuple, color_2: tuple):
        """ 组词格式填字，汉字顺序排列，不同词语颜色交替
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                texts: 词语列表
                color_1:
                color_2:
        """
        # 组词区颜色相互交替
        box_counter = BoxCounter(self.cb_temp.regions_size[0][1])
        srow, nrow, scol, ncol, ridx = scope
        draw_labels, draw_colors, region_labels = [], [], []
        for k, word in enumerate(texts):
            color = color_2 if k % 2 else color_1
            for char_id in word:
                box_counter(char_id)
                cnt = box_counter.idx
                irow = cnt // ncol
                if irow < nrow:  # 超出scope范围部分不记录
                    row = srow + irow
                    col = scol + cnt % ncol
                    draw_labels.append((char_id, row, 1, col, 1, ridx))
                    draw_colors.append((color, row, 1, col, 1, ridx))
                    region_labels.append((char_id, row, 1, col, 1, ridx))
        return draw_labels, draw_colors, region_labels

    @staticmethod
    def map_label_to_pos(labels):
        res = defaultdict(list)
        for label in labels:
            mark, srow, nrow, scol, ncol, ridx = label
            for r in range(nrow):
                for c in range(ncol):
                    res[mark].append((ridx, srow + r, scol + c))
        return res


class EnteringClassesBookGenerator(object):
    series = shortuuid.ShortUUID().random(6)
    p = 0

    def __init__(self, save_dir='进课堂样书'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        self.canvas_size = [3508, 2480]
        self.line_quality = 1.364
        self.box_size = (164, 164)
        self.interval = (171.261, 0)
        self.regions = [[248, 388, 3000, 3000]]
        self.R = 9
        self.C = 12
        self.anchor_info = [{'scope': (i * 3, 3, 0, self.C, 0),
                             'qr_pos': ('O', (126, 126)),
                             'anchor': (3, (108, 27, 120, 255))} for i in range(self.R // 3)]

        self.regions_size = [[self.R, self.C]]
        self.cpg = EnteringClassesPageGenerator(
            # draw
            font_path='../zkj20230517.ttf',
            font_margin=0.09,
            line_color=(147, 149, 152, 179),
            box_color=(35, 31, 32, 255),
            # page template
            regions=self.regions,  # 区域xywh（像素）
            box_size=self.box_size,  # 方格尺寸（像素）
            line_quality=self.line_quality,  # 线宽（像素）
            interval=self.interval,  # 行列间距（像素）
            regions_size=self.regions_size,  # 区域及区域方格行列数（i, r, c）
        )
        self.pages_info = []
        self.pages_id = []
        self.cur_page_info = []
        self.cur_scope = []
        self.cur_page_id = self.gen_page_id()
        self.lesson_scope_map = defaultdict(partial(defaultdict, list))  # 每一课，包含哪几页，每页有哪些区域
        self.lesson_title_map = {}
        self.lesson_idx = 0
        self.cur_row = 0

        self.func_map = {
            '生字': self.add_base_page_info,
            '词语': self.add_words_page_info,
            '空行': self.add_empty_row_info,
        }

    def use_new_page(self, enforce=False):
        # TODO: 非换行，记录课程区域映射
        if len(self.cur_page_info) or enforce:
            self.use_new_lesson()
            self.pages_info.append(self.cur_page_info)
            self.pages_id.append(self.cur_page_id)
            self.cur_page_info = []
            self.cur_row = 0
            self.cur_page_id = self.gen_page_id()

    def use_new_lesson(self):
        for scope in self.cur_scope:
            self.lesson_scope_map[self.lesson_idx][self.cur_page_id].append(scope)
        self.cur_scope = []

    def gen_page_id(self):
        page_id = self.series + str(self.p).zfill(3)
        self.p += 1
        return page_id

    def __call__(self, excel_path, to_pdf=False):
        data = pd.read_excel(excel_path)
        title = ''.join(os.path.basename(excel_path).split('.')[:-1])
        image_dir = os.path.join(self.save_dir, title, 'image')
        json_dir = os.path.join(self.save_dir, title, 'json')
        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(json_dir, exist_ok=True)

        self.cur_lesson = self.lesson_idx
        for i, msg in data.iterrows():
            if self.cur_lesson != msg['lesson_idx']:
                if i != 0:
                    self.use_new_lesson()
                self.cur_lesson = msg['lesson_idx']
                self.lesson_idx += 1
                self.lesson_title_map[self.lesson_idx] = msg['lesson_title']
            if msg['temp'] in ['生字', '词语', '空行']:
                func = self.func_map[msg['temp']]
                func(msg)
        self.use_new_page()
        self.use_new_lesson()
        cnt = 0
        rgb_pages = []
        for page_data in tqdm(self.pages_info):
            page, db_data = self.cpg(self.canvas_size, page_data, anchor_info=self.anchor_info, page_id=self.pages_id[cnt])
            page.save(os.path.join(image_dir, '%s.png' % self.pages_id[cnt]), quality=100)
            with open(os.path.join(json_dir, '%s.json' % self.pages_id[cnt]), 'w', encoding='utf-8') as f:
                json.dump(db_data, f, indent=2, ensure_ascii=False)
            page_np = np.asarray(page)
            page_np[(page_np[:, :] == np.array([0, 0, 0, 0])).all(axis=2)] = [255, 255, 255, 255]
            page = Image.fromarray(page_np)
            rgb_pages.append(page.convert('RGB'))
            cnt += 1
        rgb_pages[0].save(os.path.join(self.save_dir, title, 'all_images.pdf'), 'PDF',
                          resolution=300.0, append_images=rgb_pages[1:], save_all=True)
        with open(os.path.join(self.save_dir, title, 'lesson_scope.json'), 'w', encoding='utf-8') as f:
            json.dump(self.lesson_scope_map, f, indent=2, ensure_ascii=False)

        self.lesson_scope_map = defaultdict(partial(defaultdict, list))  # 每一课，包含哪几页，每页有哪些区域
        self.lesson_title_map = {}
        self.lesson_idx = 0
        self.pages_info = []
        self.cur_page_info = []
        self.cur_row = 0

    def add_empty_row_info(self, msg):
        nrow = 1
        if (self.cur_row + nrow - 1) >= self.R:
            self.use_new_page()
        scope = (self.cur_row, nrow, 0, self.C, 0)
        self.cur_page_info.append(
            ('empty', {'scope': scope})
        )
        self.cur_scope.append(scope)
        self.cur_row += nrow
        if self.cur_row >= self.R:
            self.use_new_page()

    def add_base_page_info(self, msg):
        nrow = 1
        color = (241, 115, 172, 255)
        content = msg['content']
        content = content.split('$')
        char_id = content[0]
        word = '' if len(content) <= 1 else content[1]
        char_id = self.filter_word(char_id, is_char=True)
        word = self.filter_word(word)
        if (self.cur_row + nrow - 1) >= self.R:
            self.use_new_page()
        scope = (self.cur_row, nrow, 0, self.C, 0)
        self.cur_page_info.append(
            ('char', {'scope': scope, 'char_id': char_id, 'text': word, 'color': color})
        )
        self.cur_scope.append(scope)
        self.cur_row += nrow
        if self.cur_row >= self.R:
            self.use_new_page()

    def add_words_page_info(self, msg):
        box_counter = BoxCounter(self.C)
        color1 = (220, 150, 150, 255)
        color2 = (241, 115, 172, 255)
        content = msg['content']
        words = content.split('#')
        idx, texts = 0, []
        while words:
            word = words[0]
            remain = ''
            text = ''
            for i, char_id in enumerate(self.filter_word(word)):
                box_counter(char_id)
                idx = box_counter.idx
                row = (idx // self.C + self.cur_row)
                if row >= self.R:
                    texts.append(text)
                    text = ''
                    scope = (self.cur_row, self.R - self.cur_row, 0, self.C, 0)
                    self.cur_page_info.append(
                        ('word', {'scope': (self.cur_row, self.R - self.cur_row, 0, self.C, 0),
                                  'texts': texts, 'color_1': color1, 'color_2': color2}))
                    self.cur_scope.append(scope)
                    self.use_new_page()
                    remain = self.filter_word(word)[i:]
                    box_counter = BoxCounter(self.C)
                    idx, texts = box_counter.idx, []
                    box_counter(char_id)
                    idx = box_counter.idx
                    break
                else:
                    text += char_id
            if text:
                texts.append(text)
            words = [remain] + words[1:] if remain else words[1:]
        col = idx % self.C
        row = (idx // self.C + self.cur_row)
        row = row + 1 if col else row
        scope = (self.cur_row, row - self.cur_row, 0, self.C, 0)
        self.cur_page_info.append(
            ('word', {'scope': (self.cur_row, row - self.cur_row, 0, self.C, 0),
                      'texts': texts, 'color_1': color1, 'color_2': color2}))
        self.cur_scope.append(scope)
        self.cur_row = row
        if self.cur_row >= self.R:
            self.use_new_page()

    @staticmethod
    def filter_word(word, is_char=False):
        new_word = ''
        for char in word:
            if char == TEXT_FILTERED:
                char = ''
            elif char == TEXT_SPACE and not is_char:
                char = ' '
            new_word += char
        return new_word


class BoxCounter(object):

    def __init__(self, C: int):
        self._C = C
        self._cnt = 0
        self._punc_end = False

    def __call__(self, char_id):
        in_rear = False
        if char_id in PunctuationAlignment.keys():
            if self._cnt % self._C == 0 and self._cnt != 0:
                in_rear = True
            elif not self._punc_end:
                self._cnt += 1
            self._punc_end = True
        else:
            self._cnt += 1
            self._punc_end = False
        return in_rear

    @property
    def idx(self):
        return self._cnt - 1


if __name__ == "__main__":

    # content_dir = '../字帖内容删减版'
    #
    # for file in tqdm(files):
    #     excel_path = os.path.join(content_dir, file)
    #     if os.path.exists(excel_path):
    #         dzc = CanPointZNXZCopybookGenerator()
    #         dzc(excel_path, to_pdf=True)
    #         del dzc

    dzc = EnteringClassesBookGenerator()

    content = [
        # '拼音demo.xlsx',
        
        '一上.xlsx',
        # '二上.xlsx',
        # '五上.xlsx',
        # '六上.xlsx',
    ]
    for c in content:
        dzc('内容/%s' % c, to_pdf=True)

