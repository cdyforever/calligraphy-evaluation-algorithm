""" 数据解析模块
    解析APP端轨迹数据，匹配模板库（字库、字帖库），封装算法模块所需的输入

    作者：陈禹
    创建日期：03/10/2022
    修改日期：02/28/2023
"""
from calligraphy_evaluation.functions.preprocess.utils import copybook_dms_to_cchars_dms
from calligraphy_evaluation.functions.preprocess.db import ResourceDataBase
from calligraphy_evaluation.functions.preprocess.func import convert_structure_label
from calligraphy_evaluation.functions.preprocess.to_feat import UpdateStdFeature, db_to_eval_feat
from calligraphy_evaluation.functions.preprocess import WritingData, StdCharWritingData, StdTrackWritingData, CopybookPage
from calligraphy_evaluation.functions import AlgorithmUnknownPageIDError
from calligraphy_evaluation.functions.algorithm.match_char.match import LimitedCharOCR

import numpy as np


def reformat_stroke_relation(data):
    return data if data is None else {tuple(r[0]): r[1] for r in data}


class ParseWriting(object):
    # 单例模式，模型加载一次
    char_ocr_model = LimitedCharOCR()

    def __init__(self, eps_ratio=0.225):
        self.eps_ratio = eps_ratio  # DBSCAN的eps为：米字格对角线长度L * eps_ratio

        self.resource_db = ResourceDataBase()
        self.update_std_feature = UpdateStdFeature()

    async def get_writing_template(self, char_id):
        if char_id.startswith('#') or char_id.startswith('@'):
            std_wd = await self._get_track_control_template(char_id)
        elif char_id.startswith('&'):
            std_wd = None
        else:
            std_wd = await self._get_cchar_template(char_id)
        return std_wd

    async def _get_cchar_template(self, char_id):
        msg = await self.resource_db.get_std_writing(char_id)
        if msg is None:
            return msg
        # 旧版数据没有时间戳，因此每个点为3维；此处补齐到4维
        stroke_arrays = []
        for stroke in msg['strokes']:
            stroke = np.array(stroke)
            h, w = stroke.shape
            if w == 3:
                stroke = np.pad(stroke, ((0, 0), (0, 1)), 'constant')
            stroke_arrays.append(stroke)
        name = msg['char_id']
        strokes_label = msg['order']
        components = msg['part']
        components_label = msg['part_name']
        structure_label = convert_structure_label(msg['structure'])
        radical_info = msg['radical_data']
        feat_data = {
            'stros_seq': list(range(msg['num'])),
            'char_rect': msg['char_rect'],
            'char_focus': msg['char_focus'],
            'components': components,
            'components_rect': msg['component_rect'],
            'components_focus': msg['component_focus'],
            'stros_len': msg['stroke_len'],
            'stros_focus': msg['stroke_focus'],
            'stros_corners': msg['stroke_corner'],
            'stros_vertices': msg.get('stroke_vertex'),
            'stros_seg_ratios': msg['seg_ratios'],
            'stros_seg_radians': msg['seg_radians'],
            'stros_seg_curvs': msg['seg_curvature'],
            'stros_relation': reformat_stroke_relation(msg['stroke_relation']),
            'char_convexhull': msg.get('char_convexhull'),
            'components_convexhull': msg.get('component_convexhull')
        }
        eval_feat = db_to_eval_feat(**feat_data)
        writing_data = StdCharWritingData(stroke_norm_arrays=stroke_arrays,
                                          name=name,
                                          strokes_name=strokes_label,
                                          components=components,
                                          components_name=components_label,
                                          structure_name=structure_label,
                                          radical_info=radical_info,
                                          feature=eval_feat,
                                          optim=False)
        self.update_std_feature.update_missing_features(writing_data)
        return writing_data

    async def _get_track_control_template(self, char_id):
        msg = await self.resource_db.get_control_std_writing(char_id)
        if msg is None:
            return msg
        # 对于早期数据（无时间戳维度），填补0时间戳
        stroke_arrays = []
        for stroke in msg['strokes']:
            stroke_array = np.array(stroke)
            r, c = stroke_array.shape
            if c < 4:
                stroke_array = np.concatenate([stroke_array, np.zeros((r, 1))], axis=1)
            stroke_arrays.append(stroke_array)
        name = msg['char_id']
        writing_data = StdTrackWritingData(stroke_norm_arrays=stroke_arrays,
                                           name=name,
                                           optim=True)
        return writing_data

    async def get_copybook_page(self, page_id, load_writing_templates=True):
        msg = await self.resource_db.get_page_info(str(page_id))
        if msg is None:
            raise AlgorithmUnknownPageIDError('Unknown pageId: %s' % page_id)
        if isinstance(msg, list):
            msg = msg[0]
        page_id = msg['page_id']
        regions = msg['box_roi']
        box_size = msg['box_size']
        line_quality = msg['box_line_quality']
        interval = (msg['box_interval_h'], msg['box_interval_w'])
        regions_size = msg['size']
        regions_label = msg['row_labels']
        regions_type = msg['write_roi']
        lesson_chars = msg["lesson_char_ids"]
        invalid_pos = msg["invalid_roi"]
        book_id = msg["book_id"]
        # TODO 处理regions_label，未来会调整数据库格式
        regions_label = [region_label[:6] for region_label in regions_label]
        if load_writing_templates:
            writing_templates = await self._get_writing_template_in_copybook(regions_label)
        else:
            writing_templates = None
        copybook_page = CopybookPage(
            page_id=page_id,
            line_quality=line_quality,
            box_size=box_size,
            interval=interval,
            regions=regions,
            regions_size=regions_size,
            invalid_pos=invalid_pos,
            regions_type=regions_type,
            regions_label=regions_label,
            lesson_chars=lesson_chars,
            writing_templates=writing_templates,
            book_id=book_id,
        )
        return copybook_page

    async def _get_writing_template_in_copybook(self, regions_label):
        cchar_templates = {}
        for region_label in regions_label:
            char_id, row_start, nrow, col_start, ncol, region_idx = region_label
            if char_id not in cchar_templates.keys():
                std_wd = await self.get_writing_template(char_id)
                cchar_templates[char_id] = std_wd
        return cchar_templates

    async def copybook_dms_to_cchars_dms(self, copybook_dms):
        copybook_page = await self.get_copybook_page(copybook_dms.page_id)
        cchars_dms, cchars_pos = copybook_dms_to_cchars_dms(copybook_dms, copybook_page, eps_ratio=self.eps_ratio)
        return cchars_dms, cchars_pos, copybook_page

    def cchars_dms_to_cchars_wd(self, cchars_dms, copybook_page):
        cchars_wd = []
        box_size = copybook_page.box_size
        for cchar_dms in cchars_dms:
            # 由于算法只计算单字，因此轨迹按方格大小归一化
            cchar_wd = self.cchar_dms_to_cchar_wd(cchar_dms, box_size)
            cchars_wd.append(cchar_wd)
        return cchars_wd

    def cchar_dms_to_cchar_wd(self, cchar_dms, box_size):
        box_h, box_w = box_size
        norm_arrays = cchar_dms.normalize(box_h, box_w)
        return self.norm_arrays_to_cchar_wd(norm_arrays, optim=True)

    def cchar_dmnt_to_cchar_wd(self, cchar_dmnt):
        return self.norm_arrays_to_cchar_wd(cchar_dmnt.arrays, optim=True)

    @staticmethod
    def norm_arrays_to_cchar_wd(norm_arrays, optim=False):
        if norm_arrays:
            return WritingData(norm_arrays, optim=optim)
        else:
            return None

    @staticmethod
    def is_invalid_wd(wd):
        if wd is None or len(wd.strokes) == 0:
            return True
        else:
            return False


class ParseSingleWriting(ParseWriting):

    def __init__(self):
        super().__init__()

    async def __call__(self, dmnt, char_id=None, page_id=None, pos=None, write_type=None):
        """ 解析单格书写轨迹
            输入：
                cchar_dmnt: 坐标归一化书写轨迹
                cchar_id: 字id
                page_id: 字帖页id
                pos: 格子所在位置(col, row)
            返回：
                cchar_wd: 单字书写数据
                std_cchar_wd: 对应标准字书写数据
                std_cchar_id: 对应标准字char_id
        """
        char_wd = self.cchar_dmnt_to_cchar_wd(dmnt)
        char_wd = char_wd if not self.is_invalid_wd(char_wd) else None
        if char_id:
            std_cchar_wd = await self.get_writing_template(char_id) if char_id else None
            std_cchar_id = char_id
            if (write_type is None) and (page_id and pos):
                copybook_page = await self.get_copybook_page(page_id)
                write_type = copybook_page.query_write_type_by_position(pos)
        elif page_id and pos:
            copybook_page = await self.get_copybook_page(page_id)
            std_cchar_id, std_cchar_wd = copybook_page.query_char_template_by_position(pos)
            write_type = copybook_page.query_write_type_by_position(pos)
            if std_cchar_id is None:
                lesson_chars = copybook_page.data["lesson_chars"]
                # TODO: 处理lesson_chars为空或兼容空
                std_cchar_id = self.char_ocr_model(char_wd.mat, lesson_chars, top=1)[0]
                std_cchar_wd = await self.get_writing_template(std_cchar_id) if std_cchar_id else None
        else:
            std_cchar_id, std_cchar_wd = None, None
        return char_wd, std_cchar_wd, std_cchar_id, write_type


class ParseCopybookWriting(ParseWriting):

    def __init__(self, eps_ratio=0.225):
        super().__init__(eps_ratio)

    async def __call__(self, copybook_dms):
        """ 解析字帖页书写轨迹
            输入：
                copybook_dms: 字帖页全量点阵笔划
            返回：
                cchars_pos: 单字书写位置列表
                cchars_wd: 单字书写数据列表
                std_cchars_wd: 对应标准字书写数据列表
                std_cchars_id: 对应标准字char_id列表
        """
        cchars_dms, cchars_pos, copybook_page = await self.copybook_dms_to_cchars_dms(copybook_dms)
        cchars_wd = self.cchars_dms_to_cchars_wd(cchars_dms, copybook_page)
        cchars_pos, cchars_wd = self._filter_invalid_cchars_wd(cchars_pos, cchars_wd)

        std_cchars_wd = []
        std_cchars_id = []
        write_types = []
        for pos in cchars_pos:
            std_cchar_id, std_cchar_wd = copybook_page.query_char_template_by_position(pos)
            std_cchars_wd.append(std_cchar_wd)
            std_cchars_id.append(std_cchar_id)
            write_types.append(copybook_page.query_write_type_by_position(pos))
        return cchars_pos, cchars_wd, std_cchars_wd, std_cchars_id, write_types

    def _filter_invalid_cchars_wd(self, cchars_pos, cchars_wd):
        new_cchars_pos = []
        new_cchars_wd = []
        for cchar_pos, cchar_wd in zip(cchars_pos, cchars_wd):
            if self.is_invalid_wd(cchar_wd):
                cchar_wd = None
            new_cchars_pos.append(cchar_pos)
            new_cchars_wd.append(cchar_wd)
        return new_cchars_pos, new_cchars_wd


if __name__ == '__main__':
    import asyncio

    loop = asyncio.get_event_loop()

    pw = ParseWriting()

    # std = loop.run_until_complete(pw.get_writing_template('@a-0'))
    # # std.img.show()
    # # print(len(std.strokes))
    # for stroke in std.strokes:
    #     stroke.img.show()

    cp = loop.run_until_complete(pw.get_copybook_page('4BkcRZ008'))
    print(cp.book_id)
    print(cp.font_matrices[0])
    print(cp.region_type_matrices[0])
    print(cp.invalid_pos)


