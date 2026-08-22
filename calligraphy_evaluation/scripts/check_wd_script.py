""" 笔画关系检查工具
    用来检查标准字的笔画关系细节是否正确
    输出内容包括：
        1.笔画轨迹json
        2.书写完整图片jpg
        3.每两笔间的笔画关系excel

    作者：陈禹
    创建日期：09/08/2022
"""

from calligraphy_evaluation.functions.label import STROKE_BIRElAT_LABEL, LABEL_TO_TEXT
from calligraphy_evaluation.core import EvaluateSingleNormWriting, WritingData
from calligraphy_evaluation.functions.algorithm import MatchStroke, GetStrokesRelation
from calligraphy_evaluation.functions.preprocess import DotMatNormTrack
from calligraphy_evaluation.functions.preprocess.parser import ParseWriting, ParseSingleNormWriting
from calligraphy_evaluation.functions.preprocess.utils import sdk_data_to_dms, dmnt_to_nsd, get_components_writing_data
from calligraphy_evaluation.functions.utils.geom_func import detach_pix_from_mat, get_box
from calligraphy_evaluation.functions.utils.to_excel import ExcelWorkBook
from calligraphy_evaluation.functions.utils.drawer import TTFImageGenerator, TrackDrawer
from calligraphy_evaluation.config import MODEL_DIR
from calligraphy_evaluation.resource.dynamic.databases import UserCharRecordDatabases, UserCharRecord

import os
import json
import asyncio
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from collections import defaultdict

loop = asyncio.get_event_loop()


def load_app_data_json(file_path):
    with open(file_path, 'r') as f:
        app_data = json.load(f)
    return app_data


class CheckStrokesRelation(object):
    """ 笔画关系是视检工具 """

    def __init__(self, font_path='zkj20230517.ttf', save_dir='../../../scripts_output/check_strokes_relation'):
        self.save_dir = save_dir
        self.back_color = (238, 180, 180)
        self.font_color = (51, 153, 255)

        self.ttf_gen = TTFImageGenerator(font_path)
        self.std_ttf_gen = TTFImageGenerator('simkai.ttf')

        self.pcw = ParseWriting()
        self.gsr = GetStrokesRelation()
        self.match_stroke = MatchStroke(model_dir=MODEL_DIR)

        self.cnt = {}
        os.makedirs(self.save_dir, exist_ok=True)

    def __call__(self, stroke_arrays, save_path, char_id=None):
        char_wd = self.pcw.cchar_dmnt_to_cchar_wd(DotMatNormTrack(stroke_arrays))
        if char_id:
            std_char_wd = loop.run_until_complete(self.pcw.get_writing_template(char_id=char_id))
            if std_char_wd is None:
                row_dicts = self._get_row_dicts(char_wd, char_id=char_id)
                self._save_into_excel(row_dicts, save_path)
            else:
                if len(char_wd.strokes) == len(std_char_wd.strokes):
                    components = std_char_wd.components
                    strokes_seq = [pair[1] for pair in self.match_stroke(char_wd, std_char_wd)]
                    row_dicts = self._get_row_dicts(char_wd, strokes_seq, components, char_id)
                else:
                    row_dicts = self._get_row_dicts(char_wd, char_id=char_id)
                self._save_into_excel(row_dicts, save_path, std_char_wd.feature.strokes_relation)
        else:
            row_dicts = self._get_row_dicts(char_wd, char_id=char_id)
            self._save_into_excel(row_dicts, save_path)

    def _save_into_excel(self, row_dicts, save_path: str, std_srel=None):
        self.excel_wb = ExcelWorkBook()
        sheet = self.excel_wb.create_sheet('笔画关系')
        self.excel_wb.add_header(sheet,
                                 ['笔迹图', '原图', '标准图', '笔画索引', '笔画关系', '离', '连', '切', '交', '未知'])
        for i, info_dict in enumerate(row_dicts):
            labels = info_dict['label']
            word = LABEL_TO_TEXT['stroke_relation'][STROKE_BIRElAT_LABEL[labels[0]]]
            sidx = info_dict['sidx']
            mat = Image.fromarray(info_dict['mat'])
            src = Image.fromarray(info_dict['src'])
            std = Image.fromarray(info_dict['std'])
            row = i + 2  # excel索引从1开始算，其中第1行存放表头
            self.excel_wb.add_img(sheet, mat, row, 'A')
            self.excel_wb.add_img(sheet, src, row, 'B')
            self.excel_wb.add_img(sheet, std, row, 'C')
            self.excel_wb.add_text(sheet, sidx, row, 'D', True)
            self.excel_wb.add_text(sheet, word, row, 'E', True)
            if std_srel is None:
                self.excel_wb.add_text(sheet, '1', row, chr(ord('E') + labels[0]), True)
            else:
                if sidx in std_srel.keys():
                    labels = std_srel[sidx]
                elif sidx[::-1] in std_srel.keys():
                    labels = std_srel[sidx[::-1]]
            for label in labels:
                self.excel_wb.add_text(sheet, '1', row, chr(ord('E') + label), True)
        if not save_path.endswith('.xlsx'):
            save_path += '.xlsx'
        self.excel_wb.save(save_path)

    def _get_row_dicts(self, char_wd, strokes_seq=None, components=None, char_id=None):
        self.relation_graph = self.gsr(char_wd)
        char_id = char_id if char_id else ' '
        row_dicts = []
        if components:
            for comp in components:
                n = len(comp)
                for i in range(n):
                    for j in range(i + 1, n):  # 忽略与自身的关系
                        if strokes_seq:
                            sidx_a, sidx_b = strokes_seq[comp[i]], strokes_seq[comp[j]]
                        else:
                            sidx_a, sidx_b = comp[i], comp[j]
                        row_dicts.append({
                            'sidx': (sidx_a, sidx_b),
                            'label': self._get_label(sidx_a, sidx_b),
                            'mat': self._get_img_mat(char_wd, sidx_a, sidx_b),
                            'src': self.ttf_gen(char_id),
                            'std': self.std_ttf_gen(char_id)
                        })
        else:
            n = len(char_wd.strokes)
            for i in range(n):
                for j in range(i + 1, n):
                    row_dicts.append({
                        'sidx': (i, j),
                        'label': self._get_label(i, j),
                        'mat': self._get_img_mat(char_wd, i, j),
                        'src': self.ttf_gen(char_id),
                        'std': self.std_ttf_gen(char_id)
                    })
        return row_dicts

    def _get_img_mat(self, char_wd, i, j):
        canvas = np.ones((*char_wd.mat.shape, 3), dtype=np.uint8) * 255
        relation_mat = np.max(char_wd.stacked_mat[[i, j]], axis=0)
        canvas[char_wd.mat > 0] = np.array(self.back_color)
        canvas[relation_mat > 0] = np.array(self.font_color)
        return canvas

    def _get_label(self, i, j):
        if (i, j) in self.relation_graph.keys():
            return self.relation_graph[(i, j)]
        else:
            return self.relation_graph[(j, i)]


class CheckEvalScore(object):

    def __init__(self, font_path='zkj20230517.ttf'):
        self.back_color = (238, 180, 180)
        self.font_color = (51, 153, 255)

        self.track_drawer = TrackDrawer()
        self.ttf_gen = TTFImageGenerator(font_path)
        self.std_ttf_gen = TTFImageGenerator('simkai.ttf')

        self.db = UserCharRecordDatabases()
        self.filter_fields = [k for k in UserCharRecord().keys()
                              if k not in ['record_id', 'score', 'char_id', 'stroke_arr']]

    def __call__(self, record_ids, save_path):
        row_dicts = []
        all_msgs = []
        for record_id in record_ids:
            msgs = loop.run_until_complete(self.db.get_many(record_id=record_id, filter_fields=self.filter_fields))
            if msgs:
                for msg in [msg for msg in msgs]:
                    if msg['score']:
                        all_msgs.append(msg)
        for msg in all_msgs:
            stroke_arrays = [np.array(arr) for arr in msg['stroke_arr']]
            wd = WritingData(stroke_norm_arrays=stroke_arrays, optim=False)
            item = {
                'record_id': msg['record_id'],
                'mat': Image.fromarray(self._get_img_mat(wd)),
                'src': Image.fromarray(self.ttf_gen(msg['char_id'])),
                'std': Image.fromarray(self.std_ttf_gen(msg['char_id'])),
                'score': msg['score']
            }
            row_dicts.append(item)
        if row_dicts:
            self._save_to_excel(row_dicts, save_path)

    def _save_to_excel(self, row_dicts, save_path: str):
        self.excel_wb = ExcelWorkBook()
        sheet = self.excel_wb.create_sheet('书写打分')
        self.excel_wb.add_header(sheet, ['id', '笔迹图', '原图',
                                         '总分', '字面分', '结构分', '笔画分',
                                         '总分（算法）', '字面分（算法）', '结构分（算法）', '笔画分（算法）'])
        for i, info_dict in enumerate(row_dicts):
            row = i + 2  # excel索引从1开始算，其中第1行存放表头
            self.excel_wb.add_text(sheet, info_dict['record_id'], row, 'A')
            self.excel_wb.add_img(sheet, info_dict['mat'], row, 'B')
            self.excel_wb.add_img(sheet, info_dict['src'], row, 'C')
            if info_dict['score']:
                self.excel_wb.add_text(sheet, info_dict['score']['total'], row, 'H', True)
                self.excel_wb.add_text(sheet, info_dict['score']['ensemble'], row, 'I', True)
                self.excel_wb.add_text(sheet, info_dict['score']['structure'], row, 'J', True)
                self.excel_wb.add_text(sheet, info_dict['score']['stroke'], row, 'K', True)
        if not save_path.endswith('.xlsx'):
            save_path += '.xlsx'
        self.excel_wb.save(save_path)

    def _get_img_mat(self, char_wd):
        mat = 255 - char_wd.mat
        mat = self.track_drawer.add_writing_grid(mat)
        return mat


class CheckEvalResults(object):

    def __init__(self):
        self.back_color = (238, 180, 180)
        self.back_rect_color = (119, 90, 90)
        self.font_color = (51, 153, 255)
        self.font_rect_color = (25, 76, 127)

        self.loop = asyncio.get_event_loop()
        self.pcw = ParseSingleNormWriting()
        self.esnw = EvaluateSingleNormWriting()
        self.db = UserCharRecordDatabases()
        self.filter_fields = [k for k in UserCharRecord().keys()
                              if k not in ['record_id', 'score', 'char_id', 'stroke_arr']]

        self.col_names = {
            'A': '图片', 'B': '部件图片',
            'C': '总分', 'D': '整体份', 'E': '结构分', 'F': '笔画分', 'G': '笔顺分', 'H': '笔画数分',
            'I': '总分占比', 'J': '字面分占比', 'K': '结构分占比', 'L': '笔划分占比',
            'M': '字面评语', 'N': '结构评语', 'O': '笔划评语', 'P': '笔顺评语', 'Q': '正确性评语', 'R': 'record_id',
        }

    def __call__(self, record_ids, save_path):
        self.excel_wb = ExcelWorkBook()
        self.sheet = self.excel_wb.create_sheet('算法结果视检')
        self.excel_wb.add_header(self.sheet, [self.col_names[k] for k in 'ABCDEFGHIJKLMNOPQ'])
        self.row = 2
        for record_id in record_ids:
            msgs = loop.run_until_complete(self.db.get_many(record_id=record_id, filter_fields=self.filter_fields))
            if msgs:
                for msg in [msg for msg in msgs if msg['score']]:
                    char_id = msg['char_id']
                    stroke_arrays = [np.array(arr) for arr in msg['stroke_arr']]
                    dmnt = DotMatNormTrack(stroke_arrays)
                    user_wd, std_wd, char_id, writing_type = self.loop.run_until_complete(self.pcw(dmnt, char_id))
                    if user_wd is not None and std_wd is not None:
                        result = self.esnw.forward(user_wd, std_wd, detail=True, feat=True)
                        self._save_into_excel(result, user_wd, std_wd, record_id)
        self.excel_wb.save(save_path)

    def _save_into_excel(self, result, char_wd, std_char_wd, record_id):
        img = Image.fromarray(self._get_img_mat(char_wd, std_char_wd))
        self.excel_wb.add_img(self.sheet, img, self.row, 'A')
        if result['score'] is not None:
            strokes_idx_in_comps = result['meta']['components']
            u_comps_wd = get_components_writing_data(char_wd, strokes_idx_in_comps)
            s_comps_wd = get_components_writing_data(std_char_wd)
            comp_mats = [self._get_img_mat(u_comp_wd, s_comp_wd) for u_comp_wd, s_comp_wd in
                         zip(u_comps_wd, s_comps_wd)]
            comp_img = Image.fromarray(np.concatenate(comp_mats, axis=1))
            self.excel_wb.add_img(self.sheet, comp_img, self.row, 'B')
            self.excel_wb.add_text(self.sheet, result['score']['total'], self.row, 'C', True)
            self.excel_wb.add_text(self.sheet, result['score']['ensemble'], self.row, 'D', True)
            self.excel_wb.add_text(self.sheet, result['score']['structure'], self.row, 'E', True)
            self.excel_wb.add_text(self.sheet, result['score']['stroke'], self.row, 'F', True)
            self.excel_wb.add_text(self.sheet, result['score']['stroke_order'], self.row, 'G', True)
            self.excel_wb.add_text(self.sheet, result['score']['stroke_num'], self.row, 'H', True)
        detail = result['details']
        if detail is not None:
            self.excel_wb.add_text(self.sheet, self._write_details(detail['finial_details']), self.row, 'I', True)
            self.excel_wb.add_text(self.sheet, self._write_details(detail['ensemble_details']), self.row, 'J', True)
            self.excel_wb.add_text(self.sheet, self._write_details(detail['structure_details']), self.row, 'K', True)
            self.excel_wb.add_text(self.sheet, self._write_details(detail['stroke_details']), self.row, 'L', True)
        self.excel_wb.add_text(self.sheet, result['comment']['ensemble'], self.row, 'M', True)
        self.excel_wb.add_text(self.sheet, result['comment']['structure'], self.row, 'N', True)
        self.excel_wb.add_text(self.sheet, result['comment']['stroke'], self.row, 'O', True)
        self.excel_wb.add_text(self.sheet, result['comment']['order'], self.row, 'P', True)
        self.excel_wb.add_text(self.sheet, result['comment']['validity'], self.row, 'Q', True)
        self.excel_wb.add_text(self.sheet, record_id, self.row, 'R', True)
        self.row += 1

    def _get_img_mat(self, char_wd, std_char_wd):
        canvas = np.ones((*char_wd.mat.shape, 3), dtype=np.uint8) * 255
        canvas[std_char_wd.mat > 0] = np.array(self.back_color)
        canvas[char_wd.mat > 0] = np.array(self.font_color)

        points_y, points_x = np.where(char_wd.mat > 63)
        x, y, w, h = get_box(points_y, points_x)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), self.back_rect_color, 1)

        points_y, points_x = np.where(std_char_wd.mat > 63)
        x, y, w, h = get_box(points_y, points_x)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), self.font_rect_color, 1)
        return canvas

    def _write_details(self, detail: dict):
        text = ''
        records = defaultdict(dict)
        if 'sub_idx' in detail.keys():
            for sub_idx, key, score, weight in zip(*[detail[k] for k in detail.keys()]):
                records[sub_idx][key] = dict()
                records[sub_idx][key]['score'] = score
                records[sub_idx][key]['weight'] = weight
            for sub_idx in records.keys():
                text += '序号 %s\n' % sub_idx
                for key in records[sub_idx].keys():
                    sw = records[sub_idx][key]
                    if sw['score'] is not None:
                        text += '%s: 分数 %.6f 权重 %.6f\n' % (key, sw['score'], sw['weight'])
                text += '\n'
        else:
            for key, score, weight in zip(*[detail[k] for k in detail.keys()]):
                records[key]['score'] = score
                records[key]['weight'] = weight
            for key in records.keys():
                sw = records[key]
                if sw['score'] is not None:
                    text += '%s: 分数 %.6f 权重 %.6f\n' % (key, sw['score'], sw['weight'])
        return text

    def _write_delta(self, data):
        text = ''
        if not isinstance(data, list):
            data = [data]
        for i, item in enumerate(data):
            text += '序号 %s\n' % i
            for k, v in item.items():
                if isinstance(v, float):
                    text += '%s: %.6f\n' % (k, v)
                if isinstance(v, list) and k != 'err_records':
                    for sv in v:
                        if isinstance(sv, dict):
                            text += '--子序号 %d\n' % sv.get('idx')
                            for kk, vv in sv.items():
                                if isinstance(vv, float):
                                    text += '--%s: %.6f\n' % (kk, vv)
            text += '\n'
        return text

    def _write_data(self, data):
        text = ''
        if not isinstance(data, list):
            data = [data]
        for i, item in enumerate(data):
            text += '序号 %s\n' % i
            for k, v in item.items():
                if isinstance(v, tuple):
                    text += '%s: 手写 %s 标准 %s\n' % (k, v[0], v[1])
            text += '\n'
        return text

    def _parse_feat(self, feat):
        user_feat = feat['user']
        aligned_user_feat = feat['aligned_user']
        std_feat = feat['std']

        ensemble_feat = {
            k: self._get_feat_tuple(user_feat['ensemble'], std_feat['ensemble'], k) for k in
            ['width', 'height', 'area', 'centroid']
        }
        components_feat = [
            {k: self._get_feat_tuple(u_feat, s_feat, k) for k in ['width', 'height', 'area', 'centroid']}
            for u_feat, s_feat in zip(user_feat['component'], std_feat['component'])
        ]
        strokes_feat = [
            {k: self._get_feat_tuple(u_feat, s_feat, k) for k in ['length', 'focus', 'radians', 'ratios']}
            for u_feat, s_feat in zip(aligned_user_feat['stroke'], std_feat['stroke'])
        ]
        return ensemble_feat, components_feat, strokes_feat

    @staticmethod
    def _get_feat_tuple(u_feat, s_feat, key):
        u, s = u_feat[key], s_feat[key]
        return u, s

    def _parse_copybook_json(self, file_path):
        app_data = load_app_data_json(file_path)
        copybook_dms = sdk_data_to_dms(app_data)
        cchars_pos, cchars_wd, std_cchars_wd, std_cchars_id = loop.run_until_complete(self.pcw(copybook_dms))
        return zip(cchars_pos, cchars_wd, std_cchars_wd, std_cchars_id)


def gen_excel_for_annotating_stroke_relationships(save_dir='../../笔画关系标注'):
    with open('stdcharinfo.json', 'r', encoding='utf-8') as f:
        std_info = json.load(f)['RECORDS']
    std_info = {info['char_id']: info for info in std_info}
    csr = CheckStrokesRelation()
    sheets = ['一年级', '二年级', '三年级', '四年级', '五年级', '六年级']
    grade_volume = {'一年级上册': 100, '一年级下册': 200, '二年级上册': 250, '二年级下册': 250, '三年级上册': 250,
                    '三年级下册': 250, '四年级上册': 250, '四年级下册': 250, '五年级上册': 220, '五年级下册': 180,
                    '六年级上册': 180, '六年级下册': 120}
    for sheet in sheets:
        data = pd.read_excel('小学语文写字表 20230412.xlsx', header=None, sheet_name=sheet)
        sub_save_dir = os.path.join(save_dir, sheet)
        os.makedirs(sub_save_dir, exist_ok=True)
        for i, msg in tqdm(data.iterrows()):
            char_id = msg[1]
            if i + 1 <= grade_volume.get(f'{sheet}上册'):
                volume = f'{sheet}上册'
            else:
                volume = f'{sheet}下册'
            course_save_dir = os.path.join(sub_save_dir, volume, str(msg[0]))
            os.makedirs(course_save_dir, exist_ok=True)
            if char_id in std_info.keys():
                info = std_info[char_id]
                wd = loop.run_until_complete(csr.pcw.get_writing_template(char_id=char_id))
                stroke_arrays = wd.stroke_arrays
                sr = None if info['stroke_relation'] is None else eval(info['stroke_relation'])
                if sr is None or len(sr) == 0:
                    csr(stroke_arrays, os.path.join(course_save_dir, char_id + '.xlsx'), char_id)
                else:
                    csr(stroke_arrays, os.path.join(course_save_dir, '&' + char_id + '.xlsx'), char_id)


def gen_excel_for_annotating_wd_scores(save_dir='打分记录'):
    cep = CheckEvalScore()
    os.makedirs(save_dir, exist_ok=True)
    with open('UserChar_v2.json', 'r', encoding='utf-8') as f:
        data = json.load(f)['RECORDS']
    records_by_char_id = defaultdict(list)
    for item in data:
        records_by_char_id[item['char_id']].append(item['_id'])

    for char_id, records in tqdm(records_by_char_id.items()):
        sub_dir = os.path.join(save_dir, char_id + '.xlsx')
        cep(records, sub_dir)


def gen_excel_for_check_wd_scores(save_dir='打分结果分析'):
    cer = CheckEvalResults()
    os.makedirs(save_dir, exist_ok=True)
    with open('UserChar_v2.json', 'r', encoding='utf-8') as f:
        data = json.load(f)['RECORDS']
    records_by_char_id = defaultdict(list)
    for item in data:
        records_by_char_id[item['char_id']].append(item['_id'])

    for char_id, records in tqdm(records_by_char_id.items()):
        save_path = os.path.join(save_dir, char_id + '.xlsx')
        cer(records, save_path)


if __name__ == '__main__':
    # gen_excel_for_annotating_stroke_relationships()
    # gen_excel_for_annotating_wd_scores(save_dir='打分记录')
    gen_excel_for_check_wd_scores()
