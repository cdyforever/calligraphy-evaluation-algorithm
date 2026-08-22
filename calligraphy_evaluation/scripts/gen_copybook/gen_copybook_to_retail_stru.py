""" 按智能写字业务，自动排版字帖

    作者：陈禹
    日期：03/10/2023
"""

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
    essentials = 9


TEXT_FILTERED = ' '
TEXT_SPACE = '_'


class CopybookPageGenerator(object):

    def __init__(self,
                 # draw
                 font_path: str,
                 font_margin: float,
                 line_color: tuple,
                 box_color: tuple,
                 # page template
                 regions,                     # 区域xywh（像素）
                 box_size,                    # 方格尺寸（像素）
                 line_quality,                # 线宽（像素）
                 interval,                    # 行列间距（像素）
                 regions_size,                # 区域及区域方格行列数（i, r, c）
                 invalid_pos: list = None,    # 无效方格位置
                 other_regions: list = None   # 其他可点击区域
                 ):
        self.line_color = line_color
        self.box_color = box_color
        self.cgg = CopybookGridGenerator(font_path=font_path, font_margin=font_margin)
        self.cb_temp = CopybookTemplate(
            regions, box_size, line_quality, interval, regions_size, invalid_pos, other_regions,
        )
        self.bleed_line_mm = 3  # 出血线，用于计算铺码后的点阵坐标系原点
        self._parse_func_map = {
            ScopeType.none: self._parse_none_scope,
            ScopeType.char: self._parse_char_scope,
            ScopeType.word: self._parse_word_scope,
            ScopeType.sentence: self._parse_sentence_scope,
            ScopeType.poetry: self._parse_poetry_scope,
            ScopeType.motto: self._parse_motto_scope,
            ScopeType.enhancement: self._parse_enhancement_scope,
            ScopeType.essentials: self._parse_esse_scope,
        }

    def __call__(self, bg, data: list):
        # TODO: scope覆盖校验
        # TODO: 参数合规校验
        if isinstance(bg, Image.Image):
            W, H = bg.size
            bg = bg.convert('RGBA')
        else:
            H, W = bg
        scope_map = defaultdict(list)  # 每种区域类型的覆盖范围
        button_labels = []
        draw_labels, draw_puncs, draw_colors, region_labels = [], [], [], []
        for scope_type, kargs in data:
            scope_map[scope_type].append(kargs['scope'])
            parse_func = self._parse_func_map[ScopeType[scope_type]]
            dl, dp, dc, rl = parse_func(**kargs)
            draw_labels.extend(dl)
            draw_puncs.extend(dp)
            draw_colors.extend(dc)
            region_labels.extend(rl)
            if scope_type == 'char':
                button_labels.extend([label[0] for label in rl if label[0] != TEXT_INVALID])
        page = self._draw_page((H, W), draw_labels, draw_puncs, draw_colors)
        if isinstance(bg, Image.Image):
            bg.paste(page, (0, 0), page)
            page = bg
        db_data = self._get_db_data(region_labels, scope_map, button_labels)
        return page, db_data

    def _draw_page(self, size, draw_labels: list, draw_puncs: list, draw_colors: list):
        h, w = size
        color_map = self.map_label_to_pos(draw_colors)
        punc_map = self.map_label_to_pos(draw_puncs)
        cb_page = self.cb_temp.to_page(regions_label=draw_labels)
        canvas = self.cgg(canvas_size=(h, w),
                          copybook_page=cb_page,
                          punctuation_map=punc_map,
                          color_map=color_map,
                          box_color=self.box_color,
                          line_color=self.line_color)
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
    def _parse_none_scope(scope: tuple, char_id: str, color: tuple = None):
        """ 普通格式填字，若color==None，则不绘制汉字
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                char_id:
                color:
        """
        srow, nrow, scol, ncol, ridx = scope
        draw_labels = [(char_id, srow, nrow, scol, ncol, ridx)] if color else []
        draw_puncs = []
        draw_colors = [(color, srow, nrow, scol, ncol, ridx)] if color else []
        region_labels = [(char_id, srow, nrow, scol, ncol, ridx)]
        return draw_labels, draw_puncs, draw_colors, region_labels

    @staticmethod
    def _parse_esse_scope(scope: tuple, char_id: str, color: tuple):
        """ """
        srow, nrow, scol, ncol, ridx = scope
        draw_labels, region_labels, draw_puncs, draw_colors = [], [], [], []
        if nrow >= 1:
            draw_labels = [(TEXT_INVALID, srow, nrow, scol, ncol, ridx)]
            region_labels = [(TEXT_INVALID, srow, nrow, scol, ncol, ridx)]
            draw_puncs, draw_colors = [], []
        return draw_labels, draw_puncs, draw_colors, region_labels

    @staticmethod
    def _parse_char_scope(scope: tuple, char_id: str, color: tuple, example=True):
        """ 生字格式填字，区域内第一行绘制汉字，其它区域不绘制
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                char_id:
                color:
                example: 第一个字是否为例字
        """
        black = (25, 25, 25, 255)
        srow, nrow, scol, ncol, ridx = scope
        if nrow >= 1:
            draw_labels = [(char_id, srow, 1, scol, ncol, ridx),
                           (TEXT_INVALID, srow, nrow, 0, scol, ridx)]
            draw_colors = [(color, srow, 1, scol + 1, ncol - 1, ridx), (black, srow, 1, scol, 1, ridx)] \
                if example else [(color, srow, 1, scol, ncol, ridx)]
            region_labels = [(char_id, srow, nrow, scol, ncol, ridx),
                             (TEXT_INVALID, srow, nrow, 0, scol, ridx)]

            # 专项练习临时遮盖，3字生字页
            if srow == 6:
                draw_labels = [(TEXT_INVALID, srow, nrow, 0, 8, ridx)]
                draw_colors, region_labels = [], []

        else:
            draw_labels, draw_colors, region_labels = [], [], []
        draw_puncs = []
        return draw_labels, draw_puncs, draw_colors, region_labels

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
        draw_labels, draw_puncs, draw_colors, region_labels = [], [], [], []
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
        return draw_labels, draw_puncs, draw_colors, region_labels

    def _parse_sentence_scope(self, scope: tuple, text: str, color: tuple):
        """ 句子格式填字，汉字顺序排列
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                text: 文本，每个字符占一格
                color:
        """
        box_counter = BoxCounter(self.cb_temp.regions_size[0][1])
        srow, nrow, scol, ncol, ridx = scope
        draw_labels, draw_puncs, region_labels = [], [], []
        draw_colors = [(color, srow, nrow, scol, ncol, ridx)]
        for char_id in text:
            in_rear = box_counter(char_id)
            cnt = box_counter.idx
            irow = cnt // ncol
            if irow < nrow:  # 超出scope范围部分不记录
                row = srow + irow
                col = scol + cnt % ncol
                if in_rear:
                    draw_puncs.append((char_id, row, 1, col, 1, ridx))
                else:
                    draw_labels.append((char_id, row, 1, col, 1, ridx))
                    region_labels.append((char_id, row, 1, col, 1, ridx))
        return draw_labels, draw_puncs, draw_colors, region_labels

    def _parse_poetry_scope(self, scope: tuple, texts: list, color: tuple):
        """ 绝句格式填字，文本居中排列
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                texts: 文本行列表，每项为一行内的文本
                color:
        """
        # 诗词在区域内居中
        srow, nrow, scol, ncol, ridx = scope
        draw_labels, draw_puncs, region_labels = [], [], []
        draw_colors = [(color, srow, nrow, scol, ncol, ridx)]
        # 起始行
        brow = max((nrow - len(texts)) // 2, 0) + srow
        cnt = 0
        for r, text in enumerate(texts):
            row = brow + r  # 当前行
            if row < srow + nrow:
                # 起始列
                bcol = max((ncol - len(text)) // 2, 0)+ scol
                for c, char_id in enumerate(text):
                    col = bcol + c  # 当前列
                    if col < scol + ncol:
                        draw_labels.append((char_id, row, 1, col, 1, ridx))
                        region_labels.append((char_id, row, 1, col, 1, ridx))
                        cnt += 1
        return draw_labels, draw_puncs, draw_colors, region_labels

    def _parse_motto_scope(self, scope: tuple, text: str, name: str, color: tuple):
        """ 名言格式填字，落款右对齐，若剩余空间不足，则另起一行
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                text: 文本
                name: 落款
                color:
        """
        box_counter = BoxCounter(self.cb_temp.regions_size[0][1])
        srow, nrow, scol, ncol, ridx = scope
        draw_labels, draw_puncs, region_labels = [], [], []
        draw_colors = [(color, srow, nrow, scol, ncol, ridx)]
        for char_id in text:
            in_rear = box_counter(char_id)
            cnt = box_counter.idx
            irow = cnt // ncol
            if irow < nrow:  # 超出scope范围部分不记录
                row = srow + irow
                col = scol + cnt % ncol
                if in_rear:
                    draw_puncs.append((char_id, row, 1, col, 1, ridx))
                else:
                    draw_labels.append((char_id, row, 1, col, 1, ridx))
                    region_labels.append((char_id, row, 1, col, 1, ridx))
            else:
                break
        if (cnt % ncol + len(name)) > ncol:  # 空间不足，需要换行
            ibrow = cnt // ncol + 1
            if ibrow < nrow:
                brow = ibrow + srow
                bcol = max(ncol - len(name), 0) + scol
                for i, char_id in enumerate(name):
                    col = (bcol + i) % ncol
                    row = (bcol + i) // ncol + brow
                    if row < srow + nrow:
                        draw_labels.append((char_id, row, 1, col, 1, ridx))
                        region_labels.append((char_id, row, 1, col, 1, ridx))
        return draw_labels, draw_puncs, draw_colors, region_labels

    @staticmethod
    def _parse_enhancement_scope(scope: tuple, texts: list, color: tuple):
        """ 强化练习格式填字，一个字占一行，每行第一个字描红
            输入：
                scope: 区域（srow, nrow, scol, ncol, ridx）
                text: 文本，每个字符占一行
                color:
        """
        srow, nrow, scol, ncol, ridx = scope
        draw_labels, draw_puncs, region_labels = [], [], []
        draw_colors = [(color, srow, nrow, scol, ncol, ridx)]
        for i, char_id in enumerate(texts):
            if i < nrow:
                row = i + srow
                col = scol
                draw_labels.append((char_id, row, 1, col, 1, ridx))

                # 专项练习临时遮盖，3字生字页
                if row % 2 != 1:
                    draw_labels.append((char_id, row, 1, col, 1, ridx))

                region_labels.append((char_id, row, 1, col, ncol, ridx))
        return draw_labels, draw_puncs, draw_colors, region_labels

    def detach_punc(self, text: str):
        chars = []
        puncs = []
        punc = []
        for char in text:
            if char not in self.cgg.punctuation:
                chars.append(char)
                puncs.append(punc)
                punc = []
            else:
                punc.append(char)
        puncs.append(punc)
        puncs = puncs[1:]
        return chars, puncs

    @staticmethod
    def map_label_to_pos(labels):
        res = defaultdict(list)
        for label in labels:
            mark, srow, nrow, scol, ncol, ridx = label
            for r in range(nrow):
                for c in range(ncol):
                    res[mark].append((ridx, srow+r, scol+c))
        return res


class CanPointZNXZCopybookGenerator(object):

    def __init__(self, save_dir='样书'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.canvas_size = [3071, 2185]
        self.line_quality = 2
        self.box_size = (161, 161)
        self.interval = (140, 64)
        self.regions = [[214, 542, 1816, 2424]]
        self.R = 8
        self.C = 8
        self.regions_size = [[self.R, self.C]]
        self.cpg = CopybookPageGenerator(
            # draw
            font_path='../zkj20230517.ttf',
            # font_path='simkai.ttf',
            font_margin=0.09,
            line_color=(147, 149, 152, 127),
            box_color=(26, 182, 240, 255),
            # page template
            regions=self.regions,  # 区域xywh（像素）
            box_size=self.box_size,  # 方格尺寸（像素）
            line_quality=self.line_quality,  # 线宽（像素）
            interval=self.interval,  # 行列间距（像素）
            regions_size=self.regions_size,  # 区域及区域方格行列数（i, r, c）
        )
        self.lesson = []
        self.lesson_title_map = {}
        self.lesson_idx = 0
        self.pages_info = []
        self.cur_page_info = []
        self.cur_row = 0

        self.func_map = {
            '生字': self.add_base_page_info,
            '词语': self.add_words_page_info,
            '句子': self.add_sentence_page_info,
            '古诗': self.add_poetry_page_info,
            '强化': self.add_enhancement_page_info,
            '名言': self.add_motto_page_info,
            '要领': self.add_esse_page_info,
        }
        self.button_roi = [[1674, 432, 296, 82],
                           [1674, 1038, 296, 82],
                           [1674, 1643, 296, 82],
                           [1674, 2250, 296, 82]]

    def use_new_page(self, enforce=False):
        if len(self.cur_page_info) or enforce:
            self.pages_info.append(self.cur_page_info)
            self.lesson.append(self.lesson_idx)
            self.cur_page_info = []
            self.cur_row = 0

    def __call__(self, excel_path, to_pdf=False):
        data = pd.read_excel(excel_path)
        title = ''.join(os.path.basename(excel_path).split('.')[:-1])
        image_dir = os.path.join(self.save_dir, title, 'image')
        json_dir = os.path.join(self.save_dir, title, 'json')
        pdf_dir = os.path.join(self.save_dir, title, 'pdf')
        os.makedirs(pdf_dir, exist_ok=True)
        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(json_dir, exist_ok=True)
        self.cur_lesson = self.lesson_idx
        for i, msg in data.iterrows():
            if self.cur_lesson != msg['lesson_idx']:
                if i != 0:
                    self.use_new_page()
                    # if not (isinstance(self.cur_lesson, str) and self.cur_lesson.endswith('*')):
                    #     self.use_new_page(enforce=True)
                self.cur_lesson = msg['lesson_idx']
                self.lesson_idx += 1
                self.lesson_title_map[self.lesson_idx] = msg['lesson_title']
            if msg['temp'] in ['生字', '词语', '句子', '古诗', '名言', '强化', '要领']:
                func = self.func_map[msg['temp']]
                func(msg)
        self.use_new_page()
        # if not (isinstance(self.cur_lesson, str) and self.cur_lesson.endswith('*')):
        #     self.use_new_page(enforce=True)

        pages_info_by_lesson = defaultdict(list)
        for lesson, page_data in zip(self.lesson, self.pages_info):
            pages_info_by_lesson[lesson].append(page_data)
        cnt = 0
        for k in sorted(pages_info_by_lesson.keys()):
            rgb_pages = []
            for page_data in pages_info_by_lesson[k]:
                page, db_data = self.cpg(self.canvas_size, page_data)
                page.save(os.path.join(image_dir, '%d.png' % cnt), quality=100)
                with open(os.path.join(json_dir, '%d.json' % cnt), 'w', encoding='utf-8') as f:
                    db_data['lesson_idx'] = k
                    db_data['lesson_title'] = self.lesson_title_map[k]
                    db_data['button_roi'] = self._get_button_roi(db_data)
                    json.dump(db_data, f, indent=2, ensure_ascii=False)
                page_np = np.asarray(page)
                page_np[(page_np[:, :] == np.array([0, 0, 0, 0])).all(axis=2)] = [255, 255, 255, 255]
                page = Image.fromarray(page_np)
                rgb_pages.append(page.convert('RGB'))
                cnt += 1
            rgb_pages[0].save(os.path.join(pdf_dir, '%d.pdf' % k), 'PDF',
                              resolution=300.0, append_images=rgb_pages[1:], save_all=True)
        self.lesson = []
        self.lesson_idx = 0
        self.pages_info = []
        self.cur_page_info = []
        self.cur_row = 0

    def _get_button_roi(self, db_data):
        scope_map = db_data['scope_map']
        bottom_rect = []
        scope = []
        for k in ['essentials', 'char']:
            if scope_map.get(k):
                scope.extend(scope_map.get(k))
        if scope:
            scope = sorted(scope, key=lambda x: x[0])
            print(scope)
            bottom_rect.extend([self.button_roi[i] for i in range(len(scope))])
        return bottom_rect

    def add_esse_page_info(self, msg):
        nrow = 2
        color = (241, 115, 172, 255)
        content = msg['content']
        if (self.cur_row + nrow - 1) >= self.R:
            self.use_new_page()
        self.cur_page_info.append(
            ('essentials', {'scope': (self.cur_row, nrow, nrow, self.C - nrow, 0),
                            'char_id': content, 'color': color})
        )
        self.cur_row += nrow
        if self.cur_row >= self.R:
            self.use_new_page()

    def add_base_page_info(self, msg):
        nrow = 2
        color = (241, 115, 172, 255)
        content = msg['content']
        chars = content.split('#')
        for char_id in chars:
            char_id = self.filter_word(char_id, is_char=True)
            if (self.cur_row + nrow - 1) >= self.R:
                self.use_new_page()
            self.cur_page_info.append(
                ('char', {'scope': (self.cur_row, nrow, nrow, self.C - nrow, 0),
                          'char_id': char_id, 'color': color})
            )
            self.cur_row += nrow
        if self.cur_row >= self.R:
            self.use_new_page()

    def add_words_page_info(self, msg):
        box_counter = BoxCounter(self.C)
        color1 = (206, 161, 147, 255)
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
                    self.cur_page_info.append(
                        ('word', {'scope': (self.cur_row, self.R - self.cur_row, 0, self.C, 0),
                                  'texts': texts, 'color_1': color1, 'color_2': color2}))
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
        self.cur_page_info.append(
            ('word', {'scope': (self.cur_row, row - self.cur_row, 0, self.C, 0),
                      'texts': texts, 'color_1': color1, 'color_2': color2}))
        self.cur_row = row
        if self.cur_row >= self.R:
            self.use_new_page()

    def add_sentence_page_info(self, msg):
        color = (210, 173, 169, 255)
        content = msg['content']
        self._add_sentence(content, color)

    def add_poetry_page_info(self, msg):
        color = (210, 173, 169, 255)
        content = msg['content']
        words = content.split('#')
        if len(words) <= self.R - self.cur_row:  # 如果当前页放得下，则继续放
            words = [self.filter_word(word) for word in words]
            self.cur_page_info.append(
                ('poetry', {'scope': (self.cur_row, self.R - self.cur_row, 0, self.C, 0),
                            'texts': words, 'color': color}))
            self.use_new_page()
        else:  # 放不下，则另起一页
            self.use_new_page()
            if len(words) <= self.R:
                words = [self.filter_word(word) for word in words]
                self.cur_page_info.append(
                    ('poetry', {'scope': (self.cur_row, self.R - self.cur_row, 0, self.C, 0),
                                'texts': words, 'color': color}))
                self.use_new_page()
            else:
                cnt, texts = 0, []
                for i in range(len(words)):
                    word = self.filter_word(words[i])
                    row = self.cur_row + cnt
                    if row >= self.R:
                        self.cur_page_info.append(
                            ('poetry', {'scope': (self.cur_row, self.R - self.cur_row, 0, self.C, 0),
                                        'texts': texts, 'color': color}))
                        self.use_new_page()
                        cnt, texts = 0, []
                    texts.append(word)
                    cnt += 1
                scope = (self.cur_row, cnt, 0, self.C, 0)
                self.cur_page_info.append(
                    ('poetry', {'scope': scope, 'texts': texts, 'color': color})
                )
                self.cur_row += cnt
                if self.cur_row >= self.R:
                    self.use_new_page()

    def add_motto_page_info(self, msg):
        color = (210, 173, 169, 255)
        content = msg['content']
        content, name = content.split('#')[:2]
        name = '——' + name
        col = self._add_sentence(content, color)
        if col != 0 and self.C - col >= len(name):  # 上一行有多余位置，继续写落款
            self.cur_row -= 1
            if self.cur_row < 0 and len(self.cur_page_info) == 0:
                self.cur_page_info = self.pages_info.pop(-1)
                self.cur_row %= self.C
            col = self.C - len(name)
            self._add_sentence(name, color, col)
        else:
            if self.C >= len(name):  # 靠右写落款
                col = self.C - len(name)
                self._add_sentence(name, color, col)
            else:
                self._add_sentence(name, color)

    def add_enhancement_page_info(self, msg):
        color = (210, 173, 169, 255)
        content = msg['content']
        chars = content.split('#')
        cnt, texts = 0, []
        for char_id in chars:
            char_id = self.filter_word(char_id, is_char=True)
            row = self.cur_row + cnt
            if row >= self.R:
                self.cur_page_info.append(
                    ('enhancement', {'scope': (self.cur_row, self.R - self.cur_row, 0, self.C, 0),
                                     'texts': texts, 'color': color}))
                self.use_new_page()
                cnt, texts = 0, []
            cnt += 1
            texts.append(char_id)
        self.cur_page_info.append(
            ('enhancement', {'scope': (self.cur_row, cnt, 0, self.C, 0),
                             'texts': texts, 'color': color}))
        self.cur_row += cnt
        if self.cur_row >= self.R:
            self.use_new_page()

    def _add_sentence(self, content, color, col=0):
        box_counter = BoxCounter(self.C)
        cnt, text = box_counter.idx, ''
        content = TEXT_SKIP * col + content
        for i, char_id in enumerate(self.filter_word(content)):
            box_counter(char_id)
            cnt = box_counter.idx
            row = (cnt // self.C + self.cur_row)
            if row >= self.R:
                self.cur_page_info.append(
                    ('sentence', {'scope': (self.cur_row, self.R - self.cur_row, 0, self.C, 0),
                                  'text': text, 'color': color}))
                self.use_new_page()
                box_counter = BoxCounter(self.C)
                cnt, text = box_counter.idx, ''
                box_counter(char_id)
                cnt = box_counter.idx
            text += char_id
        cnt += 1
        col = cnt % self.C
        row = (cnt // self.C + self.cur_row)
        row = row + 1 if col else row
        self.cur_page_info.append(
            ('sentence', {'scope': (self.cur_row, row - self.cur_row, 0, self.C, 0),
                          'text': text, 'color': color}))
        self.cur_row = row
        if self.cur_row >= self.R:
            self.use_new_page()
        return col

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

    content_dir = '../字帖内容删减版'

    files = [
        # '笔画.xlsx',
        # '部首.xlsx',
        '结构.xlsx'
        # '一年级上册.xls',
        # '二年级上册.xlsx',
        # '三年级上册.xls',
        # '三年级上册_2.xls',
        # '四年级上册.xls',
        # '五年级上册.xls',
        # '六年级上册.xls',
        # '一年级下册.xls',
        # '二年级下册.xls',
        # '三年级下册.xls',
        # '四年级下册.xls',
        # '五年级下册.xls',
        # '六年级下册.xls',
    ]
    for file in tqdm(files):
        excel_path = os.path.join(content_dir, file)
        if os.path.exists(excel_path):
            dzc = CanPointZNXZCopybookGenerator()
            dzc(excel_path, to_pdf=True)
            del dzc


    # import numpy as np
    #
    # font_path = '20230209.ttf'
    #
    # font_margin = 0.09
    # box_color = (26, 182, 240, 255)
    # line_color = (147, 149, 152, 127)
    # line_quality = 2
    # box_size = [161, 161]
    # interval = [115, 85]
    # regions = [[302, 874, 1156, 1277]]
    # regions_size = [[5, 5]]
    #
    # cpg = CopybookPageGenerator(
    #     font_path=font_path,
    #     font_margin=font_margin,
    #     box_color=box_color,
    #     line_color=line_color,
    #     line_quality=line_quality,
    #     box_size=box_size,
    #     interval=interval,
    #     regions=regions,
    #     regions_size=regions_size
    # )
    # # data = [
    # #     ('none', {'scope': (0, 1, 2, 2, 0), 'char_id': '有', 'color': (241, 115, 172, 225)}),
    # #     ('word', {'scope': (1, 1, 0, 5, 0), 'texts': ['一二三四', '五六七'], 'color_1': (241, 115, 172, 225), 'color_2': (206, 161, 147, 255)}),
    # #     ('poetry', {'scope': (2, 4, 0, 5, 0), 'texts': ['一二三四，', '五六七'], 'color': (241, 115, 172, 225)}),
    # #     ('sentence', {'scope': (6, 2, 0, 5, 0), 'text': '有有？”，', 'color': (241, 115, 172, 225)})
    # # ]
    #
    # save_dir = '拍照样书'
    # os.makedirs(save_dir, exist_ok=True)
    #
    # text = '凉写伙请全分单支压京到却阳那同医画欢建色包清很情画欢建色包清很情招地功吃红峡幅张'
    # for char_id in text:
    #
    #     data = [
    #         ('enhancement', {'scope': (0, 5, 0, 5, 0), 'texts': [char_id] * 5, 'color': (241, 115, 172, 225)}),
    #     ]
    #     bg = (2480, 1748)
    #     page, db_data = cpg(bg, data)
    #     page.save(os.path.join(save_dir, '%s.png' % char_id), quality=100)
