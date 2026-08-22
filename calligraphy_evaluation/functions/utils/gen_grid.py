""" 字帖网格生成工具

    作者：陈禹
    创建日期：03/02/2023
"""
import os
import cv2
import numpy as np
from PIL import ImageFont, Image, ImageDraw

from io import BytesIO
from calligraphy_evaluation.functions.preprocess import CopybookPage, TEXT_INVALID, TEXT_PUNC, PUNCTUATION, \
    PunctuationAlignment
from calligraphy_evaluation.functions.utils.qr_code import gen_qrcode


SPECIAL_CHAR = ['翃', '焜', '瞭', '緌', '曈', '晞', '浥', '挓']
CHAR_ELEM_CACHE = {}


class CopybookGridGenerator(object):

    def __init__(self, font_path: str, font_margin: float = 0.09):
        self.font_path = font_path
        self.font_margin = font_margin
        self.punctuation_alignment = PunctuationAlignment

        self.char_elem_dir = os.path.join(os.path.dirname(__file__), 'char_elem')

    def __call__(self,
                 canvas_size,
                 copybook_page: CopybookPage,
                 punctuation_map: dict,  # 标点符号对应的pos
                 color_map: dict,  # 汉字颜色对应的pos
                 anchor_info: list = None,
                 box_color: tuple = (26, 182, 240, 255),
                 line_color: tuple = (147, 149, 152, 127),
                 guidelines: str = 'c'):
        self.color_matrices = self.get_color_matrices(copybook_page, color_map)  # 汉字颜色
        self.punctuation_map = punctuation_map

        self.copybook_page = copybook_page
        self.box_size = copybook_page.box_size
        self.line_quality = copybook_page.line_quality
        self.w_interval = copybook_page.w_interval

        self.box_color = box_color  # 边框颜色
        self.guidelines = guidelines
        self.guideline_color = line_color  # 虚线颜色
        self.guideline_width = 3 * self.line_quality  # 虚线宽度

        self.anchor_info = anchor_info
        self.canvas = self.draw_canvas(canvas_size, has_frame=False)
        self.font, self.font_size, self.font_pos_bias = self.get_font()

        self.cover_box_layer()
        self.cover_char_layer()
        self.cover_punctuation_layer()
        self.cover_invalid_layer()
        if self.anchor_info:
            self.cover_anchor_layer()

        return self.canvas

    def get_font(self):
        length = min(self.box_size)
        font_size = int(round(length * (1 - 2 * self.font_margin)))
        font = ImageFont.truetype(self.font_path, size=font_size)
        # font = ImageFont.truetype(self.font_path, font_size)
        pos_bias = int(round(length * self.font_margin)) + self.line_quality
        return font, font_size, (pos_bias, pos_bias)

    def cover_box_layer(self):
        for region_idx, region_size in enumerate(self.copybook_page.regions_size):
            R, C = region_size
            for row, col in [(i, j) for i in range(R) for j in range(C)]:
                box_pos = (region_idx, row, col)
                char_id, _ = self.copybook_page.query_char_template_by_position(box_pos)
                if char_id != TEXT_INVALID:
                    box_region = self.copybook_page.query_region_by_position(box_pos)
                    self.draw_box(box_region, guidelines=self.guidelines)

    def cover_char_layer(self):
        for region_idx, region_size in enumerate(self.copybook_page.regions_size):
            R, C = region_size
            for row, col in [(i, j) for i in range(R) for j in range(C)]:
                box_pos = (region_idx, row, col)
                char_id, _ = self.copybook_page.query_char_template_by_position(box_pos)
                box_region = self.copybook_page.query_region_by_position(box_pos)
                font_color = tuple(self.color_matrices[region_idx][row, col])
                if char_id and char_id != TEXT_INVALID:
                    if char_id.startswith(TEXT_PUNC):
                        for punc in char_id[1:]:
                            self.draw_char(box_region, font_color, punc)
                    else:
                        self.draw_char(box_region, font_color, char_id)

    def cover_punctuation_layer(self):
        for punc, positions in self.punctuation_map.items():
            for region_idx, row, col in positions:
                box_pos = (region_idx, row, col)
                box_region = self.copybook_page.query_region_by_position(box_pos)
                font_color = tuple(self.color_matrices[region_idx][row, col])
                self.draw_punctuation(box_region, font_color, punc)

    def cover_anchor_layer(self):
        for anchor_info in self.anchor_info:
            srow, nrow, scol, ncol, ridx = anchor_info['scope']
            x1, y1, _, _ = self.copybook_page.query_region_by_position((ridx, srow, scol))
            _, _, x2, y2 = self.copybook_page.query_region_by_position((ridx, srow + nrow - 1, scol + ncol - 1))
            width, color = anchor_info['anchor']
            pos_key, (qr_h, qr_w) = anchor_info['qr_pos']

            bias = round(width / 2) + self.line_quality + 1
            region = [x1 - bias, y1 - bias, x2 + bias, y2 + bias]
            if pos_key == 'I':
                qr_rect = (x2 - qr_w, y1 + self.line_quality, qr_w, qr_h)
            else:
                qr_rect = (x2 - qr_w, y1 - qr_h - self.line_quality, qr_w, qr_h)
                region[1] -= qr_h
            self._draw_anchor(region, width, color)
            text = '#'.join(
                [self.copybook_page.page_id, '%d_%d' % (srow, nrow)]
            )
            self._draw_qr_code(qr_rect, text)

    def cover_invalid_layer(self):
        # 透明化隐藏区域
        if self.copybook_page.invalid_pos:
            for box_pos in self.copybook_page.invalid_pos:
                box_region = self.copybook_page.query_region_by_position(box_pos)
                self.erase_box(box_region)

    def draw_canvas(self, canvas_size, has_frame=False):
        h, w = canvas_size
        # RGBA
        self.canvas = np.zeros((h, w, 4), dtype=np.uint8)
        if has_frame:
            self.draw_box((0, 0, w - 1, h - 1))
        return self.canvas

    def draw_box(self, box_region: tuple, guidelines: str = None):
        x1, y1, x2, y2 = box_region
        cv2.rectangle(self.canvas, (x1, y1), (x2, y2), color=self.box_color, thickness=-1)
        y1, x1 = y1 + self.line_quality, x1 + self.line_quality
        y2, x2 = y2 - self.line_quality, x2 - self.line_quality
        cv2.rectangle(self.canvas, (x1, y1), (x2, y2), color=(0, 0, 0, 0), thickness=-1)
        # TODO 画格子虚线
        if guidelines == 'c':
            self._draw_cross_guidelines(box_region)
        if guidelines == 'p':
            self._draw_parallel_guideline(box_region)

    def draw_char(self, box_region: tuple, font_color: tuple, char_id: str = None):
        if char_id:
            if len(char_id) > 1:
                self._draw_char_elem(box_region, font_color, char_id)
            elif char_id in SPECIAL_CHAR:
                self._draw_char_elem(box_region, font_color, char_id)
            else:
                self._draw_char(box_region, font_color, char_id)

    def draw_punctuation(self, box_region, font_color: tuple, punc: str = None):
        """ 在当前方格后添加标点符号 """
        if punc:
            _, y, x, _ = box_region  # 当前区域右上角
            aligment = self.punctuation_alignment[punc]
            if aligment == 'top':
                pos = (x, y)
            elif aligment == 'mid':
                pos = (x, y + self.font_pos_bias[0])
            else:
                pos = (x, y + self.font_pos_bias[0] * 2)
            img = Image.fromarray(self.canvas)
            draw = ImageDraw.Draw(img, mode='RGBA')
            draw.text(pos, punc, font=self.font, fill=font_color)
            self.canvas = np.asarray(img)

    def erase_box(self, box_region: tuple):
        x1, y1, x2, y2 = box_region
        self.canvas[y1: y2 + 1, x1: x2 + 1, 3] = 0

    def _draw_qr_code(self, rect, text: str):
        img_bytes = gen_qrcode(text)
        x, y, w, h = rect
        qr_img = Image.open(BytesIO(img_bytes)).resize((w, h))
        img = Image.fromarray(self.canvas)
        img.paste(qr_img, (x, y), qr_img)
        self.canvas = np.asarray(img)

    def _draw_anchor(self, region, width, color):
        x1, y1, x2, y2 = region
        length = max(abs(x2 - x1), abs(y2 - y1)) // 30
        cv2.line(self.canvas, (x1, y1), (x1 + length, y1), color, width)
        cv2.line(self.canvas, (x1, y1), (x1, y1 + length), color, width)
        cv2.line(self.canvas, (x1, y2), (x1 + length, y2), color, width)
        cv2.line(self.canvas, (x1, y2), (x1, y2 - length), color, width)
        cv2.line(self.canvas, (x2, y2), (x2 - length, y2), color, width)
        cv2.line(self.canvas, (x2, y2), (x2, y2 - length), color, width)
        cv2.line(self.canvas, (x2, y1), (x2 - length, y1), color, width)
        cv2.line(self.canvas, (x2, y1), (x2, y1 + length), color, width)

    def _draw_cross_guidelines(self, box_region: tuple):
        x1, y1, x2, y2 = box_region
        self._draw_guideline(y1, y2, int(round((x2 + x1) / 2)), is_horizontal=False)
        self._draw_guideline(x1, x2, int(round((y2 + y1) / 2)), is_horizontal=True)

    def _draw_parallel_guideline(self, box_region: tuple):
        x1, y1, x2, y2 = box_region
        interval = (y2 - y1) / 3
        for i in range(1, 3):
            self._draw_guideline(x1, x2, y1 + int(round(interval * i)), is_horizontal=True)

    def _draw_char_elem(self, box_region: tuple, font_color: tuple, char_id: str):
        x, y, x2, y2 = box_region
        img = Image.fromarray(self.canvas)
        char_img = CHAR_ELEM_CACHE.get(char_id)
        if char_img is None:
            CHAR_ELEM_CACHE[char_id] = Image.open(os.path.join(self.char_elem_dir, char_id + '.png'))
            char_img = CHAR_ELEM_CACHE[char_id]

        char_img_np = np.asarray(char_img)
        char_img_np[np.where(char_img_np[:, :, 3] == 0)] = (255, 255, 255, 255)

        h, w = self.box_size
        mask_size = min(h, w)
        mask = Image.fromarray(char_img_np).convert('L').resize((mask_size, mask_size))
        mask = np.asarray(mask)
        sx, sy = x + int((w - mask_size) / 2), y + int((h - mask_size) / 2)

        mask = 255 - np.asarray(mask)
        cover = Image.fromarray(mask)
        mask = (np.round(mask / np.max(mask))).astype(np.uint8)
        patch = np.zeros((mask_size, mask_size, 4), dtype=np.uint8)
        patch[:, :, :] = np.asarray(font_color)
        patch[:, :, 3] *= mask
        patch = Image.fromarray(patch)
        img.paste(patch, (sx, sy), cover)
        self.canvas = np.asarray(img)

    def _draw_char(self, box_region: tuple, font_color: tuple, char_id: str):
        x, y, x2, y2 = box_region
        # old = self.canvas.copy()[y: y2, x: x2]
        img = Image.fromarray(self.canvas)
        draw = ImageDraw.Draw(img, mode='RGBA')
        if char_id in PUNCTUATION:
            aligment = self.punctuation_alignment[char_id]
            if aligment == 'top':
                pos = (x + self.font_pos_bias[1], y + self.font_pos_bias[0] * 0.1)
            elif aligment == 'mid':
                pos = (x + self.font_pos_bias[1], y + self.font_pos_bias[0])
            else:
                pos = (x + self.font_pos_bias[1], y + self.font_pos_bias[0] * 1.9)
        else:
            pos = (x + self.font_pos_bias[1], y + self.font_pos_bias[0])
        draw.text(pos, char_id, font=self.font, fill=font_color)
        self.canvas = np.asarray(img)

    def _draw_guideline(self, start, end, fix, is_horizontal=True):
        ndot = (end - start) // self.guideline_width
        if is_horizontal:
            lines = [((start + i * self.guideline_width, fix), (start + (i + 1) * self.guideline_width, fix))
                     for i in range(1, ndot, 2)]
        else:
            lines = [((fix, start + i * self.guideline_width), (fix, start + (i + 1) * self.guideline_width))
                     for i in range(1, ndot, 2)]
        for line in lines:
            cv2.line(self.canvas, line[0], line[1], self.guideline_color, self.line_quality)

    @staticmethod
    def get_color_matrices(copybook_page: CopybookPage, color_map: dict):
        color_matrices = []
        for region_size in copybook_page.regions_size:
            color_matrices.append(np.zeros((*region_size, 4), dtype=np.uint8))
        for rgba, positions in color_map.items():
            for region_idx, row, col in positions:
                color_matrices[region_idx][row, col] = rgba
        return color_matrices

    @property
    def punctuation(self):
        return list(self.punctuation_alignment.keys())
