""" 整页轨迹视检工具，还原整页点阵轨迹图像

    作者：陈禹
    日期：06/02/2023
"""

from calligraphy_evaluation.functions.preprocess.parser import ParseCopybookWriting
from calligraphy_evaluation.functions.preprocess.utils import sdk_data_to_dms

import asyncio
import json
import numpy as np
from PIL import Image


class VisualizeCopybookDMS(object):

    def __init__(self, loop=None):
        self.loop = loop if loop else asyncio.get_event_loop()
        self.parse_copybook_writing = ParseCopybookWriting()
        self.canvas_size = (3508, 2480)
        self.color = (210, 173, 169, 255)

    def __call__(self, json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            app_data = json.load(f)
        copybook_dms = sdk_data_to_dms(app_data)
        copybook_page = self.loop.run_until_complete(
            self.parse_copybook_writing.get_copybook_page(copybook_dms.page_id))

        self.canvas = self.draw_canvas(self.canvas_size)
        self.box_size = copybook_page.box_size
        for pos, user_wd, std_wd, char_id in self._parse_copybook_dms(copybook_dms):
            box_region = copybook_page.query_region_by_position(pos)
            mask = user_wd.mat
            self.draw_mask(mask, box_region, self.color)
        return self.canvas

    def draw_canvas(self, canvas_size):
        h, w = canvas_size
        canvas = np.zeros((h, w, 4), dtype=np.uint8)
        return canvas

    def draw_mask(self, mask: np.ndarray, box_region: tuple, font_color: tuple):
        x, y, x2, y2 = box_region
        img = Image.fromarray(self.canvas)
        mask = Image.fromarray(mask).convert('L').resize(self.box_size[::-1])
        mask = 255 - np.asarray(mask)
        mask = (np.round(mask / np.max(mask)) * 255).astype(np.uint8)
        mask = Image.fromarray(mask)
        patch = np.zeros((*self.box_size[::-1], 4), dtype=np.uint8)
        patch[:, :, :] = np.asarray(font_color)
        patch[:, :, 3] = mask
        patch = Image.fromarray(patch)
        img.paste(patch, (x, y), patch)
        self.canvas = np.asarray(img)

    def _parse_copybook_dms(self, copybook_dms):
        user_cchars_pos, user_cchars_wd, std_cchars_wd, cchar_id = \
            self.loop.run_until_complete(self.parse_copybook_writing(copybook_dms))
        groups = list(zip(user_cchars_pos, user_cchars_wd, std_cchars_wd, cchar_id))
        return groups


if __name__ == '__main__':
    visual_cpdms = VisualizeCopybookDMS()
    canvas = visual_cpdms('121116161_117535516_20230619122252.json')
    Image.fromarray(canvas).show()
