""" 评测结果可视化

    作者：陈禹
    创建日期：05/07/2022
"""

from calligraphy_evaluation.functions.preprocess.utils import get_components_writing_data

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


class Visualizer(object):

    def __init__(self):
        self.ncols = 4
        self.user_color = (255, 50, 50)
        self.user_rect_color = (150, 0, 0)
        self.user_point_color = (175, 0, 0)
        self.user_center_color = (255, 0, 0)
        self.std_color = (50, 50, 255)
        self.std_rect_color = (0, 0, 150)
        self.std_point_color = (0, 0, 175)
        self.std_center_color = (0, 0, 255)

        self.patch_size = (256, 256)  # 单张图片尺寸h, w
        self.pad_size = 14  # 图片四周pad
        self.border_size = 2  # 图片边线宽度
        self.text_pos = (15, 5)  # 文本起始位置y, x

        self.value_path_width = 80  # 数值显示栏宽度
        self.col_size = (self.patch_size[0] + self.pad_size * 2 + self.border_size * 2)
        self.row_size = (self.patch_size[
                             1] + self.pad_size * 2 + self.border_size * 2 + self.value_path_width) * self.ncols
        self.comment_patch_size = (48, self.row_size)  # 评论栏尺寸
        self.value_path_size = (self.col_size, self.value_path_width)  # 数值显示栏尺寸
        self.score_pos = (self.text_pos[0], self.row_size - 100)  # 分数显示在右上角

    def __call__(self, user_wd, user_feat, std_wd, std_feat, result, aligned_user_wd=None, aligned_user_feat=None):
        """ 评测结果可视化
            输入：
                user_wd: 手写字数据
                std_wd: 对应模板字数据
                user_feat: 手写字特征
                std_feat: 模板字特征
                result: 评测结果
            返回：
                img: 可视化图像
        """
        user_cchar_feat, std_cchar_feat, user_comps_feat, std_comps_feat, user_strokes_feat, std_strokes_feat, \
        user_strokes_seq, user_comps_wd, std_comps_wd, user_strokes_wd, std_strokes_wd = \
            self._unpack(user_wd, user_feat, std_wd, std_feat, aligned_user_wd, aligned_user_feat)

        # 绘制整体图像
        cchar_res = result['data']['ensemble']
        cchar_comment = result['comment']['ensemble']
        ensemble_patch = self.draw_ensemble(user_wd, std_wd, user_cchar_feat, std_cchar_feat,
                                            cchar_res, cchar_comment)
        # 绘制部件图像
        comps_result = result['data']['components']
        comp_comment = result['comment']['structure']
        component_patch = self.draw_components(user_comps_wd, std_comps_wd, user_comps_feat, std_comps_feat,
                                               comps_result, comp_comment)
        # 绘制笔划图像
        strokes_result = result['data']['strokes']
        stroke_comment = result['comment']['stroke']
        stroke_patch = self.draw_strokes(user_strokes_wd, std_strokes_wd, user_strokes_feat, std_strokes_feat,
                                         strokes_result, stroke_comment, user_strokes_seq)
        img = np.concatenate([ensemble_patch, component_patch, stroke_patch], axis=0)
        img = self._add_score_text_in_img(img, result['score'])
        return img

    def draw_ensemble(self, user_wd, std_wd, user_feat, std_feat, result, comment):
        labels = self._detach_labels(result)
        values = self._detach_values(result)
        patch = self._draw_patch(user_wd, std_wd, user_rect=user_feat.rect, std_rect=std_feat.rect,
                                 user_focus=user_feat.focus, std_focus=std_feat.focus, labels=labels, values=values)
        h, w, _ = patch.shape
        patch = cv2.copyMakeBorder(patch, 0, 0, 0, self.row_size - w, cv2.BORDER_CONSTANT, value=[255, 255, 255])
        comment_patch = self._make_comment_patch(comment)
        ensemble_patch = np.concatenate([patch, comment_patch], axis=0)
        return ensemble_patch

    def draw_components(self, user_comps_wd, std_comps_wd, user_comps_feat, std_comps_feat,
                        comps_result, comment):
        patches = []
        for user_wd, std_wd, user_feat, std_feat, result in \
                zip(user_comps_wd, std_comps_wd, user_comps_feat, std_comps_feat, comps_result):
            labels = self._detach_labels(result)
            values = self._detach_values(result)
            patch = self._draw_patch(user_wd, std_wd, user_rect=user_feat.rect, std_rect=std_feat.rect,
                                     user_focus=user_feat.focus, std_focus=std_feat.focus, labels=labels, values=values)
            patches.append(patch)
        # 将单个部件图组成行
        row_patches = self._patches_to_row(patches)
        comment_patch = self._make_comment_patch(comment)
        component_patch = np.concatenate([*row_patches, comment_patch], axis=0)
        return component_patch

    def draw_strokes(self, user_strokes_wd, std_strokes_wd, user_strokes_feat, std_strokes_feat,
                     strokes_result, comment, strokes_seq):
        patches = []
        # 原user_strokes_wd为书写顺序，此处与模板笔顺对齐
        user_strokes_wd = [user_strokes_wd[i] for i in strokes_seq]
        for user_wd, std_wd, user_feat, std_feat, result in \
                zip(user_strokes_wd, std_strokes_wd, user_strokes_feat, std_strokes_feat, strokes_result):
            labels = self._detach_labels(result)
            values = self._detach_values(result['pos'])
            user_corners = self.get_corners(user_wd, user_feat.corners)
            std_corners = self.get_corners(std_wd, std_feat.corners)
            img = self._draw_patch(user_wd, std_wd, user_points=user_corners, std_points=std_corners,
                                   labels=labels, values=values)
            patches.append(img)
        row_patches = self._patches_to_row(patches)
        comment_patch = self._make_comment_patch(comment)
        strokes_patch = np.concatenate([*row_patches, comment_patch], axis=0)
        return strokes_patch

    @staticmethod
    def _unpack(user_wd, user_feat,
                std_wd, std_feat,
                aligned_user_wd, aligned_user_feat):
        user_cchar_feat = user_feat.cchar_feat
        aligned_user_cchar_feat = aligned_user_feat.cchar_feat
        std_cchar_feat = std_feat.cchar_feat

        strokes_idx_in_comps = [[i for i in comp_feat.strokes_idx] for comp_feat in user_feat.components_feat]

        user_comps_wd = get_components_writing_data(user_wd, strokes_idx_in_comps)
        std_comps_wd = get_components_writing_data(std_wd)
        user_comps_feat = user_feat.components_feat
        std_comps_feat = std_feat.components_feat

        if aligned_user_wd and aligned_user_feat:
            user_strokes_wd = aligned_user_wd.strokes
            user_strokes_feat = aligned_user_feat.strokes_feat
            user_strokes_seq = aligned_user_cchar_feat.strokes_seq
        else:
            user_strokes_wd = user_wd.strokes
            user_strokes_feat = user_feat.strokes_feat
            user_strokes_seq = user_cchar_feat.strokes_seq
        std_strokes_wd = std_wd.strokes
        std_strokes_feat = std_feat.strokes_feat
        return user_cchar_feat, std_cchar_feat, user_comps_feat, std_comps_feat, user_strokes_feat, std_strokes_feat, \
               user_strokes_seq, user_comps_wd, std_comps_wd, user_strokes_wd, std_strokes_wd

    @staticmethod
    def _detach_labels(data):
        labels = {}
        for key, label in data.items():
            if key.endswith('_label'):
                key_simp = key.split('_')[0]
                labels[key_simp] = str(label)
        return labels

    @staticmethod
    def _detach_values(data):
        values = {}
        for key, value in data.items():
            if isinstance(value, float):
                values[key] = value
        return values

    def _patches_to_row(self, patches):
        patch_in_rows = []
        row_patches = []
        cnt = 0
        while cnt < len(patches):
            row_patches.append(patches[cnt])
            if len(row_patches) == self.ncols:
                patch_in_rows.append(np.concatenate(row_patches, axis=1))
                row_patches = []
            cnt += 1
        if len(row_patches) > 0:
            patch = np.concatenate(row_patches, axis=1)
            h, w, _ = patch.shape
            patch = cv2.copyMakeBorder(patch, 0, 0, 0, self.row_size - w, cv2.BORDER_CONSTANT, value=[255, 255, 255])
            patch_in_rows.append(patch)
        return patch_in_rows

    # TODO: 入参打包
    def _draw_patch(self, user_wd, std_wd, user_rect=None, std_rect=None, user_focus=None, std_focus=None,
                    user_points=None, std_points=None, labels=None, values=None):
        # 叠加图像
        img = np.ones((*std_wd.mat.shape, 3), dtype=np.uint8) * 255
        img[std_wd.mat > 0] = np.array(self.std_color)
        img[user_wd.mat > 0] = np.array(self.user_color)
        # 缩放
        img = cv2.resize(img, (self.patch_size[::-1]))
        # 添加标签文本
        if labels:
            text = ['-'.join([key, label]) for key, label in labels.items() if label]
            text = '  '.join(text)
            cv2.putText(img, text, self.text_pos[::-1], cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1, cv2.LINE_AA)
        # 画外接矩形
        if user_rect and std_rect:
            user_rect = self.trans_xywh_coord(user_rect)
            std_rect = self.trans_xywh_coord(std_rect)
            x1, y1, x2, y2 = xywh2xyxy(user_rect)
            cv2.rectangle(img, (x1, y1), (x2, y2), self.user_rect_color, 1)
            x1, y1, x2, y2 = xywh2xyxy(std_rect)
            cv2.rectangle(img, (x1, y1), (x2, y2), self.std_rect_color, 1)
            # 画中心点
            cy, cx = xywh2center(user_rect) if user_focus is None else self.trans_pt_coord(user_focus)
            cv2.circle(img, (cx, cy), 5, self.user_center_color, 1)
            cy, cx = xywh2center(std_rect) if std_focus is None else self.trans_pt_coord(std_focus)
            cv2.circle(img, (cx, cy), 5, self.std_center_color, 1)
        # 画关键点
        if user_points and std_points:
            for user_point in user_points:
                cy, cx = self.trans_pt_coord(user_point)
                cv2.circle(img, (cx, cy), 5, self.user_point_color, -1)
            for std_point in std_points:
                cy, cx = self.trans_pt_coord(std_point)
                cv2.circle(img, (cx, cy), 5, self.std_point_color, -1)
        # 加外框，加pad
        img = cv2.copyMakeBorder(img, self.border_size, self.border_size, self.border_size, self.border_size,
                                 cv2.BORDER_CONSTANT, value=[0, 0, 0])
        img = cv2.copyMakeBorder(img, self.pad_size, self.pad_size, self.pad_size, self.pad_size,
                                 cv2.BORDER_CONSTANT, value=[255, 255, 255])
        # 添加数值栏
        value_patch = self._make_value_patch(values)
        img = np.concatenate([img, value_patch], axis=1)
        return img

    def _add_score_text_in_img(self, img, scores):
        for idx, (key, value) in enumerate(scores.items()):
            if value is not None:
                pos = (self.score_pos[1], self.score_pos[0] + idx * 50)
                cv2.putText(img, key, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1, cv2.LINE_AA)
                pos = (self.score_pos[1], self.score_pos[0] + idx * 50 + 25)
                cv2.putText(img, '%.4f' % value, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1, cv2.LINE_AA)
        return img

    def _make_comment_patch(self, comment):
        if comment is None:
            return np.ones((*self.comment_patch_size, 3), dtype=np.uint8) * 255
        patches = []
        for comm in comment.split('。'):
            patch = np.ones((*self.comment_patch_size, 3), dtype=np.uint8) * 255
            patch = cv2_add_chinese_text(patch, comm, self.text_pos[::-1], (0, 0, 0))
            patches.append(patch)
        comment_patch = np.concatenate(patches, axis=0)
        return comment_patch

    def _make_value_patch(self, values):
        patch = np.ones((*self.value_path_size, 3), dtype=np.uint8) * 255
        if values is None:
            return patch
        for idx, (key, value) in enumerate(values.items()):
            pos = (self.text_pos[1], self.text_pos[0] + idx * 40)
            cv2.putText(patch, key, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA)
            pos = (self.text_pos[1], self.text_pos[0] + idx * 40 + 20)
            cv2.putText(patch, '%.4f' % value, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA)
        return patch

    @staticmethod
    def get_corners(stroke_wd, corners):
        return [stroke_wd.array[c][:2] for c in corners]

    def trans_xywh_coord(self, xywh):
        x, y, w, h = xywh
        x = round(x * self.patch_size[1])
        y = round(y * self.patch_size[0])
        w = round(w * self.patch_size[1])
        h = round(h * self.patch_size[0])
        return x, y, w, h

    def trans_pt_coord(self, pt):
        y, x = pt
        y = round(y * self.patch_size[0])
        x = round(x * self.patch_size[1])
        return y, x


def xywh2xyxy(xywh):
    x, y, w, h = xywh
    return x, y, x + w, y + h


def xywh2center(xywh):
    x, y, w, h = xywh
    return round(y + h / 2), round(x + w / 2)


def cv2_add_chinese_text(img, text, pos, color=(0, 0, 0), text_size=20):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype('simsun.ttc', text_size, encoding='utf-8')
    draw.text(pos, text, color, font=font)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
