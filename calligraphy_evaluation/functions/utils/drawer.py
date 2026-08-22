""" 轨迹绘制工具，包含：1.笔划高质量还原，2.Gif生成

    作者：陈禹
    创建日期：04/06/2022
"""
from calligraphy_evaluation.functions.utils.cut_line import cut_by_distance
from calligraphy_evaluation.functions.utils.geom_func import euclidean_distance
from calligraphy_evaluation.functions.preprocess.param import DEFAULT_IMG_SIZE, INIT_IMG_RES, LINE_RES, W_RATIO, W_MIN, GIF_FPS, GIF_DPS

import numpy as np
import cv2
from shapely.geometry import LineString
from PIL import Image, ImageDraw, ImageFont


class TrackDrawer(object):

    def __init__(self, size=DEFAULT_IMG_SIZE, init_res=INIT_IMG_RES, line_res=LINE_RES, w_ratio=W_RATIO, w_min=W_MIN):
        self.img_size = size
        self.init_res = init_res
        self.min_length = init_res / line_res  # 绘制笔划时，构成图像的最短线条长度
        self.w_ratio = w_ratio
        self.w_min = w_min

    def draw_stroke(self, array, reverse=False):
        """ 笔划轨迹还原成图像 """
        N, _ = array.shape
        points_yx = (array[:, :2] * self.init_res).reshape(-1, 2)  # 前2维为yx，从归一化坐标还原到高分辨率坐标
        # TODO: 宽度与还原清晰度解耦
        points_w = (array[:, 2] * self.w_ratio + self.w_min).reshape(-1, 1)
        points = np.concatenate([points_yx, points_w], axis=1).round().astype(np.int32)
        stroke_mat = np.zeros((self.init_res, self.init_res), dtype=np.uint8)
        point_1 = points[0]
        if len(points) > 1:
            last_w = point_1[2]
            for i in range(1, len(points)):  # 取两点之间的线段，所以此处是1-N
                point_2 = points[i]
                y_1, x_1, w_1 = point_1
                y_2, x_2, w_2 = point_2
                dis = max(abs(y_1 - y_2), abs(x_1 - x_2))
                cur_w = int(round((w_1 + w_2) / 2))
                w = int(round((cur_w + last_w) / 2))
                if dis >= self.min_length:  # 如果两点间隔够远，则画线
                    if w > 0:
                        cv2.line(stroke_mat, (x_1, y_1), (x_2, y_2), (255,), w)
                    point_1 = point_2
                else:  # 如果两点间隔过近，则跳过，更新宽度
                    point_1[2] = cur_w
                last_w = w
        else:
            y, x, w = points[0]
            cv2.circle(stroke_mat, (x, y), int(round(w/2)), (255,), -1)
        # stroke_mat = cv2.GaussianBlur(stroke_mat, (5, 5), 1)  # 5x5滤波核，缓解锯齿
        stroke_mat = cv2.resize(stroke_mat, dsize=self.img_size[::-1], interpolation=cv2.INTER_AREA)
        return stroke_mat if reverse is False else 255 - stroke_mat

    def draw_tracks(self, arrays: list, reverse=False):
        """ 绘制一组轨迹
            输入:
                arrays: 列表，包含N各轨迹；每个轨迹由若干轨迹点组成；轨迹点xyw，均在[0, 1]
                reverse: 是否反色。False黑底白字，True白底黑字
            返回：
                mat: 单通道图像矩阵
        """
        strokes_mat = []
        for array in arrays:
            strokes_mat.append(self.draw_stroke(array))
        mat = np.concatenate([stroke_mat[np.newaxis, :, :] for stroke_mat in strokes_mat], axis=0)
        mat = np.max(mat, axis=0)
        return mat if reverse is False else 255 - mat


class TrackGifDrawer(TrackDrawer):

    def __init__(self,
                 size=DEFAULT_IMG_SIZE,
                 init_res=INIT_IMG_RES,
                 line_res=LINE_RES,
                 w_ratio=W_RATIO,
                 w_min=W_MIN,
                 # gif参数
                 fps=GIF_FPS,  # 每秒帧数
                 dps=GIF_DPS,  # 每秒笔划距离
                 ):
        super(TrackGifDrawer, self).__init__(size, init_res, line_res, w_ratio, w_min)
        self.duration = 1 / fps
        self._dps = dps
        self._dpf = dps / fps

    def draw_cchar_gif(self, arrays, reverse=False):
        """ 绘制构成gif的图像序列
            输入：
                arrays: 笔划轨迹列表
                reverse: 是否反色
            返回：
                imgs: 图像列表
        """
        imgs = []
        cur = np.zeros(self.img_size, dtype=np.uint8)
        for array in arrays:
            tracks = self._get_track_in_each_frame(array[:, :3])
            for track in tracks:
                img = self.draw_stroke(track)
                cur = np.max([img, cur], axis=0)
                imgs.append(cur if not reverse else 255 - cur)
        return imgs

    def _get_track_in_each_frame(self, array):
        # TODO: 按时间戳截取每帧
        tracks = []
        # 按定长循环截取
        cnt = 0
        while len(array) > 1:
            array_fst, array_sec = self._cut_stroke_by_distance(array, self._dpf)
            tracks.append(array_fst)
            # 更新带截取的部分
            array = array_sec
            cnt += 1
        return tracks

    @staticmethod
    def _cut_stroke_by_distance(array, distance):
        """ 按距离截断笔划
            输入：
                array: 笔划轨迹数组
                distance: 截断距离
            返回：
                array_fst: 前一段轨迹
                array_sec: 后一段轨迹
        """
        line = LineString(array[:, :2])
        _, (idx, offset_label, offset) = cut_by_distance(line, distance)
        if offset_label:  # 距离落在两点之间则补点bp，以新点bp为断点
            w_1 = euclidean_distance(array[idx - 1, :2], offset)
            w_2 = euclidean_distance(offset, array[idx, :2])
            w_sum = w_1 + w_2
            w_1 /= w_sum
            w_2 /= w_sum
            # 以与前后两点的距离为权重，插入press
            bp_press = w_1 * array[idx - 1, 2] + w_2 * array[idx, 2]
            bp = np.array([offset[0], offset[1], bp_press]).reshape(1, -1)
            array_fst = np.concatenate([array[:idx], bp], axis=0)
            array_sec = np.concatenate([bp, array[idx + 1:]], axis=0)
        else:  # 距离落在现有点i上，则以点i为断点
            array_fst = array[:idx]
            array_sec = array[idx:]
        return array_fst, array_sec


class TTFImageGenerator(object):

    def __init__(self, ttf_path: str, size=DEFAULT_IMG_SIZE, font_margin: float = 0.09):
        self.size = size
        self.ttf_path = ttf_path
        self.font_margin = font_margin
        self.font, self.font_size, self.font_pos = self.get_font()

    def get_font(self):
        length = min(self.size)
        font_size = int(round(length * (1 - 2 * self.font_margin)))
        font = ImageFont.truetype(self.ttf_path, size=font_size)
        pos_bias = int(round(length * self.font_margin))
        return font, font_size, (pos_bias, pos_bias)

    def __call__(self, char_id: str, mode: str = 'RGB', color=(0, 0, 0)):
        zone = Image.new(mode, self.size, (255, 255, 255))
        draw = ImageDraw.Draw(zone, mode=mode)
        draw.text(self.font_pos, char_id, font=self.font, fill=color)
        mat = np.array(zone)
        if mode == 'RGBA':
            mat[:, :, 3][mat[:, :, 0] > 70] = 0
        return mat

    def align(self, mat):
        pass
