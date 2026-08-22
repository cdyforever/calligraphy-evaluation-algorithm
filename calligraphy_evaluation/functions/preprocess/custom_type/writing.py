""" “书写”数据类，作为下游算法模块统一的输入，包含坐标和图像

    作者：陈禹
    创建日期：03/11/2022
    修改日期：
"""

import cv2
import numpy as np
from PIL import Image

from calligraphy_evaluation.functions.preprocess.custom_type.feature import EvalFeature
from calligraphy_evaluation.functions.preprocess.param import DEFAULT_IMG_SIZE, INIT_IMG_RES, LINE_RES, W_RATIO, W_MIN, \
    NPU, SG_WINDOW, SG_RANK, BURR_PRESS, COVER_RATIO
from calligraphy_evaluation.functions.utils.geom_func import get_euclidean_distance_matrix
from calligraphy_evaluation.functions.utils.optim_track import TrackOptimizer
from calligraphy_evaluation.functions.utils.drawer import TrackDrawer
from calligraphy_evaluation.functions.algorithm.filter_noise import FilterNoise


class WritingData(object):

    def __init__(self, stroke_norm_arrays,
                 size=DEFAULT_IMG_SIZE,
                 init_res=INIT_IMG_RES,
                 line_res=LINE_RES,
                 w_ratio=W_RATIO,  # 压力转换线条宽度
                 w_min=W_MIN,
                 npu=NPU,
                 sg_window=SG_WINDOW,  # 平滑算法参数
                 sg_rank=SG_RANK,
                 burr_press=BURR_PRESS,
                 cover_ratio=COVER_RATIO,
                 optim=True,  # 是否平滑笔画轨迹，若是则strokes对象保存优化后的轨迹，
                 ):
        self._init_res = init_res
        self._line_res = line_res
        self._w_ratio = w_ratio
        self._w_min = w_min
        self._npu = npu
        self._sg_window = sg_window
        self._sg_rank = sg_rank
        # TODO: 拆解为字库模板WritingData和书写WritingData
        self._burr_press = burr_press
        self._cover_ratio = cover_ratio
        self._size = size
        self.optim = optim
        # 整字对象保存原始轨迹
        self._arrays = stroke_norm_arrays
        self.optimizer = TrackOptimizer(w_ratio=self._w_ratio, w_min=self._w_min, npu=self._npu,
                                        sg_window=self._sg_window, sg_rank=self._sg_rank)
        self.drawer = TrackDrawer(size=self._size[::-1], init_res=self._init_res, line_res=self._line_res,
                                  w_ratio=self._w_ratio, w_min=self._w_min)
        self.filter_noise = FilterNoise()
        # 优化轨迹
        if self.optim:
            stroke_norm_arrays = self.supply_timestamp(stroke_norm_arrays)
            stroke_norm_arrays = self.filter_noise(stroke_norm_arrays)
            stroke_norm_arrays = self._filter_strokes_burr(stroke_norm_arrays, self._burr_press)
        # 笔划对象的轨迹用于计算和渲染
        self._strokes = self._arrays_to_strokes(stroke_norm_arrays)
        if self.optim:
            self._strokes = self.filter_strokes_used_for_filling(self._strokes)
        self._img_mat = None

    def filter_strokes_used_for_filling(self, strokes):
        # 当笔画较小时，适当扩大交集比率，r' = (area_t + c) / (area_o + c)
        c = 0.0015 * self._size[0] * self._size[1]
        filtered_strokes = [strokes[0]]
        strokes = strokes[1:]
        while strokes:
            stroke = strokes[0]
            others_mat = np.max(
                    np.concatenate([stroke.mat[np.newaxis, :, :] for stroke in filtered_strokes], axis=0), axis=0)
            others_mask = others_mat > 0
            stroke_mask = stroke.mat > 0
            intersection = np.logical_and(stroke_mask, others_mask)
            ratio = (np.sum(intersection) + c) / (np.sum(stroke_mask) + c)
            if ratio <= self._cover_ratio:
                filtered_strokes.append(stroke)
            strokes = strokes[1:]
        return filtered_strokes

    @staticmethod
    def supply_timestamp(stroke_norm_arrays):
        """ 当前SDK只记录轨迹两端节点时间戳，因此中间点时间戳均匀采样 """
        new_stroke_arrays = []
        for cur_array in stroke_norm_arrays:
            start_t = cur_array[0, 3]
            end_t = cur_array[-1, 3]
            N, D = cur_array.shape
            timestamp = np.linspace(start_t, end_t, N)
            cur_array[:, 3] = timestamp
            new_stroke_arrays.append(cur_array)
        return new_stroke_arrays

    @staticmethod
    def _filter_strokes_burr(stroke_norm_arrays, burr_thresh: float):
        """ 去除笔画头尾毛刺 """
        new_stroke_arrays = []
        for i, cur_array in enumerate(stroke_norm_arrays):
            head, rear = 0, len(cur_array) - 1
            for idx in range(head, len(cur_array)):
                if cur_array[idx, 2] >= burr_thresh or idx >= rear:
                    head = idx
                    break
            for idx in range(rear, -1, -1):
                if cur_array[idx, 2] >= burr_thresh or idx <= head:
                    rear = idx
                    break
            if rear > head:
                new_stroke_arrays.append(cur_array[head: rear + 1])
        return new_stroke_arrays

    def _arrays_to_strokes(self, stroke_norm_arrays):
        """ 笔划轨迹array转笔划数据 """
        strokes = []
        for norm_array in stroke_norm_arrays:
            stroke = StrokeWritingData(norm_array, self._size,
                                       optimizer=self.optimizer, drawer=self.drawer, optim=self.optim)
            # 过滤掉空笔划，即无像素
            if self.optim:
                if np.sum(stroke.mat) > 0:
                    strokes.append(stroke)
            else:
                strokes.append(stroke)
        return strokes

    def _draw(self):
        """ 将笔划轨迹绘制成图像 """
        stroke_mat = np.concatenate([stroke.mat[np.newaxis, :, :]
                                     for stroke in self._strokes], axis=0)
        stroke_mat = np.max(stroke_mat, axis=0)
        return stroke_mat

    def resize(self, img_size):
        self._size = img_size
        for stroke in self._strokes:
            stroke.resize(self._size)
        self._img_mat = self._draw()
        return Image.fromarray(self._img_mat)

    @property
    def strokes(self):
        """ 由笔划轨迹对象组成的列表（有序），其中包含的轨迹（由初始化参数optim决定是否已被优化）参与运算和渲染 """
        return self._strokes

    @property
    def arrays(self):
        """ 原始笔画轨迹列表，
            但在评测时使用的可能是优化后的轨迹（初始化参数optim）
            如果要获取优化后的轨迹，需要从strokes属性中得到每个笔划轨迹对象，再从其中的array属性获取单条轨迹
        """
        return self._arrays

    @property
    def stroke_arrays(self):
        """ 经过重采样和优化后的笔画轨迹列表（由原始笔画轨迹优化而来，若optim为True则优化，反之与原始轨迹一致）
            用于计算书写特征和评测
        """
        return [stroke.array for stroke in self.strokes]

    @property
    def img(self):
        """ 无背景RGBA透明图 """
        img_mat = np.concatenate([self.mat[:, :, np.newaxis] for _ in range(4)], axis=2)
        img_mat[:, :, :3] = 255 - img_mat[:, :, :3]
        return Image.fromarray(img_mat)

    @property
    def size(self):
        return self._size

    @property
    def mat(self):
        if self._img_mat is None:
            self._img_mat = self._draw()
        return self._img_mat

    @property
    def stacked_mat(self):
        """ 堆叠的笔划图像 """
        return np.concatenate([stroke.mat[np.newaxis, :, :] for stroke in self._strokes], axis=0)

    @property
    def max_line_width(self):
        return self._w_ratio + self._w_min


class StdCharWritingData(WritingData):

    def __init__(self,
                 stroke_norm_arrays,
                 # 字库属性
                 name,
                 strokes_name,
                 components,
                 components_name,
                 structure_name,
                 radical_info,
                 # 预计算特征
                 feature: EvalFeature = None,
                 # 其他设置
                 size=DEFAULT_IMG_SIZE,
                 init_res=INIT_IMG_RES,
                 line_res=LINE_RES,
                 w_ratio=W_RATIO,  # 压力转换线条宽度
                 w_min=W_MIN,
                 npu=NPU,
                 sg_window=SG_WINDOW,  # 平滑算法参数
                 sg_rank=SG_RANK,
                 burr_press=BURR_PRESS,
                 cover_ratio=COVER_RATIO,
                 optim=True,
                 ):
        # TODO: 检查数据一致性
        self._name = name
        self._strokes_name = strokes_name
        self._components = components
        self._components_name = components_name
        self._structure_name = structure_name

        self._radical_info = radical_info
        self._feature = feature
        super(StdCharWritingData, self).__init__(stroke_norm_arrays, size,
                                                 init_res, line_res, w_ratio, w_min, npu, sg_window, sg_rank,
                                                 burr_press, cover_ratio, optim)

    @property
    def name(self):
        return self._name

    @property
    def strokes_name(self):
        return self._strokes_name

    @property
    def components(self):
        """ 部件笔划索引标记，如果有，则为模板字 """
        return self._components

    @property
    def components_name(self):
        return self._components_name

    @property
    def structure_name(self):
        return self._structure_name

    @property
    def radical_info(self):
        return self._radical_info

    @property
    def feature(self):
        return self._feature


class StdTrackWritingData(WritingData):

    def __init__(self,
                 stroke_norm_arrays,
                 # 字库属性
                 name,
                 size=DEFAULT_IMG_SIZE,
                 init_res=INIT_IMG_RES,
                 line_res=LINE_RES,
                 w_ratio=W_RATIO,  # 压力转换线条宽度
                 w_min=W_MIN,
                 npu=NPU,
                 sg_window=SG_WINDOW,  # 平滑算法参数
                 sg_rank=SG_RANK,
                 burr_press=BURR_PRESS,
                 cover_ratio=COVER_RATIO,
                 optim=True,
                 ):
        # TODO: 检查数据一致性
        self._name = name
        super(StdTrackWritingData, self).__init__(stroke_norm_arrays=stroke_norm_arrays,
                                                  size=size,
                                                  init_res=init_res,
                                                  line_res=line_res,
                                                  w_ratio=w_ratio,
                                                  w_min=w_min,
                                                  npu=npu,
                                                  sg_window=sg_window,
                                                  sg_rank=sg_rank,
                                                  burr_press=burr_press,
                                                  cover_ratio=cover_ratio,
                                                  optim=optim)

    @property
    def name(self):
        return self._name


class StrokeWritingData(object):

    def __init__(self, array: np.ndarray, size=DEFAULT_IMG_SIZE, label=None, optimizer=None, drawer=None, optim=False):
        self._size = size
        self._label = label
        self._img_mat = None
        self.optimizer = TrackOptimizer() if optimizer is None else optimizer
        self.drawer = TrackDrawer() if drawer is None else drawer

        # 坐标归一化后的轨迹 [y, x, p]，补点、平滑
        self._array = self.optimizer.supply_points(array) if optim else array
        self._array = np.around(self._array, 6)
        self._dm = None

    def resize(self, img_size):
        self._size = img_size
        return Image.fromarray(self.mat)

    @property
    def dm(self):
        if self._dm is None:
            self._dm = get_euclidean_distance_matrix(self._array[:, :2])
        return self._dm

    @property
    def array(self):
        """ 笔划轨迹原数据[x, y, p] """
        return self._array

    @property
    def track(self) -> np.ndarray:
        """ 笔划轨迹[x, y] """
        return self._array[:, :2]

    @property
    def label(self):
        return self._label

    @property
    def img(self):
        return Image.fromarray(self.mat)

    @property
    def size(self):
        return self._size

    @property
    def mat(self):
        if self._img_mat is None:
            self._img_mat = self.drawer.draw_stroke(self._array)
        self._img_mat = cv2.resize(self._img_mat, dsize=self._size[::-1], interpolation=cv2.INTER_AREA)
        return self._img_mat

    @property
    def max_line_width(self):
        return self.drawer.w_ratio + self.drawer.w_min
