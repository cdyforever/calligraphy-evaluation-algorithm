# -*- coding: utf-8 -*-
""" “噪点滤除算法”
    输出噪点对应的笔划idx
    作者：陈国栋
    创建日期：05/18/2022
    修改日期：07/04/2023 陈禹
"""
import math
import numpy as np
from calligraphy_evaluation.functions.utils.geom_func import euclidean_distance
from calligraphy_evaluation.functions.algorithm.param import \
    JOINT_DIS, JOINT_PRESS, JOINT_PRESS_DIFF, MIN_PRESS_THRESH, MIN_TRACK_AREA, MIN_POINTS_DIST


class FilterNoise(object):

    def __init__(self):
        self.joint_dis = JOINT_DIS
        self.joint_press = JOINT_PRESS
        self.joint_press_diff = JOINT_PRESS_DIFF
        self.min_press_thresh = MIN_PRESS_THRESH
        self.min_track_area = MIN_TRACK_AREA  # 最小轨迹面积
        self.min_points_dist = MIN_POINTS_DIST

    def __call__(self, stroke_arrays):
        stroke_arrays = self.normalize_strokes_press(stroke_arrays)
        stroke_arrays = self.joint_stroke_arrays(stroke_arrays)
        stroke_arrays = self.filter_filament_in_tracks(stroke_arrays)
        noise_ids = self.get_candidate_noise_tracks(stroke_arrays)
        stroke_arrays = [stroke_array for i, stroke_array in enumerate(stroke_arrays) if i not in noise_ids]
        return stroke_arrays

    @staticmethod
    def normalize_strokes_press(stroke_arrays):
        all_press = np.concatenate([array[:, 2] for array in stroke_arrays])
        max_press = np.max(all_press)
        for cur_array in stroke_arrays:
            cur_array[:, 2] /= max_press
        return stroke_arrays

    def joint_stroke_arrays(self, stroke_arrays):
        """ 断笔合并 """
        if len(stroke_arrays) > 1:
            new_stroke_arrays = []
            last_arr = stroke_arrays[0]
            for cur_arr in stroke_arrays[1:]:
                end_pt, end_press = last_arr[-1, [0, 1]], last_arr[-1, 2]
                start_pt, start_press = cur_arr[0, [0, 1]], cur_arr[0, 2]
                # 当前后相邻笔划的终点和起点相近，且压力均大时，两笔合成一笔
                if euclidean_distance(end_pt, start_pt) < self.joint_dis and \
                        end_press > self.joint_press and start_press > self.joint_press and \
                        np.abs(end_press - start_press) < self.joint_press_diff:
                    last_arr = np.concatenate([last_arr, cur_arr], axis=0)
                else:
                    new_stroke_arrays.append(last_arr)
                    last_arr = cur_arr
            new_stroke_arrays.append(last_arr)
            return new_stroke_arrays
        else:
            return stroke_arrays

    def filter_filament_in_tracks(self, stroke_arrays):
        """
            预处理原始的轨迹，保留有效轨迹并分割因为点阵笔运笔带来的连笔问题
        """
        dst_stroke_arrays = []
        for idx in range(len(stroke_arrays)):
            stroke_array = stroke_arrays[idx]
            stroke_split = self._split_track_by_pressure(stroke_array)
            dst_stroke_arrays.extend(stroke_split)
        return dst_stroke_arrays

    def get_candidate_noise_tracks(self, stroke_arrays):
        """ 获取轨迹列表中疑似噪声轨迹索引，即：面积极小的轨迹
            输入：
                strokes_arrays:
            返回：
                candidate_ids: 轨迹列表中，候选噪声轨迹索引
        """
        candidate_ids = []
        for idx, stroke_array in enumerate(stroke_arrays):
            track_area = self._estimate_track_area(stroke_array)
            if track_area < self.min_track_area:
                candidate_ids.append(idx)
        return candidate_ids

    @staticmethod
    def _estimate_track_area(stroke_array):
        """ 获取轨迹的面积 """
        area = 0
        for i in range(len(stroke_array) - 1):
            ly, lx, lpress, lt = stroke_array[i]
            ry, rx, rpress, rt = stroke_array[i + 1]
            area += euclidean_distance((ly, lx), (ry, rx)) * (lpress + rpress) / 2
        return area

    def _is_connectable(self, track1, track2):
        """ 判断两个轨迹是否可能连接"""
        lx, ly = track1[-1][:2]
        rx, ry = track2[0][:2]
        distance = euclidean_distance((ly, lx), (ry, rx))
        continuation = True if distance < self.min_points_dist else False
        return continuation

    def _split_track_by_pressure(self, stroke_array):
        """ 按照压力值切分轨迹，同时可以滤除起笔（主要是收笔）的多余笔段 """
        pressure = stroke_array[:, 2]
        pressure_mask = np.where(pressure > self.min_press_thresh)[0]
        if len(pressure_mask) == 0:
            return []
        fragment_mark = []
        start = pressure_mask[0]
        for i in range(0, len(pressure_mask) - 1):
            idx_prev = pressure_mask[i]
            idx_next = pressure_mask[i + 1]
            if idx_next - idx_prev > 1:
                end = idx_prev
                fragment_mark.append((start, end))
                start = idx_next
        fragment_mark.append((start, pressure_mask[-1]))
        stroke_split = [stroke_array[start: end + 1] for start, end in fragment_mark]
        return stroke_split
