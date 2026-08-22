# -*- coding: utf-8 -*-
""" "笔划匹配算法", 输入标准模版笔划和手写汉字笔划，输出笔划的匹配对

    接口类型: StrokeMatcher
    接口函数: match 输入模板笔划图像和手写笔划图像, 输出笔划的匹配对
    作者：陈国栋
    创建日期: 04/22/2022
    修改日期: 07/26/2022

"""

import cv2
import math
import numpy as np
from munkres import Munkres
from calligraphy_evaluation.functions.algorithm.match_strokes.stroke_match_model import StrokeMatchModel
from calligraphy_evaluation.functions.preprocess.param import DEFAULT_IMG_SIZE


__all__ = ["MatchStroke"]


def _cosine_metric(x1, x2):
    """
    获取两个特征向量的余弦相似度
    """
    return np.dot(x1, x2) / (np.linalg.norm(x1) * np.linalg.norm(x2))


class MatchStroke(object):

    def __init__(self, model_dir):
        """
        笔划匹配初始化
        """
        self.hausdorff_sd = cv2.createHausdorffDistanceExtractor()
        self.munkres = Munkres()
        self.model_dir = model_dir
        self.stroke_model = StrokeMatchModel(model_dir=self.model_dir)
        self.h, self.w = DEFAULT_IMG_SIZE
    
    def __call__(self, user_wd, std_wd):
        """ 获取部件特征
            输入：
                user_wd: 待检测字writing_data
                std_wd: 模板字writing_data
            返回:
                match_result: 笔划匹配结果列表 每一项为元组。元组第1位为模板笔划索引 第2位为笔序对应的待测字笔划索引
        """
        match_matrix = self._get_match_matrix(user_wd=user_wd, std_wd=std_wd)
        match_result = self.munkres.compute(match_matrix.copy())
        return match_result

    def _get_match_matrix(self, user_wd, std_wd):
        """ 获取部件特征
            输入：
                user_wd: 待检测字writing_data
                std_wd: 模板字writing_data
            返回:
                match_result: 笔划匹配结果列表，每一项为元组。元组第1位为模板笔划索引，第2位为笔序对应的待测字笔划索引
        """
        user_stroke_mat = user_wd.stacked_mat
        user_strokes_pts = self._denormalize_points(user_wd.stroke_arrays)
        src_stroke_mat = std_wd.stacked_mat
        src_strokes_pts = self._denormalize_points(std_wd.stroke_arrays)
        user_stroke_mat = self._refine_stroke_mats(src_stroke_mat, user_stroke_mat)
        src_strokes_feature = self._get_strokes_feature(src_stroke_mat)
        user_strokes_feature = self._get_strokes_feature(user_stroke_mat)
        feature_cosine_matrix = self._get_strokes_feature_cosine_matrix(src_strokes_feature, user_strokes_feature)
        geometry_distance_matrix = self._get_strokes_geometry_distance_matrix(src_strokes_pts, user_strokes_pts)
        distance_matrix = self._weighted_distance_matrix(feature_cosine_matrix, geometry_distance_matrix)
        distance_matrix = self._matrix_fill(distance_matrix)
        return distance_matrix
    
    def analyze_match_result(self, match_result, user_wd, std_wd):
        #TODO: 目前算法无法解决同时存在多余和缺失的情形，缺失笔划有可能因为连笔导致，此时缺失的idx可能是其中任一画
        #      存在同类型缺失的id判断不准确的情形，比如三横缺失最上一横，但是可能会认为缺失中间一横或者最下一横
        """
            获取缺失和多余笔划的ids
                lack_ids: 缺失的ids, 注意缺失是相对标准字而言, 因此返回的是标准字对应的笔划ids
                extra_ids: 多余的ids, 注意多余是相对标准字而言, 因此返回的是手写字对应的笔划ids
        """
        match_dict = {"extra_ids": [], "lack_ids": [], "lack_names": []}
        user_len = len(user_wd.strokes)
        std_len = len(std_wd.strokes)
        strokes_label = std_wd.strokes_name
        if user_len > std_len:
            for std_idx, user_idx in match_result:
                if std_idx >= std_len:
                    match_dict["extra_ids"].append(user_idx)
        elif user_len < std_len:
            for std_idx, user_idx in match_result:
                if user_idx >= user_len:
                    match_dict["lack_ids"].append(std_idx)
                    match_dict["lack_names"].append(strokes_label[std_idx])
        return match_dict
    
    def analyze_photo_match_result(self, user_wd, std_wd):
        """ 
        拍照图片匹配方法
        """
        match_matrix = self._get_match_matrix(user_wd=user_wd, std_wd=std_wd)
        match_result = self.munkres.compute(match_matrix.copy())
        return match_result, match_matrix

    def _matrix_fill(self, matrix):
        """
            将距离矩阵填充为方阵
        """
        height, width = matrix.shape
        side_size = max(height, width)
        max_element = np.max(matrix)
        fill_value = max_element * 100
        square_matrix = np.full((side_size, side_size), fill_value=fill_value, dtype=np.float32)
        square_matrix[:height, :width] = matrix
        return square_matrix

    def _weighted_distance_matrix(self, cosine_distance_matrix, geometry_distance_matrix):
        """ 计算手写笔划和模板笔划的加权距离
            权重为 1 / math.sqrt(1 + cosine)，经验公式
        """
        distance_matrix = geometry_distance_matrix / np.sqrt(1 + cosine_distance_matrix)
        return distance_matrix

    def _get_strokes_feature(self, stroke_mats):
        """
        获取笔划的特征，特征包括两部分 —— 笔划的迹和类型
        """
        strokes_feature = self.stroke_model.infer(stroke_mats)
        return strokes_feature

    def _get_strokes_feature_cosine_matrix(self, src_strokes_feature, user_strokes_feature):
        """
        获取笔划特征向量余弦矩阵
        """
        feature_cosine_matrix = np.inner(src_strokes_feature, user_strokes_feature)
        return feature_cosine_matrix

    def _get_strokes_geometry_distance_matrix(self, src_strokes_pts, user_strokes_pts):
        """ 获取笔划特征向量余弦矩阵 """
        src_num = len(src_strokes_pts)
        user_num = len(user_strokes_pts)
        geometry_distance_matrix = np.zeros((src_num, user_num), np.float32)
        # TODO: 性能优化；断言笔画数一致，只需计算上三角？
        for i in range(src_num):
            for j in range(user_num):
                src_trace = src_strokes_pts[i]
                user_trace = user_strokes_pts[j]
                src_trace_npy = np.array(src_trace)
                user_trace_npy = np.array(user_trace)
                trace_dis = self._trace_distance(src_trace_npy, user_trace_npy)
                geometry_distance_matrix[i, j] = trace_dis
        return geometry_distance_matrix
    
    def _trace_distance(self, src_trace, user_trace):
        """
        获取两个轨迹之间的距离，选择轨迹的起点，中点，终点，计算它们的距离之和
        简化为三点距离，提升算法运行速度
        """
        src_len, user_len = src_trace.shape[0], user_trace.shape[0]
        src_index = [0, src_len // 2, src_len - 1]
        user_index = [0, user_len // 2, user_len - 1]
        src_sample = src_trace[src_index]
        user_sample = user_trace[user_index]
        user_sample_opp = user_sample[::-1]
        dis_sample = src_sample - user_sample
        dis_sample_opp = src_sample - user_sample_opp
        dis = np.sum(np.power(dis_sample, 2),  axis=-1)
        dis_opp = np.sum(np.power(dis_sample_opp, 2),  axis=-1)
        distance = min(np.sum(dis), np.sum(dis_opp)) / 1e5
        return distance
    
    def _refine_stroke_mats(self, origin_mats, stroke_mats):
        """
        将手写笔划归一化到原始模板笔划对应的空间位置
        """
        origin_projection = self._get_char_mat(origin_mats)
        ori_h, ori_w = origin_projection.shape
        ori_x_mean, ori_y_mean, ori_area = self._get_center_and_area(origin_projection)
        stroke_projection = self._get_char_mat(stroke_mats)
        src_x_mean, src_y_mean, src_area = self._get_center_and_area(stroke_projection)
        scale = math.sqrt(ori_area / src_area)
        off_x = ori_x_mean - src_x_mean * scale
        off_y = ori_y_mean - src_y_mean * scale
        mat = np.array([[scale, 0, off_x], [0, scale, off_y]])
        dst_stroke_mats = np.zeros((stroke_mats.shape[0], ori_h, ori_w), dtype=np.uint8)
        for i in range(stroke_mats.shape[0]):
            stroke_mat = stroke_mats[i]
            stroke_affine = cv2.warpAffine(stroke_mat, mat, (ori_w, ori_h))
            dst_stroke_mats[i] = stroke_affine
        return dst_stroke_mats
    
    def _denormalize_points(self, stroke_arrays):
        """
        将归一化点整数据转化为方格中实际的数据
        """
        strokes_pts = []
        for stroke_array in stroke_arrays:
            stroke_pts = []
            for pt in stroke_array:
                y, x, press, t = pt
                x = int(x * self.w)
                y = int(y * self.h)
                stroke_pts.append([x, y])
            strokes_pts.append(stroke_pts)
        return strokes_pts
    
    @staticmethod
    def _get_center_and_area(cv_mat):
        """
        获取图像的中心点和面积
        """
        ret, thresh = cv2.threshold(cv_mat, 0, 1, cv2.THRESH_OTSU)
        yr, xr = np.where(thresh > 0)
        xr = sorted(xr)
        yr = sorted(yr)
        width = xr[-1] - xr[0]
        height = yr[-1] - yr[0]
        x_mean = np.mean(xr)
        y_mean = np.mean(yr)
        area = height * width
        return x_mean, y_mean, area

    @staticmethod
    def _get_char_mat(stroke_mat):
        """
        从笔迹图像获取完整字符图像
        """
        _, img_h, img_w = stroke_mat.shape
        projection = np.zeros((img_h, img_w), dtype=np.uint8)
        for plane_mat in stroke_mat:
            projection[np.where(plane_mat > 0)] = 255
        return projection
    