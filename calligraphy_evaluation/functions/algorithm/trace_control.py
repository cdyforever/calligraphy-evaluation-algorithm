# -*- coding: utf-8 -*-
""" 控笔训练算法
    输入模板轨迹和手写轨迹，输出控笔训练的评价结果
    输出値在 0-1 之间
    作者：陈国栋
    创建日期 10/21/2022
    修改日期：
"""
import cv2
import numpy as np
import math
from skimage import morphology


class ComputeTracesSimilarity(object):

    def __init__(self):
        """
        常量参数设置：
            1, KERNEL_TRACE_DILATE_MIN_SIZE 轨迹核膨胀最小尺寸，用于计算轨迹长度的 IOU
            2, KERNEL_MAT_DILATE_MIN_SIZE 轨迹核膨胀最小尺寸，用于膨胀手写和模板核，计算图像层面的 IOU
            3, KERNEL_MAT_IOU_RATIO 最终得分里轨迹图像 IOU 的占比
            4, KERNEL_TRACE_IOU_RATIO 最终得分里轨迹长度 IOU 的占比
            5, MAX_MOVE_DIS 轨迹移动的距离上限
            6, MOVE_HINGE 轨迹移动的最小间距
            7, DILATE_RATIO 轨迹膨胀系数
        """
        self.KERNEL_TRACE_DILATE_MIN_SIZE = 5
        self.KERNEL_MAT_DILATE_MIN_SIZE = 5
        self.KERNEL_MAT_IOU_RATIO = 0.3
        self.KERNEL_TRACE_IOU_RATIO = 0.7
        self.MOVE_HINGE = 2
        self.MAX_MOVE_DIS_RATIO = 0.04
        self.DILATE_RATIO = 0.05

    def __call__(self, u_stacked_mat, s_stacked_mat):
        """ 控笔练习质量评测
            输入：
                u_stacked_mat: 书写叠堆图像矩阵[C, H, W]，其中C为笔画数
                s_stacked_mat: 标准......
            返回：
                score: 评测分数
        """
        # 反色处理
        if np.mean(u_stacked_mat) > 255 // 2:
            u_stacked_mat = 255 - u_stacked_mat

        assert u_stacked_mat.shape == s_stacked_mat.shape
        c, h, w = u_stacked_mat.shape
        self._update_parameters(size=(h, w))

        s_skel_mat = self._get_skel_mat(s_stacked_mat)
        u_skel_mat = self._get_skel_mat(u_stacked_mat, refer_skel_mat=s_skel_mat)
        area_ratio = self._compute_kernel_intersect(u_skel_mat, s_skel_mat)
        score = area_ratio
        return {'score': score}

    @staticmethod
    def _get_center(mat):
        """
        获取笔划的中心位置
        """
        # TODO: 代码复用，参考geom_feat
        yy, xx = np.where(mat != 0)
        return np.mean(xx), np.mean(yy)

    def _update_parameters(self, size, width=0.8):
        """ 更新评测相似度所需的参数
            输入：
                size: [H，W]
                width: 笔画平均宽度，影响轨迹核膨胀实际尺寸；默认0.8
        """
        max_size = max(size)
        pwidth = max_size * width
        self.max_move_dis = round(max_size * self.MAX_MOVE_DIS_RATIO)
        self.mat_dilate_size = max(math.ceil(pwidth * self.DILATE_RATIO), self.KERNEL_MAT_DILATE_MIN_SIZE)
        self.trace_dilate_size = max(math.ceil(pwidth * self.DILATE_RATIO), self.KERNEL_TRACE_DILATE_MIN_SIZE)

    def _move_strategy(self, user_skeleton_mat, std_skeleton_mat):
        """
        寻找最优的移动方案，移动使得手写 trace 和模板 trace 膨胀后的图像的 IOU 最大
        返回移动策略和移动后的手写笔划骨架图像
        """
        # TODO: 算法复杂度待优化
        dilate_kernel = np.ones((self.trace_dilate_size, self.trace_dilate_size), dtype=np.uint8)
        std_mat_dilate = cv2.dilate(std_skeleton_mat, dilate_kernel)
        save_inter_mat = cv2.bitwise_and(user_skeleton_mat, std_mat_dilate)
        move_strategy = (0, 0)  # 初始移动策略，即不做任何移动
        saved_user_skeleton = user_skeleton_mat
        valid_inter_area = np.sum(save_inter_mat) / 255
        move_strategy_horizon = [(i * self.MOVE_HINGE, 0) for i in range(-self.max_move_dis + 1, self.max_move_dis) if i != 0]
        move_strategy_vertical = [(0, i * self.MOVE_HINGE) for i in range(-self.max_move_dis + 1, self.max_move_dis) if i != 0]
        move_strategy_list = move_strategy_horizon + move_strategy_vertical
        height, width = std_skeleton_mat.shape[:2]
        for i in range(len(move_strategy_list)):
            x_plus, y_plus = move_strategy_list[i]
            matrix = np.array([[1, 0, x_plus], [0, 1, y_plus]], dtype=np.float32)
            user_skeleton_warp = cv2.warpAffine(user_skeleton_mat, matrix, (width, height))
            inter_mat = cv2.bitwise_and(user_skeleton_warp, std_mat_dilate)
            inter_area = np.sum(inter_mat) / 255
            if inter_area > valid_inter_area:
                valid_inter_area = inter_area
                move_strategy = (x_plus, y_plus)
                saved_user_skeleton = user_skeleton_warp
        return move_strategy, saved_user_skeleton

    def _get_mat_iou(self, user_skeleton_mat, std_skeleton_mat):
        """
        获取 kernel trace iou 値
        """
        # TODO: 镜像操作，考虑提取函数
        dilate_kernel = np.ones((self.trace_dilate_size, self.trace_dilate_size), dtype=np.uint8)
        std_mat_dilate = cv2.dilate(std_skeleton_mat, dilate_kernel)
        user_mat_dilate = cv2.dilate(user_skeleton_mat, dilate_kernel)
        inter_mat = cv2.bitwise_and(user_mat_dilate, std_mat_dilate)
        inter_area = np.sum(inter_mat) / 255
        std_area = np.sum(std_mat_dilate) / 255
        area_ratio = inter_area / std_area
        return area_ratio

    def _compute_kernel_intersect(self, user_skeleton_mat, std_skeleton_mat):
        """
        获取 kernel mat iou 和 kernel trace iou
        """
        area_ratio = self._get_mat_iou(user_skeleton_mat, std_skeleton_mat)
        return area_ratio

    def _get_skel_mat(self, stacked_mat, refer_skel_mat=None):
        """ 获取骨架图像矩阵 """
        strokes_skel = []
        for stro_mat in stacked_mat:
            stro_skel_mat = (morphology.skeletonize(stro_mat, method='lee') > 0).astype(np.uint8) * 255
            _, stro_skel_mat = cv2.threshold(stro_skel_mat, 10, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # 当存在参照skel_mat时，尝试移动以向其覆盖
            if refer_skel_mat is not None:
                move_strategy, stro_skel_mat = self._move_strategy(stro_skel_mat, refer_skel_mat)
            strokes_skel.append(stro_skel_mat)
        skel_mat = np.concatenate([stro_skel[np.newaxis, :, :] for stro_skel in strokes_skel], axis=0)
        skel_mat = np.max(skel_mat, axis=0)
        return skel_mat


# if __name__ == "__main__":
#     """
#     测试用例
#     """
#     from calligraphy_evaluation.functions.utils.trace_generator import TraceGenerate
#
#     trace_control = ComputeTracesSimilarity()
#     for _ in range(100):
#         user_stroke_1 = TraceGenerate().horizon_line_random(y_start=0.205, y_bias=0.003)
#         std_stroke_1 = TraceGenerate().horizon_line_random(y_start=0.2, y_bias=0.001)
#         user_stroke_2 = TraceGenerate().slope_line_random(y_bias=0.003, slope_ratio=0.3)
#         std_stroke_2 = TraceGenerate().slope_line_random(slope_ratio=0.3)
#         user_strokes = [user_stroke_1, user_stroke_2]
#         std_strokes = [std_stroke_1, std_stroke_2]
#         user_wd = WritingData(user_strokes)
#         std_wd = WritingData(std_strokes)
#         score = trace_control(user_wd, std_wd)
#         print("final score is : ", score)
