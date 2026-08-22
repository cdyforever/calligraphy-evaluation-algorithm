""" Radical特征计算模块

    作者 陈国栋
    创建日期 09/14/2022
"""

import cv2
import math
import numpy as np
from shapely.geometry import Polygon
from calligraphy_evaluation.functions.utils.geom_func import euclidean_distance

"""
阈值常量
"""
LENGTH_THRESH = 0.2
SHAPE_THRESH = 0.2
ANGLE_THRESH = 0.26


class RadicalFeatureCompute:

    def __init__(self):
        pass

    def get_common_msg(self, user_part_msg, std_part_msg):
        """
        获取标准字和手写字的笔划轨迹, 拐点, 压力值, 部件box 等信息
        """
        self.user_part_strokes_pts = user_part_msg["part_strokes_pts"]
        self.user_part_strokes_corner = user_part_msg["part_strokes_corner"]
        self.user_stroke_arrays_press = user_part_msg["part_strokes_press"]
        self.user_part_box =  user_part_msg["part_rect"]
        self.user_part_strokes_message = user_part_msg["part_strokes_message"]
        self.user_parts = user_part_msg["parts"]
        self.std_part_strokes_pts = std_part_msg["part_strokes_pts"]
        self.std_part_strokes_corner = std_part_msg["part_strokes_corner"]
        self.std_stroke_arrays_press = std_part_msg["part_strokes_press"]
        self.std_part_box =  std_part_msg["part_rect"]
        self.std_part_strokes_message = std_part_msg["part_strokes_message"]
        self.std_parts = std_part_msg["parts"]
        return

    @staticmethod
    def _get_stroke_rect(stroke_pts):
        """
        获取轨迹包围框
        """
        left, top = np.min(stroke_pts, axis=0)
        right, bottom = np.max(stroke_pts, axis=0)        
        return left, top, right, bottom

    def _get_stroke_hw_ratio(self, stroke_pts):
        stroke_width, stroke_height = np.max(stroke_pts, axis=0) - np.min(stroke_pts, axis=0)
        hw_ratio = stroke_height / stroke_width
        return hw_ratio

    def _get_poly_from_strokes(self, part_strokes_pts, part_strokes_corner):
        corner_pts = []
        for corner, pts in zip(part_strokes_corner, part_strokes_pts):
            corner_pts.extend([pts[idx] for idx in corner])
        corner_pts = np.array(corner_pts)
        convex = cv2.convexHull(corner_pts, clockwise=True, returnPoints=True)
        convex = np.squeeze(convex)
        poly = Polygon(convex)
        return poly, corner_pts

    def _get_stroke_start_end_gap(self, start_idx, end_idx, part_strokes_pts):
        start_start, start_end = part_strokes_pts[start_idx][0], part_strokes_pts[start_idx][-1]
        end_start, end_end = part_strokes_pts[end_idx][0], part_strokes_pts[end_idx][-1]
        start_distance = euclidean_distance(start_start, end_start)
        end_distance = euclidean_distance(start_end, end_end)
        divergence = end_distance - start_distance
        return divergence

    def get_radical_shape_similarity(self):
        """
        计算标准件和手写件形状相似度
        方法是 获取手写件全部的corners 然后获取其对应的凸多边形 之后根据标准件对应的凸多边形的大小和位置，获取转移矩阵
        使用转移矩阵将手写件的corners进行仿射变换 之后获取其对应的凸多边形 最后计算他们的 IOU 值 该数值作为形状的相似度
        """
        user_poly, corner_pts = self._get_poly_from_strokes(self.user_part_strokes_pts, self.user_part_strokes_corner)
        std_poly, _ = self._get_poly_from_strokes(self.std_part_strokes_pts, self.std_part_strokes_corner)
        poly1_cx, poly1_cy = user_poly.centroid.x, user_poly.centroid.y
        poly2_cx, poly2_cy = std_poly.centroid.x, std_poly.centroid.y
        area1 = user_poly.area
        area2 = std_poly.area
        scalex, scaley = math.sqrt(area2 / area1), math.sqrt(area2 / area1)
        bias_x = poly2_cx - poly1_cx * scalex
        bias_y = poly2_cy - poly1_cy * scaley
        transformer = np.array([[scalex, 0, 0], [0, scaley, 0], [bias_x, bias_y, 1]])
        corner_pts_pad = np.hstack((corner_pts, np.ones((corner_pts.shape[0], 1))))
        corner_transformer = np.matmul(corner_pts_pad, transformer)
        corner_transformer = corner_transformer[:, :2].astype(np.int)
        user_transformer_convex = cv2.convexHull(corner_transformer, clockwise=True, returnPoints=True)
        user_transformer_convex = np.squeeze(user_transformer_convex)
        poly1_transformer = Polygon(user_transformer_convex)
        interarea = poly1_transformer.intersection(std_poly).area
        unionarea = poly1_transformer.union(std_poly).area
        similarity = int(100 * interarea / unionarea)
        return similarity

    def stroke_gap_direction(self, stroke_ids, keyword):
        """
        判断开口方向是否跟标准字相同
        判断的方法是: 根据开口方向,选择对应的笔划idx,然后判断端点间距。如果手写字端点间距,跟标准字一致,则认为开口方向一致。
        比如开口向上，则判断左右两个笔划，上端点间和下端点间的距离，上端点间距离更长，则认为开口向上。
        """
        start_idx, end_idx = stroke_ids
        user_divergence = self._get_stroke_start_end_gap(start_idx, end_idx, self.user_part_strokes_pts)
        std_divergence = self._get_stroke_start_end_gap(start_idx, end_idx, self.std_part_strokes_pts)
        compare = True if user_divergence * std_divergence > 0 else False
        return compare

    def _get_stroke_rects(self, align_stroke_ids, part_strokes_pts):
        part_stroke_rects = []
        for idx in align_stroke_ids:
            stroke_pts = part_strokes_pts[idx]
            part_stroke_rects.append(self._get_stroke_rect(stroke_pts))
        part_stroke_rects = np.array(part_stroke_rects)
        return part_stroke_rects

    def stroke_edge_align(self, align_stroke_ids, align_side):
        """
        获取部件内笔划端点的对齐方向
        方法是: 计算笔划们的端点位置。然后计算这些端点在四个方向上的标准差, 如果标准差小于10, 则认为在该方向上对齐
        """
        user_stroke_rects = self._get_stroke_rects(align_stroke_ids, self.user_part_strokes_pts)
        std_stroke_rects = self._get_stroke_rects(align_stroke_ids, self.std_part_strokes_pts)
        user_std_position = user_stroke_rects.std(axis=0)
        if align_side == "SAME":
            user_position = user_stroke_rects[:, 3].tolist()
            std_position = std_stroke_rects[:, 3].tolist()
            align_result = True if (user_position[-1] - user_position[0]) * (std_position[-1] - std_position[0]) >= 0 else False
        else:
            user_align_list = [i for i in range(len(user_std_position)) if user_std_position[i] < 10]
            align_result = True if int(align_side) in user_align_list else False
        return align_result

    def stroke_center_align(self, align_stroke_ids, keyword):
        """
        获取部件内笔划中点的位置关系
        keyword LARC表示呈现左弧, RARC表示呈现右弧形
        判断方法是，获取 align_stroke_ids 对应的笔划的中点，如果是左侧圆弧，则中间的笔划的中心比首尾靠左，如果是右侧圆弧，则中间的笔划中心比首尾的笔划靠右
        """
        align_size = len(align_stroke_ids)
        center_list = []
        for idx in align_stroke_ids:
            stroke_pts = self.user_part_strokes_pts[idx]
            center = np.mean(stroke_pts, axis=0)
            center_list.append(center)
        if keyword == "LARC":
            compare = True if center_list[align_size // 2][0] < center_list[0][0] and center_list[align_size // 2][0] < center_list[-1][0] else False
        elif keyword == "RARC":
            compare = True if center_list[align_size // 2][0] > center_list[0][0] and center_list[align_size // 2][0] > center_list[-1][0] else False
        else:
            compare = True
        return compare

    def stroke_segment_compare(self, stroke_seg_ids, keyword):
        """
        笔段间尺寸对比
        LT GT 表示长或者短于，但是很多情况下，我们需要比较其跟标准的笔段间的尺寸比例是否一致，此时 keyword 为 SAME
        此时判断方法是，手写的笔段长度比跟标准的笔段长度比的差距在 LENGTH_THRESH 以内，否则不一致
        """
        idx1, partidx1 = stroke_seg_ids[0]
        idx2, partidx2 = stroke_seg_ids[1]
        user_len1 = self.user_part_strokes_message[idx1].length * self.user_part_strokes_message[idx1].ratios[partidx1]
        user_len2 = self.user_part_strokes_message[idx2].length * self.user_part_strokes_message[idx2].ratios[partidx2]
        std_len1 = self.std_part_strokes_message[idx1].length * self.std_part_strokes_message[idx1].ratios[partidx1]
        std_len2 = self.std_part_strokes_message[idx2].length * self.std_part_strokes_message[idx2].ratios[partidx2]
        if keyword == "SAME":
            compare = False if abs(std_len1 / std_len2 - user_len1 / user_len2) >= LENGTH_THRESH else True
        elif keyword == "LT":
            compare = False if user_len1 >= user_len2 else True
        elif keyword == "GT":
            compare = False if user_len1 <= user_len2 else True
        else:
            compare = True
        return compare

    def stroke_compare(self, stroke_ids, keyword):
        """
        笔划间尺寸对比
        LT GT 表示长或者短于，但是很多情况下，我们需要比较其跟标准的笔划间的尺寸比例是否一致，此时 keyword 为 SAME
        此时判断方法是，手写的笔段长度比跟标准的笔段长度比的差距在 LENGTH_THRESH 以内，否则不一致
        """
        assert keyword in ["SAME", "LT", "GT"], "目前的形状描述有三种"
        idx1, idx2 = stroke_ids
        user_len1 = self.user_part_strokes_message[idx1].length
        user_len2 = self.user_part_strokes_message[idx2].length
        std_len1 = self.std_part_strokes_message[idx1].length
        std_len2 = self.std_part_strokes_message[idx2].length
        if keyword == "SAME":
            compare = False if abs(std_len1 / std_len2 - user_len1 / user_len2) >= LENGTH_THRESH else True
        elif keyword == "LT":
            compare = False if user_len1 >= user_len2 else True
        elif keyword == "GT":
            compare = False if user_len1 <= user_len2 else True
        else:
            compare = True
        return compare

    def part_shape(self, part_ids, keyword):
        """
        偏旁的形状
        通常是宽高比, "flat", "narrow" 分别对应高宽比小于1, 以及大于1, "SAME"则表示宽高比跟标准件接近
        """
        part_idx = part_ids[0]
        assert keyword in ["SAME", "NARROW", "FLAT"], "目前的形状描述有三种"
        assert part_idx in [0, 1], "目前的part idx只有0和1两种"
        _, _, user_w, user_h = self.user_part_box
        _, _, std_w, std_h = self.std_part_box
        std_hw_ratio = std_h / std_w
        user_hw_ratio = user_h / user_w
        if keyword == "SAME":
            if std_hw_ratio < 1:
                compare = False if user_hw_ratio - std_hw_ratio > SHAPE_THRESH else True
            else:
                compare = False if user_hw_ratio - std_hw_ratio < - SHAPE_THRESH else True
        elif keyword == "NARROW":
            compare = False if user_hw_ratio < 1 + SHAPE_THRESH else True
        elif keyword == "FLAT":
            compare = False if user_hw_ratio > 1 - SHAPE_THRESH else True
        else:
            compare = True
        return compare

    def stroke_shape(self, chose_stroke_ids, keyword):
        """
        笔划的形状
        通常是宽高比, "flat", "narrow" 分别对应高宽比小于1, 以及大于1, "SAME"则表示宽高比跟标准件接近
        """
        assert keyword in ["SAME", "NARROW", "FLAT"], "目前的形状描述有三种"
        chose_stroke_idx = chose_stroke_ids[0]
        user_hw_ratio = self._get_stroke_hw_ratio(self.user_part_strokes_pts[chose_stroke_idx])
        std_hw_ratio = self._get_stroke_hw_ratio(self.std_part_strokes_pts[chose_stroke_idx])
        if keyword == "SAME":
            if std_hw_ratio < 1:
                compare = False if user_hw_ratio - std_hw_ratio > SHAPE_THRESH else True
            else:
                compare = False if user_hw_ratio - std_hw_ratio < - SHAPE_THRESH else True
        elif keyword == "NARROW":
            compare = False if user_hw_ratio < 1 + SHAPE_THRESH else True
        elif keyword == "FLAT":
            compare = False if user_hw_ratio > 1 - SHAPE_THRESH else True
        else:
            compare = True
        return compare

    def stroke_position(self, chose_stroke_ids, keyword):
        """
        笔划跟偏旁的位置关系
        "HC" "HL" "HR" "VC" "VU" "VD", 分别表示水平和垂直方向上的位置关系
        因此，只需要判断笔划的中心和部件的中心的对应关系即可，其中居中需要距离在 10% 以内
        """
        assert keyword in ["HC", "HL", "HR", "VC", "VU", "VD"], "目前的位置关系只有六种"
        stroke_idx = chose_stroke_ids[0]
        user_x, user_y, user_w, user_h = self.user_part_box
        box_center_x, box_center_y = user_x + user_w / 2, user_y + user_h / 2
        chose_stroke_pts = self.user_part_strokes_pts[stroke_idx]
        center = np.mean(chose_stroke_pts, axis=0)
        if keyword == "HC":
            compare = False if abs(box_center_x - center[0] / 256) > 0.1 else True
        if keyword == "HL":
            compare = False if box_center_x - center[0] / 256 < 0 else True
        if keyword == "HR":
            compare = False if center[0] / 256 - box_center_x < 0 else True
        if keyword == "VC":
            compare = False if abs(box_center_y - center[1] / 256) > 0.1 else True
        if keyword == "VU":
            compare = False if box_center_y - center[1] / 256 < 0 else True
        if keyword == "VD":
            compare = False if center[1] / 256 - box_center_y < 0 else True
        return compare

    def stroke_space(self, chose_stroke_ids, keyword):
        """
        笔划之间的间距
        "SAME" 表示间距相等，"DIFF" 表示间距不等
        """
        strokes_space_distance_list = []
        for i in range(len(chose_stroke_ids) - 1):
            start_idx, end_idx = i, i + 1
            start_stroke = self.user_part_strokes_pts[start_idx]
            end_stroke = self.user_part_strokes_pts[end_idx]
            start_stroke_center_pt = start_stroke[len(start_stroke) // 2]
            if len(end_stroke) < 4:
                end_inner_pts = end_stroke
            else:
                end_inner_pts = end_stroke[len(end_stroke) // 4 : 3 * len(end_stroke) // 4]
            stroke_space_dis_list = [euclidean_distance(pt, start_stroke_center_pt) for pt in end_inner_pts]
            stroke_space_dis =  min(stroke_space_dis_list)
            strokes_space_distance_list.append(stroke_space_dis)
        space_distance_std = np.std(np.array(strokes_space_distance_list), ddof = 1)
        if keyword == "SAME":
            compare = True if space_distance_std < 15 else False
        else:
            compare = True if space_distance_std > 10 else False
        return compare

    def _get_stroke_segment_angle(self, stroke_idx, segment_idx, part_strokes_pts, part_strokes_corner):
        chose_value = segment_idx
        chose_stroke_pts = part_strokes_pts[stroke_idx]
        chose_stroke_corner = part_strokes_corner[stroke_idx]
        if segment_idx >= len(chose_stroke_corner) - 1:
            chose_value = len(chose_stroke_corner) - 2
        chose_stroke_start = chose_stroke_pts[chose_stroke_corner[chose_value]]
        chose_stroke_end = chose_stroke_pts[chose_stroke_corner[chose_value + 1]]
        sx, sy = chose_stroke_start
        ex, ey = chose_stroke_end
        angle = math.atan((ey - sy) / (ex - sx)) if ex != sx else math.atan((ey - sy) / 1e-7)
        return angle

    def stroke_segment_angle(self, stroke_seg_ids, keyword):
        """
        笔段的角度
        如果标准件的角度在 -15 - 15 (弧度0.26)之间，则手写角度需要跟标准件的角度方向一致
        如果标准件的角度大于 15 或者小于 -15, 则手写角度需要至少大于 15/2 或者小于 -15/2。
        """
        stroke_idx, segment_idx = stroke_seg_ids
        user_angle = self._get_stroke_segment_angle(stroke_idx, segment_idx, self.user_part_strokes_pts, self.user_part_strokes_corner)
        std_angle = self._get_stroke_segment_angle(stroke_idx, segment_idx, self.std_part_strokes_pts, self.std_part_strokes_corner)
        if std_angle + ANGLE_THRESH < 0:
            compare = False if user_angle > - ANGLE_THRESH / 2 else True
        elif std_angle - ANGLE_THRESH > 0:
            compare = False if user_angle < ANGLE_THRESH / 2 else True
        else:
            compare = False if std_angle * user_angle <= 0 else True
        return compare

    def stroke_angle(self, stroke_ids, keyword):
        """
        笔划的角度
        目前使用的 keyword 只有 SAME
        如果标准件的角度在 -15 - 15 (弧度0.26)之间，则手写角度需要跟标准件的角度方向一致
        如果标准件的角度大于 15 或者小于 -15, 则手写角度需要至少大于 15/2 或者小于 -15/2
        """
        compare_list = []
        for stroke_idx in stroke_ids:
            chose_stroke_pts = self.user_part_strokes_pts[stroke_idx]
            chose_stroke_corner = self.user_part_strokes_corner[stroke_idx]
            usx, usy = chose_stroke_pts[chose_stroke_corner[0]]
            uex, uey = chose_stroke_pts[chose_stroke_corner[-1]]
            chose_stroke_pts = self.std_part_strokes_pts[stroke_idx]
            chose_stroke_corner = self.std_part_strokes_corner[stroke_idx]
            ssx, ssy = chose_stroke_pts[chose_stroke_corner[0]]
            sex, sey = chose_stroke_pts[chose_stroke_corner[-1]]
            std_angle = math.atan((sey - ssy) / (sex - ssx)) if sex != ssx else math.atan((sey - ssy) / 1e-7)
            user_angle = math.atan((uey - usy) / (uex - usx)) if uex != usx else math.atan((uey - usy) / 1e-7)
            if std_angle + ANGLE_THRESH < 0:
                compare = False if user_angle > - ANGLE_THRESH / 2 else True
            elif std_angle - ANGLE_THRESH > 0:
                compare = False if user_angle < ANGLE_THRESH / 2 else True
            else:
                compare = False if std_angle * user_angle <= 0 else True
            compare_list.append(compare)
        compare_result = False if False in compare_list else True
        return compare_result

    def part_size_compare(self, part_ids, keyword):
        """
        部件間相对大小
        keyword LT表示部件0小于部件1, GT则表示大于。SAME 则表示跟标准件的 size 比例一致。
        这里直接比较 box 的面积 LT 需要面积比小于0.8 GT 需要面积比大于 1.2
        如果为 SAME 则需要跟标准件的面积比的差距的绝对值在 0.2 之间。
        """
        part_idx, compare_idx = part_ids
        user_box1 = self.user_parts[part_idx].rect
        user_box2 = self.user_parts[compare_idx].rect
        user_area1 = user_box1[2] * user_box1[3]
        user_area2 = user_box2[2] * user_box2[3]
        std_box1 = self.std_parts[part_idx].rect
        std_box2 = self.std_parts[compare_idx].rect
        std_area1 = std_box1[2] * std_box1[3]
        std_area2 = std_box2[2] * std_box2[3]
        if keyword == "LT":
            compare = True if user_area1 / user_area2 <= 1 - SHAPE_THRESH else False
        elif keyword == "GT":
            compare = True if user_area1 / user_area2 >= 1 + SHAPE_THRESH else False
        else:
            compare = True if abs(user_area1 / user_area2 - std_area1 / std_area2) < SHAPE_THRESH else False
        return compare

    def part_position(self, part_ids, keyword):
        """
        部件間相对位置
        keyword 为 RT LT CLT CRT CUT CDT 
        根据中心位置的相对位置，判断是否符合。
        """
        assert keyword in ["RT", "LT", "CLT", "CRT", "CUT", "CDT"], "目前的位置关系只有六种"
        part_idx, compare_idx = part_ids
        box1 = self.user_parts[part_idx].rect
        box2 = self.user_parts[compare_idx].rect
        if keyword == "RT":
            compare = True if box1[2] + box1[0] > box2[2] + box2[0] else False
        if keyword == "LT":
            compare = True if box1[0] < box2[0] else False
        if keyword == "CLT":
            compare = True if box1[2] / 2 + box1[0] < box2[2] / 2 + box2[0] else False
        if keyword == "CRT":
            compare = True if box1[2] / 2 + box1[0] > box2[2] / 2 + box2[0] else False
        if keyword == "CUT":
            compare = True if box1[3] / 2 + box1[1] < box2[3] / 2 + box2[1] else False
        if keyword == "CDT":
            compare = True if box1[3] / 2 + box1[1] > box2[3] / 2 + box2[1] else False
        return compare

    def stroke_tail_feature(self, stroke_ids, keyword):
        """
        笔划末端特征 —— 垂露 OR 笔锋
        如果是垂露，则尾部的压力均值不小于全笔划压力均值
        如果是笔锋，则尾部的压力均值小于全笔划，这里设定了一个阈值
        需要注意的是，考虑到很多笔划有尾巴，或者带出的部分，因此这里只取笔划向下的部分（目前的垂露悬针都是竖画），以此为依据对笔划进行截断。
        """
        assert keyword in ["SHARP", "BLUNT"], "目前末端特征有两种"
        stroke_idx = stroke_ids[0]
        user_chose_stroke_pts = self.user_part_strokes_pts[stroke_idx]
        user_chose_stroke_press =  self.user_stroke_arrays_press[stroke_idx]
        valid_user_chose_stroke_press = user_chose_stroke_press[: len(user_chose_stroke_press) // 2]
        for i in range(len(user_chose_stroke_press) // 2, len(user_chose_stroke_press) - 2):
            if user_chose_stroke_pts[i + 1][1] <= user_chose_stroke_pts[i][1]:
                break
            valid_user_chose_stroke_press.append(user_chose_stroke_press[i])
        user_chose_stroke_press_npy = np.array(valid_user_chose_stroke_press)
        user_chose_stroke_length = len(valid_user_chose_stroke_press)
        user_stroke_mean_press = np.mean(user_chose_stroke_press_npy)
        user_stroke_tail_mean_press = np.mean(user_chose_stroke_press_npy[-user_chose_stroke_length // 6 : -1])
        if keyword == "SHARP":
            compare = False if user_stroke_mean_press - user_stroke_tail_mean_press < 0 else True
        if keyword == "BLUNT":
            compare = True if user_stroke_mean_press - 1.25 * user_stroke_tail_mean_press < 0 else False
        return compare

    def stroke_cross(self, stroke_ids, keyword):
        """
        笔划相离相切
        其中 disjoints 是相离 tangency 是相切
        根据第二个参数，判断选取的源笔划的点，然后判断其跟目标笔划的全部点的最短距离
        如果最短距离小于 15 则认为相切，大于 15 则认为相离
        """
        cross_position, cross_type = keyword.split("_")
        cross_idx, other_idx = stroke_ids
        if cross_position == "left":
            cross_pt = self.user_part_strokes_pts[cross_idx][0]
            other_pts = self.user_part_strokes_pts[other_idx]
            distance_list = [math.sqrt((pt[0] - cross_pt[0]) * (pt[0] - cross_pt[0]) + (pt[1] - cross_pt[1]) * ((pt[1] - cross_pt[1])))  for pt in other_pts]
            if cross_type == "tangency":
                compare = True if min(distance_list) < 15 else False
            elif cross_type == "disjoints":
                compare = True if min(distance_list) > 10 else False
        if cross_position == "right":
            cross_pt = self.user_part_strokes_pts[cross_idx][-1]
            other_pts = self.user_part_strokes_pts[other_idx]
            distance_list = [math.sqrt((pt[0] - cross_pt[0]) * (pt[0] - cross_pt[0]) + (pt[1] - cross_pt[1]) * ((pt[1] - cross_pt[1])))  for pt in other_pts]
            if cross_type == "tangency":
                compare = True if min(distance_list) < 15 else False
            elif cross_type == "disjoints":
                compare = True if min(distance_list) > 10 else False
        return compare

    def unknown(self, params, keyword):
        """
        空函数，尚未实现，后续根据类型扩展
        """
        return True
