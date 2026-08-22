""" "偏旁部首描述判断"，输入标准字和手写字的特征，输出手写字偏旁部首描述的结果

    接口类型 GetRadicalFeature
    作者 陈国栋
    创建日期 09/09/2022
    修改日期

"""

import numpy as np
from calligraphy_evaluation.functions.algorithm.radical_feature.radical_feature import RadicalFeatureCompute


class GetRadicalFeature:

    def __init__(self):
        self.radical_feature_compute = RadicalFeatureCompute()
        self.h, self.w = 256, 256

    def _get_stroke_pts_and_press(self, stroke_arrays):
        """
        获取全部笔划的矩阵，矩阵只包含 x 和 y 的相对坐标
        """
        stroke_arrays_pts = []
        stroke_arrays_press = []
        for stroke_array in stroke_arrays:
            stroke_pts = []
            stroke_press = []
            for pt in stroke_array:
                y, x, press = pt[0], pt[1], pt[2]
                y = int(y * self.h)
                x = int(x * self.w)
                stroke_pts.append((x, y))
                stroke_press.append(press)
            stroke_arrays_pts.append(stroke_pts)
            stroke_arrays_press.append(stroke_press)
        stroke_arrays_pts = np.array(stroke_arrays_pts)
        return stroke_arrays_pts, stroke_arrays_press

    def _get_chose_part_message(self, part_origin_message, stroke_arrays_pts, stroke_arrays_press, part_message, strokes_message):
        """
        获取部件的原始特征，这里主要有两部分，第一部分是原始的部件的特征信息，第二部分是部件的点集和图像
        """
        strokes_message_arrange = sorted(strokes_message, key = lambda x: x.idx)
        part_strokes_idx = part_message.strokes_idx
        part_rect = part_message.rect
        part_stroke_press = []
        part_strokes_pts = []
        part_strokes_corner = []
        part_strokes_message = []
        for stroke_idx in part_strokes_idx:
            stroke_pts = stroke_arrays_pts[stroke_idx]
            stroke_press = stroke_arrays_press[stroke_idx]
            current_stroke_message = strokes_message_arrange[stroke_idx]
            current_stroke_corner = current_stroke_message.corners
            part_strokes_message.append(current_stroke_message)
            part_strokes_corner.append(current_stroke_corner)
            part_strokes_pts.append(stroke_pts)
            part_stroke_press.append(stroke_press)
        part_origin_message["part_strokes_pts"] = part_strokes_pts
        part_origin_message["part_strokes_press"] = part_stroke_press
        part_origin_message["part_strokes_corner"] = part_strokes_corner
        part_origin_message["part_rect"] = part_rect
        part_origin_message["part_strokes_message"] = part_strokes_message
        return

    def __call__(self, user_wd, std_wd, user_feat, std_feat):
        user_stroke_arrays = user_wd.stroke_arrays
        std_stroke_arrays = std_wd.stroke_arrays
        user_stroke_arrays_pts, user_stroke_arrays_press = self._get_stroke_pts_and_press(user_stroke_arrays)
        std_stroke_arrays_pts, std_stroke_arrays_press = self._get_stroke_pts_and_press(std_stroke_arrays)
        user_parts = user_feat.components_feat
        user_strokes = user_feat.strokes_feat
        std_parts = std_feat.components_feat
        std_strokes = std_feat.strokes_feat
        user_part_msg = {"parts": user_parts}
        std_part_msg = {"parts": std_parts}
        radical_data = std_wd.radical_info
        radical_result = {}
        if len(radical_data) != 0:
            radical_idx = radical_data[0][0]
            self._get_chose_part_message(user_part_msg, user_stroke_arrays_pts, user_stroke_arrays_press, user_parts[radical_idx], user_strokes)
            self._get_chose_part_message(std_part_msg, std_stroke_arrays_pts, std_stroke_arrays_press, std_parts[radical_idx], std_strokes)
            self.radical_feature_compute.get_common_msg(user_part_msg, std_part_msg)
            for _, function_type, radical_params, radical_flag, radical_string in radical_data:
                function = getattr(self.radical_feature_compute, function_type)  # 计算词条结果并返回，返回值 True False
                result = function(radical_params, radical_flag)
                radical_result[radical_string] = result
        return radical_result
