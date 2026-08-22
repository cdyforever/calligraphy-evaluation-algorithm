""" 笔段匹配
    匹配user和std对应笔划的笔段，输出匹配段在user和std的起始段索引和匹配段的段数

    作者：陈禹
    创建日期： 06/21/2022
    修改日期： 06/23/2022，06/30/2022（笔段匹配）
"""

from calligraphy_evaluation.functions.algorithm.param import \
    SEG_MATCH_DOT_LEN, SEG_MATCH_MAJOR_LEN, SEG_MATCH_RADI, SEG_MATCH_DELTA_RATIO
from calligraphy_evaluation.functions.utils.geom_func import get_nondirect_delta_radian
from calligraphy_evaluation.functions.preprocess import StrokeFeature
from calligraphy_evaluation.functions.label import SEG_NUM_FOR_STROKE

import numpy as np


class StrokeSegmentMatcher(object):

    def __init__(self, dot_len_t=SEG_MATCH_DOT_LEN, major_len_t=SEG_MATCH_MAJOR_LEN,
                 radi_t=SEG_MATCH_RADI, delta_ratio_t=SEG_MATCH_DELTA_RATIO):
        self.dot_len_t = dot_len_t
        self.major_len_t = major_len_t
        self.radi_t = radi_t
        self.delta_ratio_t = delta_ratio_t

    def __call__(self, user_stro_feat: StrokeFeature, std_stro_feat: StrokeFeature, stroke_name):
        """ 笔段匹配
            输入：
                user_stro_feat: user笔划特征
                std_stro_feat: std笔划特征
            返回：
                user_idx: 匹配笔段的首段，在user笔划中的段索引
                std_idx: 匹配笔段的首段，在std笔划中的段索引
                n_segs: 匹配笔段的段数，为0时表示不匹配
                num_u: user段数
                num_s: std段数
        """
        # TODO: 先过滤std中的毛刺笔段，再做匹配？？？
        u_idx, s_idx, num_segs, num_u, num_s = self._match_segments(user_stro_feat, std_stro_feat)
        major_segs_idx = self._find_major_segs_for_std_stroke(std_stro_feat, stroke_name)
        uidx2sidx = self._map_uidx2sidx(u_idx, s_idx, num_segs, major_segs_idx)
        return u_idx, s_idx, num_segs, num_u, num_s, uidx2sidx

    # TODO: 引入真实笔段角度信息，解决小概率下可能发生的笔段错配问题，目前的标准字库里尚未测试出这种问题，下版本修正
    @staticmethod
    def _find_major_segs_for_std_stroke(s_stro_feat, stroke_name):
        """ 匹配标准字笔划的有效段 """
        valid_seg_num = SEG_NUM_FOR_STROKE[stroke_name]
        all_ratios = s_stro_feat.ratios
        s_stroke_seg_num = len(all_ratios)
        seg_dis = s_stroke_seg_num - valid_seg_num
        if seg_dis > 0:
            all_ratios_npy = np.array(all_ratios)
            seg_length_rank = np.argsort(-all_ratios_npy, kind='quicksort')
            valid_seg_index = seg_length_rank[:valid_seg_num]
            valid_seg_ids = np.sort(valid_seg_index).tolist()
        else:
            valid_seg_ids = [idx for idx in range(s_stroke_seg_num)]
        return valid_seg_ids

    @staticmethod
    def _map_uidx2sidx(u_idx, s_idx, num_segs, valid_seg_ids):
        """ 获取手写笔划笔段和真实笔段之间的映射 """
        user_match_ids = [idx for idx in range(u_idx, u_idx + num_segs)]
        std_match_ids = [idx for idx in range(s_idx, s_idx + num_segs)]
        user_comment_map = {}
        for user_idx, std_idx in zip(user_match_ids, std_match_ids):
            if std_idx not in valid_seg_ids:
                user_comment_map[user_idx] = -1
            else:
                user_comment_map[user_idx] = valid_seg_ids.index(std_idx)
        return user_comment_map

    # TODO: 目前仍然存在部分笔划(与笔划长度有关，短小的笔划出现的概率相对大一些)实际可以匹配而无法匹配的问题，下版本修正
    def _match_segments(self, u_stro_feat, s_stro_feat):
        """ 笔段匹配，有3项依据
            1. user和std的匹配笔段方向必需一致
            2. user和std的匹配笔段均为笔划主要部分
            3. user和std的匹配笔段在所有匹配结果中，各段长度比例最接近
        """
        user_segs = np.array([(ratio, radian)
                              for ratio, radian in zip(u_stro_feat.ratios, u_stro_feat.radians)])
        std_segs = np.array([(ratio, radian)
                             for ratio, radian in zip(s_stro_feat.ratios, s_stro_feat.radians)])
        num_u, num_s = len(user_segs), len(std_segs)
        assert num_u > 0 and num_s > 0
        records = []
        max_num_segs = min(num_u, num_s)
        for num_segs in range(max_num_segs, 0, -1):
            for u_idx in range(num_u - num_segs + 1):
                for s_idx in range(num_s - num_segs + 1):
                    u_ratios, u_radians = np.hsplit(user_segs[u_idx: u_idx + num_segs], 2)
                    s_ratios, s_radians = np.hsplit(std_segs[s_idx: s_idx + num_segs], 2)
                    if num_segs > 1:  # 匹配段数大于1时，计算相对于匹配段的长度比例方差
                        if ((self._is_major_part(u_ratios) and self._is_major_part(s_ratios)) or
                            (self._is_dot_stroke(u_stro_feat.length) and
                             self._is_dot_stroke(s_stro_feat.length))) and \
                                self._is_same_direction(u_radians, s_radians) and \
                                self._is_same_ratios_for_sub(u_ratios, s_ratios):
                            ratios_mse = self.get_ratio_mse_for_sub(u_ratios, s_ratios)
                            records.append((u_idx, s_idx, num_segs, ratios_mse))
                    else:  # 匹配段数为1时，计算相对笔划总长的长度比例方差
                        if ((self._is_major_part(u_ratios) and self._is_major_part(s_ratios)) or
                            (self._is_dot_stroke(u_stro_feat.length) and
                             self._is_dot_stroke(s_stro_feat.length))) and \
                                self._is_same_direction(u_radians, s_radians) and \
                                self._is_same_ratios(u_ratios, s_ratios):
                            ratios_mse = self.get_ratio_mse(u_ratios, s_ratios)
                            records.append((u_idx, s_idx, num_segs, ratios_mse))
            if len(records):
                u_idx, s_idx, num_segs, _ = sorted(records, key=lambda x: x[3])[0]
                return u_idx, s_idx, num_segs, num_u, num_s
            else:
                records = []
        return 0, 0, 0, num_u, num_s

    def _is_major_part(self, ratios):
        return np.sum(ratios) > self.major_len_t

    def _is_dot_stroke(self, stroke_len):
        return stroke_len < self.dot_len_t

    def _is_same_direction(self, user_radians, std_radians):
        assert len(user_radians) == len(std_radians)
        for uradi, sradi in zip(user_radians, std_radians):
            if abs(get_nondirect_delta_radian(uradi, sradi)) > self.radi_t:
                return False
        return True

    def _is_same_ratios_for_sub(self, user_ratios, std_ratios):
        user_ratios = np.array(user_ratios) / sum(user_ratios)
        std_ratios = np.array(std_ratios) / sum(std_ratios)
        return self._is_same_ratios(user_ratios, std_ratios)

    def _is_same_ratios(self, user_ratios, std_ratios):
        assert len(user_ratios) == len(std_ratios)
        user_ratios = np.array(user_ratios) / sum(user_ratios)
        std_ratios = np.array(std_ratios) / sum(std_ratios)
        for urati, srati in zip(user_ratios, std_ratios):
            if abs(urati - srati) > self.delta_ratio_t:
                return False
        return True

    @staticmethod
    def get_ratio_mse_for_sub(user_ratios, std_ratios):
        user_ratios = np.array(user_ratios) / sum(user_ratios)
        std_ratios = np.array(std_ratios) / sum(std_ratios)
        return StrokeSegmentMatcher.get_ratio_mse(user_ratios, std_ratios)

    @staticmethod
    def get_ratio_mse(user_ratios, std_ratios):
        assert len(user_ratios) == len(std_ratios)
        diff_ratios = user_ratios - std_ratios
        return np.nanmin(diff_ratios * diff_ratios)
