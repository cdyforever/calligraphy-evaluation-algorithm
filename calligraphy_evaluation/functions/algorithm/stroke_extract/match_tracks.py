import math
import numpy as np
import cv2
from munkres import Munkres
from calligraphy_evaluation.config import MODEL_DIR
from calligraphy_evaluation.functions.preprocess import StrokeWritingData
from calligraphy_evaluation.functions.algorithm.match_strokes.stroke_match_model import StrokeMatchModel
from calligraphy_evaluation.functions.algorithm.geom_feat.get_stroke_feat import CornerDetector
from calligraphy_evaluation.functions.algorithm.geom_feat.get_stroke_feat import GetStrokeFeature

from .utils import get_stroke
from .param import HEAD_TAIL_LENGTH, MIN_DIS_RATIO, JOIN_MIN_STROKE_LENGTH, JOIN_MASK_IOU_VALUE, \
    HARD_STROKE_MAX_DIS, HARD_STROKE_JOIN_MIN_SIMI, MAX_CON_DIS

H1H2 = 0
H1T2 = 1
T1H2 = 2
T1T2 = 3

class MatchTracks(object):

    def __init__(self, user_wd, std_wd):
        """
        笔划匹配初始化
        """
        self.match_model = StrokeMatchModel(model_dir=MODEL_DIR)
        self.corner_detect = CornerDetector()
        self.stroke_feat = GetStrokeFeature()
        self.munkres = Munkres()
        self.std_corner_list = []
        self.std_corner_num_list = []
        self.user_corner_list = []
        self.user_corner_num_list = []
        self.std_label_list = []
        self._get_corner_list(user_wd=user_wd, std_wd=std_wd)
        
    def _get_valid_std_num(self, std_label, std_corner):
        if len(std_label) < len(std_corner):
            std_num = len(std_label)
        else:
            std_num = len(std_corner)
        return std_num
    
    def _get_valid_user_num(self, user_corner):
        user_num = 0
        start = user_corner[0]
        for i in range(1, len(user_corner)):
            src_len = user_corner[i] - start
            if src_len > 3:
                user_num += 1
                start = user_corner[i]        
        return user_num
        
    def _get_corner_list(self, user_wd, std_wd):
        std_num = len(std_wd.stacked_mat)
        user_num = len(user_wd.stacked_mat)
        std_labels = std_wd.strokes_name
        for idx in range(std_num):
            std_label = std_labels[idx]
            std_corner = std_wd.feature.strokes_feat[idx].corners
            std_num = self._get_valid_std_num(std_label=std_label, std_corner=std_corner)
            self.std_label_list.append(std_label)
            self.std_corner_list.append(std_corner)
            self.std_corner_num_list.append(std_num)
        for idx in range(user_num):
            user_corner = self.corner_detect.get_corners(user_wd.strokes[idx])[0]
            self.user_corner_list.append(user_corner)
            user_num = self._get_valid_user_num(user_corner)
            self.user_corner_num_list.append(user_num)
        return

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

    def _trace_distance(self, std_sample, user_sample):
        """
        返回两个轨迹之间的距离
        """
        user_sample_opp = user_sample[::-1]
        dis_sample = std_sample - user_sample
        dis_sample_opp = std_sample - user_sample_opp
        dis = np.sum(np.power(dis_sample, 2),  axis=-1)
        dis_opp = np.sum(np.power(dis_sample_opp, 2),  axis=-1)
        distance = min(np.sum(dis), np.sum(dis_opp)) / 1e5
        return distance
    
    def _trace_min_distance(self, track1, track2):
        """
        返回两个轨迹最短的距离
        """
        dis1 = self.distance(track1[0], track2[-1])
        dis2 = self.distance(track1[0], track2[0])
        dis3 = self.distance(track1[-1], track2[-1])
        dis4 = self.distance(track1[-1], track2[0])
        dis = min(dis1, dis2, dis3, dis4)
        return dis
    
    def _get_trace_sample(self, wd, center, length):
        """
        轨迹采样
        """
        trace_samples = []
        for i in range(length):
            trace = wd.strokes[i].track
            pts_num = trace.shape[0]
            index = [0, pts_num // 2, pts_num - 1]
            sample = trace[index] - center
            trace_samples.append(sample)
        return trace_samples
    
    def _split_sample_stroke(self, user_wd, idx, center):
        """
        轨迹切分
        """
        current_track = user_wd.strokes[idx].track
        pts_num = current_track.shape[0]
        # index_first_short = pts_num // 5
        # index_first_same = pts_num // 2
        # index_first_long = pts_num * 4 // 5
        # split_types = [index_first_short, index_first_same, index_first_long]
        split_results = []
        if len(self.user_corner_list[idx]) == 2:
            index_first = [0, pts_num // 4, pts_num // 2]
            index_second = [pts_num // 2, pts_num * 3 // 4, pts_num - 1]
            sample_first = current_track[index_first] - center
            sample_second = current_track[index_second] - center
            split_results.append((sample_first, sample_second))
        else:
            for i in range(1, len(self.user_corner_list[idx]) - 1):
                split_idx = self.user_corner_list[idx][i]
                index_first = [0, split_idx // 2, split_idx]
                index_second = [split_idx, (pts_num + split_idx) // 2, pts_num - 1]
                sample_first = current_track[index_first] - center
                sample_second = current_track[index_second] - center
                split_results.append((sample_first, sample_second))
        return split_results
    
    def _get_match_cost(self, distance_matrix, match_result):
        """
        获取匹配损失
        """
        match_cost = 0
        for std_idx, user_idx in match_result:
            match_cost += distance_matrix[std_idx, user_idx]
        return match_cost
    
    def _dilate_iou(self, std_wd, std_idx_1, std_idx_2):
        std_mat_1 = std_wd.stacked_mat[std_idx_1]
        std_mat_2 = std_wd.stacked_mat[std_idx_2]
        std_dilate_1 = cv2.dilate(std_mat_1, np.ones((3, 3)))
        std_dilate_2 = cv2.dilate(std_mat_2, np.ones((3, 3)))
        iou_value = self.mask_iou(std_dilate_1, std_dilate_2)
        return iou_value

    def judge_split(self, user_wd, std_wd, user_idx, match_result, std_samples):
        """
        判断是否能够切分
        """
        std_num = len(std_wd.strokes)
        match_dict = {v: k for k, v in match_result}
        src_corner = self.user_corner_list[user_idx]
        src_num = self.user_corner_num_list[user_idx]
        std_idx_1 = match_dict[user_idx]
        std_idx_2 = match_dict[std_num - 1]
        std_stroke_1 = std_samples[std_idx_1]
        std_stroke_2 = std_samples[std_idx_2]
        std_corner_1 = self.std_corner_num_list[std_idx_1]
        std_corner_2 = self.std_corner_num_list[std_idx_2]
        dis = self._trace_min_distance(std_stroke_1, std_stroke_2)
        std_mat_1 = std_wd.stacked_mat[std_idx_1]
        std_mat_2 = std_wd.stacked_mat[std_idx_2]
        join_mat = cv2.bitwise_or(std_mat_1, std_mat_2)
        std_fea1 = self.match_model.infer([std_mat_1])[0]
        std_fea2 = self.match_model.infer([std_mat_2])[0]
        join_fea = self.match_model.infer([join_mat])[0]
        user_fea = self.match_model.infer([user_wd.stacked_mat[user_idx]])[0]
        sim_1 = np.dot(std_fea1, user_fea)
        sim_2 = np.dot(std_fea2, user_fea)
        sim_j = np.dot(join_fea, user_fea)
        # mat_iou = self._dilate_iou(std_wd, std_idx_1, std_idx_2)
        # print(mat_iou)
        # src_valid_sections = 0
        # for i in range(len(src_corner) - 1):
        #     if src_corner[i + 1] - src_corner[i] >= 6:
        #         valid_sections += 1
        # cv2.imshow("t", user_wd.stacked_mat[user_idx])
        # cv2.waitKey(0)
        # cv2.imshow("t", std_mat_1)
        # cv2.waitKey(0)
        # cv2.imshow("t", std_mat_2)
        # cv2.waitKey(0)
        # print(dis)
        # print(sim_1, sim_2, sim_j)
        # print(src_corner, src_num, std_corner_1, std_corner_2)
        # 常见 —— 3 2 2 类型
        if src_num == 2 and std_corner_1 == 1 and std_corner_2 == 1:
            return True
        if src_num == std_corner_1 + std_corner_2 and dis < 0.1:
            return True
        # 距离排除 大于0.1
        if dis > 0.1:
            return False
        if sim_j < max(sim_1, sim_2) - 0.05 or sim_j < min(sim_1, sim_2):
            return False
        if sim_j < 0.1:
            return False
        if src_num < std_corner_1 or src_num < std_corner_2:
            return False
        if src_num > std_corner_1 + std_corner_2:
            return False
        return True

    def lack_process(self, user_wd, std_wd, user_strokes, match_result):
        """
        缺失情况下的处理方案
        """
        std_num = len(std_wd.strokes)
        user_num = len(user_wd.strokes)
        std_center = self._get_center(std_wd)
        user_center = self._get_center(user_wd)
        std_samples = self._get_trace_sample(std_wd, std_center, std_num)
        user_samples = self._get_trace_sample(user_wd, user_center, user_num)
        # k 为选择的切分的 user stroke
        match_cost_list = []
        match_result_list = []
        for k in range(user_num):
            match_k_cost_list = []
            match_k_result_list = []
            split_results = self._split_sample_stroke(user_wd, k, user_center)
            for sample_first, sample_second in split_results:
                distance_matrix = np.zeros((std_num, std_num), np.float32)
                for i in range(std_num):
                    std_sample = std_samples[i]
                    for j in range(user_num):
                        if j != k:
                            user_sample = user_samples[j]
                            trace_dis = self._trace_distance(std_sample, user_sample)
                            distance_matrix[i, j] = trace_dis
                        else:
                            trace_dis_first = self._trace_distance(std_sample, sample_first)
                            distance_matrix[i, j] = trace_dis_first
                            trace_dis_second = self._trace_distance(std_sample, sample_second)
                            distance_matrix[i, -1] = trace_dis_second
                match_result = self.munkres.compute(distance_matrix.copy())
                match_cost = self._get_match_cost(distance_matrix, match_result)
                match_k_cost_list.append(match_cost)
                match_k_result_list.append(match_result)
            best_type = np.argmin(np.array(match_k_cost_list))
            best_match_result = match_k_result_list[best_type]
            best_cost = match_k_cost_list[best_type]
            match_cost_list.append([best_cost, best_type])
            match_result_list.append(best_match_result)
        best_user_ids = np.argsort(np.array(match_cost_list)[:, 0])
        trytime = min(2, len(best_user_ids))
        for i in range(trytime):
            best_user_idx = best_user_ids[i]
            chose_match_result = match_result_list[best_user_idx]
            split_bool = self.judge_split(user_wd, std_wd, best_user_idx, chose_match_result, std_samples)
            best_split_type = match_cost_list[best_user_idx][1]
            if split_bool:
                break
        final_user_strokes = []
        for idx in range(len(user_strokes)):
            if idx != best_user_idx:
                final_user_strokes.append(user_strokes[idx])
            elif split_bool:
                pts_sum = len(user_strokes[best_user_idx])
                if len(self.user_corner_list[best_user_idx]) == 2:
                    split_idx = pts_sum // 2
                    final_user_strokes.append(user_strokes[best_user_idx][: split_idx])
                    final_user_strokes.append(user_strokes[best_user_idx][split_idx: ])
                else:
                    split_idx = self.user_corner_list[best_user_idx][best_split_type + 1]
                    
                    final_user_strokes.append(user_strokes[best_user_idx][: split_idx])
                    final_user_strokes.append(user_strokes[best_user_idx][split_idx: ])
            else:
                final_user_strokes.append(user_strokes[idx])
        return final_user_strokes
    
    def if_valid(self, stroke):
        """
        无效笔划移除
        """
        stroke_length = stroke.dm[0][-1]
        if stroke_length > 0.03:
            return True
        return False

    def more_process(self, user_wd, std_wd, user_strokes, user_masks, match_result, strict=True):
        """
        出现多笔划情况下的处理
        """
        std_num = len(std_wd.strokes)
        user_num = len(user_wd.strokes)
        # match_result, distance_matrix = self._get_distance_matrix(std_wd, user_wd)
        match_dict = {v: k for k, v in match_result}
        matched_ids = [v for k, v in match_result if k < std_num]
        user_head_tails = self.get_stroke_head_tail(user_strokes)
        for std_idx, user_idx in match_result:
            if std_idx >= std_num:
                user_stroke = user_strokes[user_idx]
                if len(user_stroke) < JOIN_MIN_STROKE_LENGTH:
                    user_strokes[user_idx] = None
                    continue
                # select idx
                select_idx = None
                select_op = None
                match_iou_dict = self.stroke_mat_iou_match(user_idx, user_masks)
                for match_idx, match_iou in match_iou_dict.items():
                    if match_idx not in matched_ids:
                        continue
                    if match_iou > JOIN_MASK_IOU_VALUE:
                        select_idx = match_idx
                        break
                # if iou is None
                if select_idx is None:
                    select_idx = self._join_hard_stroke(user_idx, user_wd, std_wd, match_result, user_head_tails)
                # if iou is None
                if select_idx is None:
                    match_ids, diss, opss = self.stroke_head_tail_match(user_idx, user_head_tails)
                    # print(match_ids, diss)
                    for match_idx, dis, op in zip(match_ids, diss, opss):
                        if match_idx not in matched_ids:
                            continue
                        elif dis > MAX_CON_DIS and strict:
                            continue
                        else:
                            select_idx = match_idx
                            select_op = op
                            break
                # if select is None
                if select_idx is None:
                    if not self.if_valid(user_wd.strokes[user_idx]):
                        user_strokes[user_idx] = None
                    continue
                std_select_idx = match_dict[select_idx]
                std_corner_num = self.std_corner_num_list[std_select_idx]
                new_mask, new_stroke, join_success = self.stroke_join(user_idx, select_idx, user_masks, user_strokes, select_op, std_corner_num)
                if join_success:
                    user_strokes[select_idx] = new_stroke
                    user_masks[select_idx] = new_mask
                    user_strokes[user_idx] = None
                else:
                    continue
        final_user_strokes = [stroke for stroke in user_strokes if stroke is not None]
        return final_user_strokes
    
    def _join_hard_stroke(self, user_idx, user_wd, std_wd, match_result, user_head_tails):
        select_idx = None
        std_corner_num_npy = np.array(self.std_corner_num_list)
        std_idx = np.argmax(std_corner_num_npy)
        # print("std_corner_num_npy ", std_corner_num_npy)
        if self.std_corner_num_list[std_idx] >= 3:
            src_match_user_idx = match_result[std_idx][1]
            user_mat = user_wd.stacked_mat[user_idx]
            src_mat = user_wd.stacked_mat[src_match_user_idx]
            src_corner_num = self.user_corner_num_list[src_match_user_idx]
            # print(src_corner_num)
            if src_corner_num >= self.std_corner_num_list[std_idx]:
                return select_idx
            join_mat = cv2.bitwise_or(user_mat, src_mat)
            usr_h, usr_t = user_head_tails[user_idx]
            src_h, src_t = user_head_tails[src_match_user_idx]
            mindis = self.head_tail_min_dis(usr_h, src_h, usr_t, src_t)
            # print(mindis)
            if mindis[0] > HARD_STROKE_MAX_DIS:
                return select_idx
            std_mat = std_wd.stacked_mat[std_idx]
            join_before = self.match_model.infer([src_mat])[0]
            join_after = self.match_model.infer([join_mat])[0]
            std_feature = self.match_model.infer([std_mat])[0]
            sim_before = np.dot(join_before, std_feature)
            sim_after = np.dot(join_after, std_feature)
            # print(sim_after, sim_before)
            if sim_after > sim_before and sim_after > HARD_STROKE_JOIN_MIN_SIMI:
                select_idx = src_match_user_idx
        return select_idx

    def _get_distance_matrix(self, std_wd, user_wd):
        """
        获取笔划特征向量余弦矩阵
        """
        std_num = len(std_wd.strokes)
        user_num = len(user_wd.strokes)
        distance_matrix = np.zeros((std_num, user_num), np.float32)
        std_center = self._get_center(std_wd)
        user_center = self._get_center(user_wd)
        std_samples = self._get_trace_sample(std_wd, std_center, std_num)
        user_samples = self._get_trace_sample(user_wd, user_center, user_num)
        for i in range(std_num):
            for j in range(user_num):
                std_sample = std_samples[i]
                user_sample = user_samples[j]
                trace_dis = self._trace_distance(std_sample, user_sample)
                distance_matrix[i, j] = trace_dis
        distance_matrix = self._matrix_fill(distance_matrix)
        match_result = self.munkres.compute(distance_matrix.copy())
        return match_result, distance_matrix
    
    @staticmethod
    def _get_center(wd):
        """
        获取图像的中心点和面积
        """
        cv_mat = wd.mat
        yr, xr = np.where(cv_mat > 0)
        x_mean = np.mean(xr) / 128
        y_mean = np.mean(yr) / 128
        return np.array(y_mean, x_mean)
    
    def distance(self, pt1, pt2):
        """
        两点之间的距离
        """
        y1, x1 = pt1
        y2, x2 = pt2
        return math.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))
    
    def mask_add(self, mask_a, mask_b):
        """
        mask 合并
        """
        final_mask = cv2.bitwise_or(mask_a, mask_b)
        return final_mask
        
    def stroke_join(self, user_idx, fore_user_idx, user_masks, user_strokes, select_op, std_corner_num):
        """
        笔划连接
        """
        join_success = True
        mask_a = user_masks[user_idx]
        mask_b = user_masks[fore_user_idx]
        new_mask = self.mask_add(mask_a=mask_a, mask_b=mask_b)
        if select_op is not None:
            stroke_a = user_strokes[user_idx]
            stroke_b = user_strokes[fore_user_idx]
            if select_op == 0:
                new_stroke = np.concatenate((stroke_a[::-1], stroke_b), axis=0)
            elif select_op == 1:
                new_stroke = np.concatenate((stroke_b, stroke_a), axis=0)
            elif select_op == 2:
                new_stroke = np.concatenate((stroke_a, stroke_b), axis=0)
            elif select_op == 3:
                new_stroke = np.concatenate((stroke_a, stroke_b[::-1]), axis=0)
        else:
            new_stroke = get_stroke(new_mask)
        dst_stroke_obj = StrokeWritingData(new_stroke)
        dst_corners = self.corner_detect.get_corners(dst_stroke_obj)[0]
        user_corner_1 = self.user_corner_num_list[user_idx]
        user_corner_2 = self.user_corner_num_list[fore_user_idx]
        print(dst_corners, user_corner_1, user_corner_2, std_corner_num)
        if select_op is not None:
            if len(dst_corners) - 1 == std_corner_num:
                join_success = True
            elif user_corner_1 + user_corner_2 == std_corner_num:
                join_success = True
            else:
                join_success = False
        return new_mask, new_stroke, join_success

    def get_stroke_head_tail(self, user_strokes):
        """
        获取笔划的头部尾部
        """
        user_head_tails = []
        for stroke in user_strokes:
            track = stroke[:, :2]
            assert len(track) >= 1, "笔划长度至少大于1"
            head_pts = []
            tail_pts = []
            for i in range(len(track)):
                current_pt = track[i]
                if np.max(np.abs(track[0] - current_pt)) > HEAD_TAIL_LENGTH:
                    break
                head_pts.append(current_pt)
            for i in range(len(track)):
                current_pt = track[-1 - i]
                if np.max(np.abs(track[-1] - current_pt)) > HEAD_TAIL_LENGTH:
                    break
                tail_pts.append(current_pt)
            user_head_tails.append([head_pts, tail_pts])
        return user_head_tails

    def head_tail_distance(self, head1, head2, tail1, tail2):
        hc1 = np.mean(np.array(head1), axis=0)
        hc2 = np.mean(np.array(head2), axis=0)
        tc1 = np.mean(np.array(tail1), axis=0)
        tc2 = np.mean(np.array(tail2), axis=0)
        dis1 = self.distance(hc1, hc2)
        dis2 = self.distance(hc1, tc2)
        dis3 = self.distance(tc1, tc2)
        dis4 = self.distance(tc1, hc2)
        dis = min(dis1, dis2, dis3, dis4)
        return dis

    def head_tail_min_dis(self, head1, head2, tail1, tail2):
        hy1, hx1 = np.array(head1)[0]
        hy2, hx2 = np.array(head2)[0]
        ty1, tx1 = np.array(tail1)[0]
        ty2, tx2 = np.array(tail2)[0]
        h1h2dis = math.sqrt((hy1 - hy2) * (hy1 - hy2) + (hx1 - hx2) * (hx1 - hx2))
        h1t2dis = math.sqrt((hy1 - ty2) * (hy1 - ty2) + (hx1 - tx2) * (hx1 - tx2))
        t1h2dis = math.sqrt((ty1 - hy2) * (ty1 - hy2) + (tx1 - hx2) * (tx1 - hx2))
        t1t2dis = math.sqrt((ty1 - ty2) * (ty1 - ty2) + (tx1 - tx2) * (tx1 - tx2))
        dislist = [h1h2dis, h1t2dis, t1h2dis, t1t2dis]
        idx = np.argmin(dislist)
        dis = dislist[idx]
        return dis, idx

    def stroke_head_tail_match(self, user_idx, user_head_tails):
        """
        根据笔划头部尾部笔段进行匹配
        """
        current_head, current_tail = user_head_tails[user_idx]
        dislist = []
        oplist = []
        for head, tail in user_head_tails:
            # 平均距离
            dis1 = self.head_tail_distance(current_head, head, current_tail, tail)
            # 最短距离
            dis2, op2 = self.head_tail_min_dis(current_head, head, current_tail, tail)
            dis = dis1 * 0.5 + dis2 * 0.5
            dislist.append(dis2)
            oplist.append(op2)
        ids = np.argsort(np.array(dislist))
        diss = [dislist[idx] for idx in ids]
        opss = [oplist[idx] for idx in ids]
        return ids, diss, opss

    def mask_iou(self, mask1, mask2):
        mask1 = mask1 // 255
        mask2 = mask2 // 255
        mask_inter = np.logical_and(mask1, mask2)
        sum1, sum2, sum_inter = map(np.sum, [mask1, mask2, mask_inter])
        iou = 1.0 * sum_inter / min(sum1, sum2)
        return iou

    def stroke_mat_iou_match(self, user_idx, user_masks):
        """
        根据笔划之间的IOU进行匹配，但是考虑到相交之类的情形，对IOU的下限有要求，目前是0.3
        """
        current_mat = user_masks[user_idx]
        ioulist = []
        for mask in user_masks:
            iou = self.mask_iou(current_mat, mask)
            ioulist.append(iou)
        match_ids = np.argsort(-np.array(ioulist))
        match_ious = [ioulist[idx] for idx in match_ids]
        match_dict = {key: value for key, value in zip(match_ids, match_ious)}
        return match_dict
