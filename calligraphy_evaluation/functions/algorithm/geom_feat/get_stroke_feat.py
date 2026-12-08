from collections import OrderedDict
from functools import reduce

import cv2
import numpy as np
import math
from scipy import interpolate
from skimage import morphology
from shapely.geometry import LineString, Point

from calligraphy_evaluation.functions.algorithm.param import GEOM_PIX_T, CORNER_B_SPLINE_K, CORNER_GAPS_RAD_T, \
    CORNER_GAP_WAVE, CORNER_EPS, CORNER_R_CANDI, CORNER_R_FUSE, CORNER_R_GAP2EPS, CORNER_NPU
from calligraphy_evaluation.functions.label import STROKE_RElAT_T, STROKE_BIRElAT_T
from calligraphy_evaluation.functions.preprocess import WritingData, StrokeWritingData
from calligraphy_evaluation.functions.utils.cut_line import cut_by_point
from calligraphy_evaluation.functions.utils.geom_func import get_vector_radian, detach_pix_from_mat, get_focus, \
    get_euclidean_distance_matrix, get_included_radians_in_curve, get_segs_len_list, get_middle_in_curve_seg, \
    find_point_by_distance, euclidean_distance, get_project_length, get_dot2line_dist, rotate_array, \
    track_sample_hist


class GetStrokeFeature(object):

    def __init__(self, pix_thresh=GEOM_PIX_T):
        self.pix_thresh = pix_thresh
        self.corner_detect = CornerDetector()
        self.get_stroke_curvature = GetStrokeCurvature()

    def __call__(self, cchar_wd, stro_seq, stro_corner=None):
        """ 获取笔划特征，其中用拐点将笔划划分为多个笔段
            输入：
                cchar_wd: 手写汉字writing_data
                stro_seq: 对于cchar_wd，笔划索引按正确笔序排序后的列表
                strokes_corner: 对于cchar_wd，每个笔划的拐点在该笔划轨迹点序列中的索引
            返回:
                results: 笔划特征列表，按正确笔序，每一项为字典，其中
                    stroke_idx: 笔划书写时的顺序
                    radian: 每个笔段的弧度
                    len_ratio: 笔段间的长度比例
                    length: 笔划总长
                    focus: 笔划重心
        """
        assert len(stro_seq) == len(cchar_wd.strokes)
        stroke_wds = cchar_wd.strokes
        # 初始化弧度，笔划线段比例，笔划长度四个dict，以 key-value 形式存储结果，key 为手写笔划的顺序
        results = []
        for stro_idx in stro_seq:
            stroke_wd = stroke_wds[stro_idx]
            track = stroke_wd.array[:, :2]
            corners = self.corner_detect.get_corners(stroke_wd)[0] if stro_corner is None else stro_corner[stro_idx]
            points_y, points_x = detach_pix_from_mat(stroke_wd.mat, self.pix_thresh)
            length, seg_len_ratios = self._get_lengths(stroke_wd.dm, corners)
            curvature = self.get_stroke_curvature(stroke_wd, corners)
            result = {
                'stroke_idx': stro_idx,
                'radians': self._get_radians(track, corners),
                'len_ratio': seg_len_ratios,
                'length': length,
                'focus': get_focus(points_y, points_x),
                'corners': corners,
                'vertices': self._get_vertices(track, corners),
                'curvature': curvature,
            }
            results.append(result)
        return results

    @staticmethod
    def _get_lengths(dm, corners):
        seg_lens = []
        if len(corners) <= 1:
            return 0, []
        else:
            for i in range(len(corners) - 1):
                seg_lens.append(dm[corners[i]][corners[i + 1]])
            length = sum(seg_lens)
            length = length if length > 0 else 1e-7
            seg_len_ratios = [seg_len / length for seg_len in seg_lens]
            return length, seg_len_ratios

    @staticmethod
    def _get_radians(track, corners):
        """ 计算笔段的弧度 """
        radians = []
        for i in range(len(corners) - 1):
            pt1 = track[corners[i]]
            pt2 = track[corners[i + 1]]
            y, x = pt2[0] - pt1[0], pt2[1] - pt1[1]
            radian = get_vector_radian(y, x)
            radians.append(radian)
        return radians

    @staticmethod
    def _get_vertices(track, corners):
        return [track[pt_idx].tolist() for pt_idx in corners]


class CornerDetector(object):

    def __init__(self, k=CORNER_B_SPLINE_K, gap_rad_t=CORNER_GAPS_RAD_T, gap_wave=CORNER_GAP_WAVE, eps=CORNER_EPS,
                 r_candi=CORNER_R_CANDI, r_fuse=CORNER_R_FUSE, r_gap2eps=CORNER_R_GAP2EPS, npu=CORNER_NPU):
        self.k = k
        # 拐点条件列表，拐点条件包括：1.测量夹角的线段采样长度 2.拐点夹角阈值
        self.gap_rad_t = gap_rad_t
        self.gap_wave = gap_wave

        self.base_eps = eps
        self.r_gap2eps = r_gap2eps
        self.r_candi = r_candi
        self.r_fuse = r_fuse

        self.fuse_range = self.base_eps * self.r_fuse
        self.npu = npu

    def __call__(self, wd: WritingData, seq: list = None):
        """ 探测每个笔划的拐点，以轨迹点索引的形式返回
            输入：
                wd: 书写数据WritingData
                seq: 笔划书写索引，按标准笔序排序后的列表
            返回：
                corner_points_ids: 有序字典，key为书写笔划索引，value拐点索引。按标准笔序排序
        """
        corners_in_strokes = OrderedDict()
        stroke_wds = wd.strokes
        seq = list(range(len(wd.strokes))) if seq is None else seq
        for idx in seq:
            track_corner_idxes, _ = self.get_corners(stroke_wds[idx])
            corners_in_strokes[idx] = track_corner_idxes
        return corners_in_strokes

    def get_corners(self, stroke_wd):
        # TODO: 对track等距采样
        track, dm_t = stroke_wd.track, stroke_wd.dm
        curve = self._approximate_b_spline_curve(track, dm_t=dm_t) if len(track) > self.k else track
        dm_c = get_euclidean_distance_matrix(curve)
        corners_c = self._get_candidate_corners(curve, dm_c)
        corners_t = self._map_pt_to_track(corners_c, dm_c, track, dm_t)
        return corners_t, curve

    def _approximate_b_spline_curve(self, track, dm_t):
        """ b样条曲线拟合，平滑轨迹点
            输入：
                track: 轨迹点集
                dm_t: 轨迹track的距离矩阵
            返回：
                curve: 拟合后的轨迹点集
        """
        t = range(len(track))
        y, x = zip(*track)
        y_tup = interpolate.splrep(t, y, k=self.k)
        x_tup = interpolate.splrep(t, x, k=self.k)
        # 按距离均匀采样
        ipl_t = []
        for i in range(1, len(track)):
            n_points = max(int(dm_t[i - 1][i] // (i / self.npu)), 1)
            if i == (len(track) - 1):
                n_points += 1
                ipl_t.append(np.linspace(i - 1, i, n_points, endpoint=True))
            else:
                ipl_t.append(np.linspace(i - 1, i, n_points, endpoint=False))
        ipl_t = np.concatenate(ipl_t)
        ry = interpolate.splev(ipl_t, y_tup)
        rx = interpolate.splev(ipl_t, x_tup)
        curve = np.concatenate([ry[:, np.newaxis], rx[:, np.newaxis]], axis=1)
        return curve

    def _cluster_candidate_corners(self, dists, gap=None):
        corner_clusters = []
        cluster = 0
        cur_len = 0
        eps = self.base_eps if gap is None else gap * self.r_gap2eps
        candi_range = eps * self.r_candi
        for i, dist in enumerate(dists):
            cur_len += dist
            if dist > eps or cur_len > candi_range:
                cluster += 1
                cur_len = 0
            corner_clusters.append(cluster)
        n_corner = len(set(list(corner_clusters)))
        corner_clusters = np.array(corner_clusters)
        return corner_clusters, n_corner

    def _get_candidate_corners(self, curve, dm_c):
        """ 获取候选拐点，多拐点条件筛选
            采样线段距离决定拐点平滑程度，距离越短，拐点越尖锐，反之平滑
            输入：
                curve: 曲线轨迹点集合
                dm_c: 曲线轨迹curve线段距离矩阵
            返回：
                finial_candidates: 所有候选拐点
        """
        finial_candidates = []
        for gap, rad_t in self.gap_rad_t:
            # 对于每一种拐点条件，计算3种采样的结果，取并集
            sub_gaps = (gap * (1 + self.gap_wave), gap, gap * (1 - self.gap_wave))
            inter_candi = []
            for sub_gap in sub_gaps:
                irads = get_included_radians_in_curve(curve, dm_c, sub_gap)
                inter_candi.append([i for i in range(len(irads)) if irads[i] < rad_t])
            inter_candi = reduce(np.intersect1d, inter_candi)
            # 对当前拐点条件的候选拐点聚类，相近拐点合并成一个
            clust_candi = []
            dists = get_segs_len_list(inter_candi, dm_c)
            corner_clusters, n_corner = self._cluster_candidate_corners(dists, gap)
            for idx in range(n_corner):
                candi = np.where(corner_clusters == idx)[0]
                l_idx = inter_candi[candi[0]]
                r_idx = inter_candi[candi[-1]]
                _, pt_idx, _ = get_middle_in_curve_seg(l_idx, r_idx, curve, dm_c)
                clust_candi.append(pt_idx)
            # 对于该条件下的候选拐点，计算与之前拐点的距离，当间隔大于阈值，则成为新的候选拐点
            indvi_candi = []
            for can in clust_candi:
                flag = True
                for f_can in finial_candidates:
                    if dm_c[can][f_can] < (gap * 0.75):
                        flag = False
                        break
                if flag:
                    indvi_candi.append(can)
            finial_candidates.extend(indvi_candi)
        finial_candidates = sorted(finial_candidates)
        return finial_candidates

    def _map_pt_to_track(self, corners_c, dm_c, track, dm_t):
        """ 将曲线轨迹点匹配到原始轨迹中
            输入：
                corners: 带映射拐点在曲线索引
                dm_c: 曲线轨迹点距离矩阵
                track: 原始轨迹
                dm_t: 原始轨迹点距离矩阵
            返回：
                track_pts: 原始轨迹中拐点索引
        """
        n, m = dm_c.shape[0], dm_t.shape[0]
        c_len, t_len = dm_c[0][n - 1], dm_t[0][m - 1]
        # 计算b样条曲线起点，到每个拐点的线段长度占总长的比例
        corners_ratio = [dm_c[0][pt_idx] / c_len for pt_idx in corners_c]
        corners_t = []
        # 按相同比例映射到原始轨迹，得到原始轨迹的拐点
        for corner_ratio in corners_ratio:
            dist_t = corner_ratio * t_len
            _, corner_t, _ = find_point_by_distance(track, dm_t, 0, dist_t)
            corners_t.append(corner_t)
        corners_t = sorted(list(set(corners_t)))
        # 合并图像距离较近的拐点
        corners_t = self._compose_closed_points(corners_t, track, dm_t)
        corners_t = [0, len(track) - 1] if len(corners_t) < 2 else corners_t
        return corners_t

    def _compose_closed_points(self, corners_t, track, dm_t):
        """ 合并几何距离相近的点，消除由于书写时的顿笔、提笔造成的多余拐点
            输入：
                corners_t: 轨迹track的拐点索引
                track: 轨迹点集合
                dm_t: 轨迹track的线段距离矩阵
            返回：
                corners_t: 消除相近点后的拐点索引
        """
        # 由于几何距离相近的点可能有较远的线段距离，如C形轨迹的首尾点，因此需要限制线段距离
        len_thresh = max(dm_t[0][dm_t.shape[0] - 1] / 5, 2 * self.fuse_range)
        while True:
            if len(corners_t) <= 2:
                break
            eds = [euclidean_distance(track[i], track[j]) for i, j in zip(corners_t[:-1], corners_t[1:])]
            i = np.array(eds).argmin()
            pt_1, pt_2, ed = corners_t[i], corners_t[i + 1], eds[i]
            if len_thresh > dm_t[pt_1][pt_2] and self.fuse_range > ed:
                pt_m = get_middle_in_curve_seg(pt_1, pt_2, track, dm_t)[1]
                corners_t = corners_t[:i] + [pt_m] + corners_t[i + 2:]
            else:
                break
        return corners_t


class GetStrokesRelation(object):

    def __init__(self):
        self._press_thresh = 0.2
        self._dst_size = 512  # 目标尺寸
        self._kernel_size = 3  # 膨胀核尺寸
        self._hinge_size = 22  # 最小长度

    def __call__(self, cchar: WritingData):
        strokes = cchar.strokes
        stroke_relations = self._get_all_relations(strokes)
        return stroke_relations

    def _get_all_relations(self, strokes):
        n_stroke = len(strokes)
        stroke_relations = {}
        stroke_mats, stroke_skeletons, stroke_tracks = self._get_stroke_mats_skeletons_tracks(strokes=strokes)
        for idx_a in range(n_stroke):
            for idx_b in range(idx_a + 1, n_stroke):
                mat_a = stroke_mats[idx_a]
                mat_b = stroke_mats[idx_b]
                skeleton_a = stroke_skeletons[idx_a]
                skeleton_b = stroke_skeletons[idx_b]
                track_a = stroke_tracks[idx_a]
                track_b = stroke_tracks[idx_b]
                stroke_relations[(idx_a, idx_b)] = \
                    self._estimate_relation(mat_a, mat_b, skeleton_a, skeleton_b, track_a, track_b)
        return stroke_relations

    def _filter_track(self, stroke_array):
        stroke_track = stroke_array[:2, :2]
        for i in range(2, len(stroke_array)):
            y, x, press = stroke_array[i]
            if press > self._press_thresh:
                stroke_track = np.vstack([stroke_track, np.array([y, x])])
        return stroke_track

    def _estimate_relation(self, mat_a, mat_b, skeleton_a, skeleton_b, track_a, track_b):
        # 计算相交区域轮廓
        skeleton_intersection = cv2.bitwise_and(skeleton_a, skeleton_b)
        intersect_contours, _ = cv2.findContours(skeleton_intersection, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        stroke_relation_list = []
        if len(intersect_contours) == 0:
            # TODO: 是否可以共享一个卷积核实例
            mat_a_dilate = cv2.dilate(mat_a, kernel=np.ones((self._kernel_size, self._kernel_size), dtype=np.uint8))
            mat_b_dilate = cv2.dilate(mat_b, kernel=np.ones((self._kernel_size, self._kernel_size), dtype=np.uint8))
            mat_intersection = cv2.bitwise_and(mat_a_dilate, mat_b_dilate)
            intersect_mat_contours, _ = cv2.findContours(mat_intersection, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(intersect_mat_contours) == 0:
                stroke_relation_list.append(STROKE_BIRElAT_T.get('detached'))
            else:
                for intersect_contour in intersect_mat_contours:
                    cross_point = self.get_contour_focus(intersect_contour)
                    _, a_seg_dis = self._find_nearst_point(track_b, cross_point)
                    _, b_seg_dis = self._find_nearst_point(track_a, cross_point)
                    a_seg_min_dis = min(a_seg_dis)
                    b_seg_min_dis = min(b_seg_dis)
                    if a_seg_min_dis < self._hinge_size and b_seg_min_dis < self._hinge_size:
                        stroke_relation_list.append(STROKE_BIRElAT_T.get('connected'))
                    else:
                        stroke_relation_list.append(STROKE_BIRElAT_T.get('cut_off'))
        else:
            for contour in intersect_contours:
                point = self.get_contour_focus(contour)
                cut_label_a = self._line_split_direction(track_a, point, self._hinge_size)
                cut_label_b = self._line_split_direction(track_b, point, self._hinge_size)
                if cut_label_a and cut_label_b:
                    stroke_relation_list.append(STROKE_BIRElAT_T.get('connected'))
                elif not cut_label_a and not cut_label_b:
                    stroke_relation_list.append(STROKE_BIRElAT_T.get('crossed'))
                else:
                    stroke_relation_list.append(STROKE_BIRElAT_T.get('cut_off'))
        stroke_relation_list = list(set(stroke_relation_list))
        return stroke_relation_list

    def _get_stroke_mats_skeletons_tracks(self, strokes):
        """
        获取全部笔划的图像和矩阵 均resize到目标尺度
        """
        stroke_mats = []
        stroke_skeletons = []
        stroke_tracks = []
        for stroke in strokes:
            stroke_mat = stroke.mat
            stroke_array = stroke.array[:, :3]
            stroke_track = self._filter_track(stroke_array)
            height, width = stroke.size
            # TODO: 性能优化；这个计算为什么，与直接用self._dst_size有什么区别？
            src_size = max(height, width)
            dst_ratio = 1.0 * self._dst_size / src_size
            dst_heigth = round(height * dst_ratio)
            dst_width = round(width * dst_ratio)
            dst_stroke_mat = cv2.resize(stroke_mat, (dst_width, dst_heigth), interpolation=cv2.INTER_LINEAR)
            _, dst_stroke_mat = cv2.threshold(dst_stroke_mat, 10, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            dst_stroke_track = stroke_track * (dst_heigth, dst_width)
            dst_stroke_track = dst_stroke_track.astype(np.int32)
            dst_stroke_skeleton = self._get_skeleton_mat(dst_stroke_mat)
            stroke_mats.append(dst_stroke_mat)
            stroke_skeletons.append(dst_stroke_skeleton)
            stroke_tracks.append(dst_stroke_track)
        return stroke_mats, stroke_skeletons, stroke_tracks

    def _get_skeleton_mat(self, stroke_mat):
        """ 获取笔划图像的骨架, 注意需要3 * 3 膨胀 """
        skelete_mat = (morphology.skeletonize(stroke_mat, method='lee') > 0).astype(np.uint8) * 255
        skelete_mat = cv2.dilate(skelete_mat, kernel=np.ones((3, 3), dtype=np.uint8))
        return skelete_mat

    @staticmethod
    def get_contour_focus(contour):
        """
        获取轮廓区域的中心/重心位置
        """
        if len(contour) > 1:
            M = cv2.moments(contour)
            if M['m00'] != 0:
                x = round(M['m10'] / M['m00'])
                y = round(M['m01'] / M['m00'])
            else:
                contour = np.squeeze(contour, axis=1)
                x, y = np.mean(contour, axis=0)
                x = np.round(x)
                y = np.round(y)
        else:
            x, y = contour[0, 0]
        return np.array([y, x], dtype=np.int32)

    @staticmethod
    def _get_point_line_max_dis(line, point):
        """
        获取点到曲线的最大距离
        """
        line = np.transpose(line)
        disnpy = line - np.array(point)
        dislist = np.sqrt(np.sum(np.power(disnpy, 2), axis=-1))
        return np.max(dislist)

    def _find_nearst_point(self, line, pt):
        """
        寻找曲线上到指定点距离最近的点
        """
        disnpy = line - np.array(pt)
        dislist = np.sqrt(np.sum(np.power(disnpy, 2), axis=-1))
        pt_idx = np.argmin(dislist)
        pt_nearst = line[pt_idx]
        seg_max_first = self._get_point_line_max_dis(np.transpose(line[: pt_idx + 1]), pt_nearst)
        seg_max_second = self._get_point_line_max_dis(np.transpose(line[pt_idx:]), pt_nearst)
        seg_dis = [seg_max_first, seg_max_second]
        return pt_nearst, seg_dis

    @staticmethod
    def _mod(pt):
        return math.sqrt(pt[0] * pt[0] + pt[1] * pt[1])

    def _get_included_angle(self, start_pt, center_pt, end_pt):
        """
            获取三个点的夹角
        """
        first_edge = center_pt - start_pt
        second_edge = center_pt - end_pt
        first_mod = self._mod(first_edge)
        second_mod = self._mod(second_edge)
        dotvalue = np.dot(first_edge, second_edge)
        cosvalue = dotvalue / (first_mod * second_mod)
        return cosvalue

    def _seg_edge_direction(self, seg_edge_pts, cross_pt):
        """
            观察笔划关系的方向性
        """
        same_direction = True
        for i in range(len(seg_edge_pts) - 1):
            start_pt = seg_edge_pts[i]
            end_pt = seg_edge_pts[i + 1]
            cosvalue = self._get_included_angle(start_pt, cross_pt, end_pt)
            if cosvalue < 0:
                same_direction = False
        return same_direction

    def _line_split_direction(self, line, cross_pt, hinge_size):
        disnpy = line - np.array(cross_pt)
        dislist = np.sqrt(np.sum(np.power(disnpy, 2), axis=-1))
        dislistmask = dislist > hinge_size
        seg_edge_ids = []
        for idx in range(len(dislistmask) - 1):
            if dislistmask[idx] == True and dislistmask[idx + 1] == False:
                seg_edge_ids.append(idx)
            if dislistmask[idx] == False and dislistmask[idx + 1] == True:
                seg_edge_ids.append(idx)
        seg_edge_pts = line[seg_edge_ids]
        same_direction = self._seg_edge_direction(seg_edge_pts, cross_pt)
        return same_direction

    def _edge_cross_distance(self, line, pts, hinge_size):
        """
        一个或者多个交点的情况下，判断与端点最近的交点的切分位置
        """
        edge_cross = True
        linestr = LineString(line)
        for pt in pts:
            point = Point(pt)
            segments, (_, _, cut_point) = cut_by_point(linestr, point)
            if len(segments) < 2:
                edge_cross = False
            else:
                segment1 = np.array((segments[0].xy[0], segments[0].xy[1]))
                segment2 = np.array((segments[1].xy[0], segments[1].xy[1]))
                distance1 = self._get_point_line_max_dis(segment1, cut_point)
                distance2 = self._get_point_line_max_dis(segment2, cut_point)
                if distance1 < hinge_size or distance2 < hinge_size:
                    edge_cross = False
        return edge_cross

    def _get_direlat_type(self, digraph, i, j):
        if self._is_detached(digraph, i, j):
            return STROKE_BIRElAT_T['detached']
        elif self._is_connected(digraph, i, j):
            return STROKE_BIRElAT_T['connected']
        elif self._is_cut_off(digraph, i, j):
            return STROKE_BIRElAT_T['cut_off']
        elif self._is_crossed(digraph, i, j):
            return STROKE_BIRElAT_T['crossed']
        else:
            return STROKE_BIRElAT_T['unknown']

    @staticmethod
    def _is_detached(digraph, i, j):
        if digraph[i][j] == STROKE_RElAT_T['detached'] and \
                digraph[j][i] == STROKE_RElAT_T['detached']:
            return True
        else:
            return False

    @staticmethod
    def _is_cut_off(digraph, i, j):
        if (digraph[i][j] == STROKE_RElAT_T['cut_off'] and
            (digraph[j][i] == STROKE_RElAT_T['connected'] or digraph[j][i] ==
             STROKE_RElAT_T['detached'])) or (
                digraph[j][i] == STROKE_RElAT_T['cut_off'] and
                (digraph[i][j] == STROKE_RElAT_T['connected'] or digraph[i][j] ==
                 STROKE_RElAT_T['detached'])):
            return True
        elif digraph[i][j] == STROKE_RElAT_T['cut_triple'] and \
                digraph[j][i] == STROKE_RElAT_T['cut_triple']:
            return True
        else:
            return False

    @staticmethod
    def _is_crossed(digraph, i, j):
        if digraph[i][j] == STROKE_RElAT_T['cut_off'] and \
                digraph[j][i] == STROKE_RElAT_T['cut_off']:
            return True
        else:
            return False

    @staticmethod
    def _is_connected(digraph, i, j):
        if (digraph[i][j] == STROKE_RElAT_T['connected'] and digraph[j][i] ==
            STROKE_RElAT_T['connected']) or (
                digraph[i][j] == STROKE_RElAT_T['detached'] and digraph[j][i] ==
                STROKE_RElAT_T['connected']) or (
                digraph[j][i] == STROKE_RElAT_T['detached'] and digraph[i][j] ==
                STROKE_RElAT_T['connected']):
            return True
        else:
            return False

    @staticmethod
    def _is_unknown_1(digraph, i, j):
        if (digraph[i][j] == STROKE_RElAT_T['detached'] and digraph[j][i] !=
            STROKE_RElAT_T['detached']) or (
                digraph[j][i] == STROKE_RElAT_T['detached'] and digraph[i][j] !=
                STROKE_RElAT_T['detached']):
            return True
        else:
            return False

    @staticmethod
    def _is_unknown_2(digraph, i, j):
        if digraph[i][j] == STROKE_RElAT_T['unknown'] or \
                digraph[j][i] == STROKE_RElAT_T['unknown']:
            return True
        else:
            return False


class GetStrokeCurvature(object):

    def __init__(self):
        self.bins = 12  # 采样数，一般不变
        self.min_len = 0.225  # 需要计算弧度的最小笔段长度，如果小于该长度，则不计算

    def __call__(self, stroke_wd, corner=None):
        """ 衡量笔划中每个笔段的弯曲程度 用长度n的列表表示弯曲程度
            在笔段首尾连一条直线l 在l均匀取n-1个点 共组成n段            
            对每段末端做与l的垂线h h与笔段轨迹的交点p到与l的交点p'的距离为列表每项的值
            输入：
                stroke_wd
                corner: 每个笔划的拐点在该笔划轨迹点序列中的索引，默认头尾两个拐点
            返回：
                curvature: 弯曲度
        """
        track = stroke_wd.track
        corner = corner if corner else [0, len(track) - 1]
        curvature = []
        # 此处所有笔段统一考虑，对于较短笔段数值普遍较低
        # TODO: curvature_hist数值按笔划长度标准化
        for i in range(len(corner) - 1):
            seg_track = track[corner[i]: corner[i + 1] + 1]
            curvature.append(self._get_curvature_hist(seg_track))
        return curvature
    
    def _get_curvature_hist(self, track):
        if len(track) <= 1:
            return None
        seg_track_xy = track[:, ::-1]
        if (seg_track_xy[0] == seg_track_xy[-1]).all():
            return np.zeros((1, 20), dtype=np.float32)
        seg_horizon = rotate_array(seg_track_xy)
        curv_hist = track_sample_hist(seg_horizon, 20)
        return curv_hist.tolist()
