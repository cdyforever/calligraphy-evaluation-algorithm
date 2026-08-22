""" 评测模块，评测包含5个维度
    1. 整体：整体位置偏差、整体形状偏差
    2. 部件：每个部件位置偏差、形状偏差
    3. 笔划：每个笔划长度偏差、每个笔划中笔段的长度比例、角度偏差
    4. 部件关系(future)：部件之间的距离、形状偏差
    5. 笔划关系(future)：笔划之间相离、相接、相切、相交关系

    作者：金秋
    创建时间：03/19/2022
    修订时间：04/20/2022 陈禹
"""
from calligraphy_evaluation.functions.eval.param import DIRECT_RANGE, \
    CONTOUR_DIST_T, CONTOUR_LEN_BIAS, CONTOUR_DELTA_LEN_T, CONTOUR_AREA_BIAS, CONTOUR_DELTA_AREA_T, \
    STRUCT_ADJ_DIST_BIAS, STRUCT_ADJ_DELTA_DIST_T, STRUCT_ADJ_RADIAN_T, \
    STRUCT_EC_DIST_BIAS, STRUCT_EC_DELTA_DIST_T, STRUCT_EC_RADIAN_T, STROKE_DELTA_INTER_DIST_T, OVERLAP_THRESH, \
    STROKE_LEN_BIAS, STROKE_DELTA_LEN_T, STROKE_RADIAN_T, STROKE_MIS_DIRECT_RADIAN_T, SEG_DELTA_LEN_T, \
    CURV_FIT_T, CURV_STATUS_T, STROKE_POS_DIST_BIAS, STROKE_POS_DELTA_DIST_T, STROKE_POS_RADIAN_T, \
    SEG_CURVATURE_TOLERANCE_COEF_FOR_STROKE
from calligraphy_evaluation.functions.label import ADJ_STRUCT, EC_STRUCT, STROKE_DIRECT_LABEL, STROKE_BIRElAT_LABEL
from calligraphy_evaluation.functions.utils.geom_func import get_delta_radian, get_shift_for_revise, \
    get_convex_overlap_ratio, euclidean_distance
from calligraphy_evaluation.functions.eval.utils import get_pos_diff, is_too_far
from calligraphy_evaluation.functions.algorithm.match_segments import StrokeSegmentMatcher
from calligraphy_evaluation.functions.preprocess import Evaluation, EvalResult, EvalFeature, EvalMeta

import numpy as np


class Evaluator(object):

    def __init__(self):
        self.direct_range = DIRECT_RANGE
        self.contour_dist_t = CONTOUR_DIST_T
        self.contour_len_bias = CONTOUR_LEN_BIAS
        self.contour_delta_len_t = CONTOUR_DELTA_LEN_T
        self.contour_area_bias = CONTOUR_AREA_BIAS
        self.contour_delta_area_t = CONTOUR_DELTA_AREA_T

        self.struct_adj_dist_bias = STRUCT_ADJ_DIST_BIAS
        self.struct_adj_delta_dist_t = STRUCT_ADJ_DELTA_DIST_T
        self.struct_adj_radian_t = STRUCT_ADJ_RADIAN_T
        self.struct_ec_dist_bias = STRUCT_EC_DIST_BIAS
        self.struct_ec_delta_dist_t = STRUCT_EC_DELTA_DIST_T
        self.struct_ec_radian_t = STRUCT_EC_RADIAN_T
        self.stro_delta_inter_dist_t = STROKE_DELTA_INTER_DIST_T
        self.struct_overlap_t = OVERLAP_THRESH

        self.stro_len_bias = STROKE_LEN_BIAS
        self.stro_delta_len_t = STROKE_DELTA_LEN_T
        self.stro_radian_t = STROKE_RADIAN_T
        self.seg_delta_len_t = SEG_DELTA_LEN_T
        self.curv_fit_t = CURV_FIT_T
        self.curv_status_t = CURV_STATUS_T
        self.stro_pos_dist_bias = STROKE_POS_DIST_BIAS
        self.stro_pos_delta_dist_t = STROKE_POS_DELTA_DIST_T
        self.stro_pos_radian_t = STROKE_POS_RADIAN_T

        self.adj_struct = ADJ_STRUCT
        self.ec_struct = EC_STRUCT
        self.segment_matcher = StrokeSegmentMatcher()

    def __call__(self, user_feat: EvalFeature, std_feat: EvalFeature, meta: EvalMeta,
                 aligned_user_feat: EvalFeature = None):
        """  """
        assert isinstance(user_feat, EvalFeature), 'user_feat必须是EvalFeature类型。'
        assert isinstance(std_feat, EvalFeature), 'std_feat必须是EvalFeature类型。'
        evaluation = Evaluation()
        ensemble_result = self.evaluate_ensemble(user_feat.cchar_feat, std_feat.cchar_feat, meta)

        order_result = self.evaluate_order(
            user_feat.strokes_seq, std_feat.strokes_seq)
        stro_rel_result = self.evaluate_strokes_relation(
            user_feat.strokes_relation, std_feat.strokes_relation,
            user_feat.strokes_seq)
        # 对于笔划、结构，评价尺寸对齐后的书写特征
        user_feat = aligned_user_feat if aligned_user_feat else user_feat
        strokes_result = self.evaluate_strokes(
            user_feat.strokes_feat, std_feat.strokes_feat,
            # user_feat.components_feat, std_feat.components_feat,
            meta)
        structure_result = self.evaluate_structure(
            user_feat.cchar_feat, std_feat.cchar_feat,
            user_feat.components_feat, std_feat.components_feat,
            meta)
        inter_strokes_result = self.evaluate_inter_strokes(
            user_feat.strokes_feat, std_feat.strokes_feat,
            meta)
        components_result = self.evaluate_components(
            user_feat.components_feat, std_feat.components_feat,
            meta)
        evaluation.update_ensemble(ensemble_result)
        evaluation.update_component(components_result)
        evaluation.update_stroke(strokes_result)
        evaluation.update_structure(structure_result)
        evaluation.update_strokes_relation(stro_rel_result)
        evaluation.update_inter_strokes(inter_strokes_result)
        evaluation.update_order(order_result)
        evaluation.update_meta(meta)
        return evaluation

    def evaluate_order(self, u_strokes_seq, s_strokes_seq) -> EvalResult:
        user_seq = u_strokes_seq
        std_seq = s_strokes_seq
        labels = {'idx': None, 'order_label': False}
        metric = {'delta_order': 0.}
        for user_idx, std_idx in zip(user_seq, std_seq):
            if user_idx != std_idx:
                labels = {'idx': (user_idx, std_idx), 'order_label': True}
                metric = {'delta_order': 1.0}
                break
        return EvalResult(labels=labels, metric=metric)

    def evaluate_ensemble(self, user_ense_feat, std_ense_feat, meta: EvalMeta) -> EvalResult:
        """ 评价整体 """
        metric, labels = self._eval_contour(user_ense_feat, std_ense_feat)
        labels['name'] = meta.cchar_name
        # 单笔划字忽略面积相关评测
        if meta.n_strokes <= 1:
            labels['shape_label'] = None
            labels['overlap_label'] = False
            metric['delta_h'] = 0
            metric['delta_w'] = 0
            metric['delta_area'] = 0
            metric['delta_overlap'] = 0
        result = EvalResult(metric=metric, labels=labels)
        return result

    def evaluate_components(self, user_comps_feat, std_comps_feat, meta: EvalMeta) -> EvalResult:
        """ 评价汉字部件，包括：1.形状，2.中心位置
        """
        assert len(user_comps_feat) == len(std_comps_feat) == len(meta.comps_name), \
            'user_comps_feat、std_comps_feat、comps_label数量必须一致。'
        results = []
        for idx, (user_comp_feat, std_comp_feat, comp_name, strokes_idx) in enumerate(
                zip(user_comps_feat, std_comps_feat, meta.comps_name, meta.components)):
            metric, labels = self._eval_contour(user_comp_feat, std_comp_feat)
            labels['name'] = comp_name
            labels['idx'] = idx
            # 单笔划部件忽略面积相关评测
            if len(strokes_idx) <= 1:
                labels['shape_label'] = None
                labels['overlap_label'] = False
                metric['delta_h'] = 0
                metric['delta_w'] = 0
                metric['delta_area'] = 0
                metric['delta_overlap'] = 0
            result = EvalResult(metric=metric, labels=labels)
            results.append(result)
        return EvalResult(sub=results)

    def evaluate_structure(self, user_ense_feat, std_ense_feat, user_comps_feat, std_comps_feat,
                           meta: EvalMeta) -> EvalResult:
        assert len(user_comps_feat) == len(std_comps_feat) == len(meta.comps_name), \
            'user_comps_feat、std_comps_feat、comps_label数量必须一致。'
        n_comps = len(std_comps_feat)
        ense_metric, ense_labels = self._eval_contour(user_ense_feat, std_ense_feat)
        if meta.n_strokes <= 1:
            ense_labels['shape_label'] = None
        # TODO：结构类型关联部件个数，在有限组合中评价
        struct_corr_label = True
        results = []
        if meta.structure_name in self.adj_struct:
            radian_thresh = self.struct_adj_radian_t
            len_ratio_thresh = self.struct_adj_delta_dist_t
            len_bias = self.struct_adj_dist_bias
        elif meta.structure_name in self.ec_struct:
            radian_thresh = self.struct_ec_radian_t
            len_ratio_thresh = self.struct_ec_delta_dist_t
            len_bias = self.struct_ec_dist_bias
        else:
            ense_labels['struct_corr_label'] = struct_corr_label
            return EvalResult(metric=ense_metric, labels=ense_labels, sub=results)

        for idx_a in range(n_comps - 1):
            idx_b = idx_a + 1
            user_comp_feat_a, user_comp_feat_b = user_comps_feat[idx_a], user_comps_feat[idx_b]
            std_comp_feat_a, std_comp_feat_b = std_comps_feat[idx_a], std_comps_feat[idx_b]
            metric, labels = self._eval_contours_relation(user_comp_feat_a, user_comp_feat_b,
                                                          std_comp_feat_a, std_comp_feat_b,
                                                          len_ratio_thresh, len_bias, radian_thresh)
            # TODO 对于相邻结构，部件连线角度差异过大/对于包围结果，连线过长
            if labels['rotation_label']:  # 若存在一对部件有结构错误，则整字结构错误
                struct_corr_label = False
            if labels['exchanged']:
                name = (meta.comps_name[idx_b], meta.comps_name[idx_a])
                idx = (idx_b, idx_a)
            else:
                name = (meta.comps_name[idx_a], meta.comps_name[idx_b])
                idx = (idx_a, idx_b)
            labels['name'] = name
            labels['idx'] = idx
            results.append(EvalResult(metric=metric, labels=labels))
        ense_labels['struct_corr_label'] = struct_corr_label
        return EvalResult(metric=ense_metric, labels=ense_labels, sub=results)

    def evaluate_inter_strokes(self, user_strokes_feat, std_strokes_feat, meta: EvalMeta) -> EvalResult:
        """ 评价笔画之间差异 """
        n_strokes = meta.n_strokes
        u_dist_mat = np.zeros((n_strokes, n_strokes), dtype=np.float32)
        u_radi_mat = np.zeros((n_strokes, n_strokes), dtype=np.float32)
        s_dist_mat = np.zeros((n_strokes, n_strokes), dtype=np.float32)
        s_radi_mat = np.zeros((n_strokes, n_strokes), dtype=np.float32)
        # 只评价部件内的笔划间差异
        for component in meta.components:
            for i in range(len(component)):
                for j in range(i + 1, len(component)):
                    a, b = component[i], component[j]
                    u_radi_mat[a][b], u_dist_mat[a][b] = \
                        get_pos_diff(user_strokes_feat[a].focus, user_strokes_feat[b].focus, reverse_y=True)
                    s_radi_mat[a][b], s_dist_mat[a][b] = \
                        get_pos_diff(std_strokes_feat[a].focus, std_strokes_feat[b].focus, reverse_y=True)
                    u_radi_mat[b][a], u_dist_mat[b][a] = u_radi_mat[a][b], u_dist_mat[a][b]
                    s_radi_mat[b][a], s_dist_mat[b][a] = s_radi_mat[a][b], s_dist_mat[a][b]

        sub_results = []
        for res in self._eval_stro_inter_dist(u_dist_mat, s_dist_mat, u_radi_mat, s_radi_mat):
            metric, labels = res['metric'], res['labels']
            sia, sib = labels['idx']
            uia, uib = user_strokes_feat[sia].idx, user_strokes_feat[sib].idx
            labels['u_idx'] = (uia, uib)
            sub_results.append(EvalResult(metric=metric, labels=labels))
        return EvalResult(sub=sub_results)

    def evaluate_strokes(self,
                         user_strokes_feat, std_strokes_feat,
                         # user_comps_feat, std_comps_feat,
                         meta: EvalMeta) -> EvalResult:
        """ 评价笔划 """
        results = []
        # u_sidx2ccentriod = self._map_sidx_to_ccentriod(user_comps_feat)
        # s_sidx2centriod = self._map_sidx_to_ccentriod(std_comps_feat)
        for user_stro_feat, std_stro_feat, stroke_name in zip(user_strokes_feat, std_strokes_feat, meta.strokes_name):
            # 笔段匹配
            m_status, m_segs, m_result, head_status, rear_status = \
                self._get_match_status(user_stro_feat, std_stro_feat, stroke_name)
            u_idx, s_idx, num_segs, uidx2sidx = m_segs
            u_segs_ratio, u_segs_radian, u_segs_curv, s_segs_ratio, s_segs_radian, s_segs_curv = m_result
            # 笔段(长度、角度、弯曲度)
            ratio_results = self._eval_segs_ratio(u_segs_ratio, s_segs_ratio, u_idx)
            rotat_results = self._eval_segs_radian(u_segs_radian, s_segs_radian, u_idx)
            seg_curv_tolerance_coef = SEG_CURVATURE_TOLERANCE_COEF_FOR_STROKE[stroke_name]
            curv_results = self._eval_segs_curvature(u_segs_curv, s_segs_curv,
                                                     u_segs_ratio, user_stro_feat.length,
                                                     seg_curv_tolerance_coef, u_idx)
            # 整合笔段结果列表
            seg_results = []
            for ratio_res, rotat_res, curv_res in zip(ratio_results, rotat_results, curv_results):
                # 笔画主要笔段索引
                src_idx = ratio_res['labels']['idx']
                idx = uidx2sidx[src_idx] if src_idx in uidx2sidx.keys() else -1
                metric = {k: v for d in [ratio_res, rotat_res, curv_res] for k, v in d['metric'].items()}
                labels = {k: v for d in [ratio_res, rotat_res, curv_res] for k, v in d['labels'].items()}
                labels['src_idx'] = src_idx
                labels['idx'] = idx
                seg_results.append(EvalResult(metric=metric, labels=labels))
            # # 笔划位置
            # user_focus_a = user_stro_feat.focus
            # user_focus_b = u_sidx2ccentriod[user_stro_feat.idx]
            # std_focus_a = std_stro_feat.focus
            # std_focus_b = s_sidx2centriod[std_stro_feat.idx]
            # metric, labels = self._eval_relative_position(user_focus_a, user_focus_b, std_focus_a, std_focus_b,
            #                                               self.stro_pos_delta_dist_t, self.stro_pos_dist_bias,
            #                                               self.stro_pos_radian_t)
            # 笔划总长度(匹配段总长)
            user_len = user_stro_feat.length * sum(u_segs_ratio)
            std_len = std_stro_feat.length * sum(s_segs_ratio)
            length_label, delta_len = compute_deformation(user_len, std_len, self.stro_delta_len_t,
                                                          self.stro_len_bias)
            metric = {
                'delta_len': float(delta_len),
                'std_len': float(std_len)
            }
            labels = {
                'len_label': length_label,
                'head_label': head_status,
                'rear_label': rear_status,
                'match_status': m_status,
                'idx': user_stro_feat.idx,
                'name': stroke_name
            }
            results.append(EvalResult(metric=metric, labels=labels, sub=seg_results))
        return EvalResult(sub=results)

    def evaluate_strokes_relation(self, u_stro_rel: dict, s_stro_rel: dict, u_seq) -> EvalResult:
        # 若标准关系标注为空，或笔画数量小于等于1，则返回None
        if s_stro_rel is None or len(u_seq) <= 1:
            return None
        stro_num = len(u_seq)
        err_cnt = 0
        relations = []
        # 对于std中的关系，检查user对应笔划的关系是否一致
        for s_idx, s_rel in s_stro_rel.items():
            sia, sib = s_idx
            u_idx = (u_seq[sia], u_seq[sib])
            u_rel = self._get_stroke_rel_label(u_stro_rel, u_idx)
            u_label = STROKE_BIRElAT_LABEL[sorted(u_rel)[0]]
            s_label = STROKE_BIRElAT_LABEL[sorted(s_rel)[0]]
            if len(np.intersect1d(u_rel, s_rel)) == 0:
                # 当std关系与user不一致时，记录std索引、user关系、std关系
                labels = {'idx': s_idx, 'u_idx': u_idx, 'u_label': u_label, 's_label': s_label}
                relations.append(EvalResult(labels=labels))
                err_cnt += 1
        # 笔划关系差异，考虑关系不同的笔划对数，与笔划总数
        delta_rel = err_cnt / max(stro_num, 1)
        metric = {'delta_rel': delta_rel}
        result = EvalResult(metric=metric, sub=relations)
        return result

    @staticmethod
    def _get_stroke_rel_label(stro_rel: dict, stro_idx):
        """ 获取笔划关系字典中指定笔划对的关系
            若字典中不存在(A, B)，则会寻找(B, A)；若都不存在则返回None
        """
        rel_label = stro_rel.get(stro_idx)
        if rel_label is None:
            stro_idx = (stro_idx[1], stro_idx[0])
            rel_label = stro_rel.get(stro_idx)
            return rel_label
        return rel_label

    def _get_match_status(self, user_stro_feat, std_stro_feat, stroke_name):
        """ 获取笔划匹配状态
            输入：
                user_stro_feat: user笔划特征
                std_stro_feat: std笔划特征
            输出：
                m_status: 包含3种状态
                    1.coincide: 笔段数一致
                    2.matched: 笔段数不一致，但可匹配
                    3.mismatched: 笔段数不一致，且不可匹配的
                m_segs: user首段索引，std首段索引，匹配段数
                head_status: more首段多余，less首段缺失，None无（mismatched时无效）
                rear_status: more尾段多余，less尾段缺失，None无（mismatched时无效）
        """
        # user_idx: 匹配笔段的首段，在user笔划中的段索引
        # std_idx: 匹配笔段的首段，在std笔划中的段索引
        # n_segs: 匹配笔段的段数
        # num_u: user段数
        # num_s: std段数
        # user_comment_map: 用户书写的笔段id和实际的笔段id的映射
        u_idx, s_idx, num_segs, num_u, num_s, uidx2sidx = \
            self.segment_matcher(user_stro_feat, std_stro_feat, stroke_name)
        if u_idx == s_idx == 0 and num_u == num_s and num_segs != 0:
            m_status = 'coincide'
        elif num_segs == 0:
            m_status = 'mismatched'
        else:
            m_status = 'matched'
        num_head = u_idx - s_idx
        num_rear = num_u - u_idx - num_s + s_idx
        head_status = triple_label(num_head, 0)
        rear_status = triple_label(num_rear, 0)
        if m_status != 'mismatched':
            u_segs_ratio = user_stro_feat.ratios[u_idx: u_idx + num_segs]
            u_segs_radian = user_stro_feat.radians[u_idx: u_idx + num_segs]
            u_segs_curv = user_stro_feat.curvature[u_idx: u_idx + num_segs]
            s_segs_ratio = std_stro_feat.ratios[s_idx: s_idx + num_segs]
            s_segs_radian = std_stro_feat.radians[s_idx: s_idx + num_segs]
            s_segs_curv = std_stro_feat.curvature[s_idx: s_idx + num_segs]
        else:
            u_segs_ratio = user_stro_feat.ratios
            u_segs_radian = user_stro_feat.radians
            u_segs_curv = user_stro_feat.curvature
            s_segs_ratio = std_stro_feat.ratios
            s_segs_radian = std_stro_feat.radians
            s_segs_curv = std_stro_feat.curvature
        m_result = (u_segs_ratio, u_segs_radian, u_segs_curv, s_segs_ratio, s_segs_radian, s_segs_curv)
        m_segs = (u_idx, s_idx, num_segs, uidx2sidx)
        return m_status, m_segs, m_result, head_status, rear_status

    @staticmethod
    def _map_sidx_to_ccentriod(comps_feat):
        """ 找到笔划对应的部件重心，用于评测笔划位置 """
        sidx2cfocus = {}
        for comp_feat in comps_feat:
            for stroke_idx in comp_feat.strokes_idx:
                sidx2cfocus[stroke_idx] = comp_feat.centroid
        return sidx2cfocus

    def _eval_contour(self, user_contour_feat, std_contour_feat):
        """ 评价轮廓，包括：1.形状，2.中心位置，3.外包围
            用于“整体评价”、“部件评价”
            输入：
                user_contour_feat:
                std_contour_feat:
            返回：
                result: 结果字典
                    pos_label: 位置偏移方向标签
                    shape_label: 形状改变标签
                    distance: 偏移距离
                    delta_h: 高度相对差
                    delta_w: 宽度相对差
                    delta_area: 面积相对差
        """
        user_rect = user_contour_feat.rect
        user_focus = user_contour_feat.focus
        user_convexhull = user_contour_feat.convexhull
        std_rect = std_contour_feat.rect
        std_focus = std_contour_feat.focus
        std_convexhull = std_contour_feat.convexhull
        if user_focus and std_focus:
            user_centroid = user_focus
            std_centroid = std_focus
        else:
            user_centroid = self.get_rect_centroid(user_rect)
            std_centroid = self.get_rect_centroid(std_rect)
        pos_metric, pos_labels = self._eval_position(user_centroid, std_centroid)
        shape_metric, shape_labels = self._eval_shape(user_rect, std_rect, user_convexhull, std_convexhull)
        metric = {k: v for d in [pos_metric, shape_metric] for k, v in d.items()}
        labels = {k: v for d in [pos_labels, shape_labels] for k, v in d.items()}
        return metric, labels

    def _eval_contours_relation(self, user_comp_feat_a, user_comp_feat_b, std_comp_feat_a, std_comp_feat_b,
                                len_ratio_thresh, len_bias, radian_thresh):
        """ 评价部件关系，包括：1.距离是否过长/过短，2.方向是否正确
            输入：
                user_rect_a:
                user_rect_b:
                std_rect_a:
                std_rect_b:
            返回：
                result: 结果字典
                    rotation_label: 连线是否旋转
                    included_radian: 向标准弧度修正所需旋转的弧度
                    dist_label: 连线长度是否改变
                    delta_dist: 连线长度差异
                    mv_direct_label: 起点偏移方向
                    exchanged: False连线由a到b，True连线由b到a（由小到大）
        """
        user_rect_a, user_focus_a = user_comp_feat_a.rect, user_comp_feat_a.focus
        user_rect_b, user_focus_b = user_comp_feat_b.rect, user_comp_feat_b.focus
        std_rect_a, std_focus_a = std_comp_feat_a.rect, std_comp_feat_a.focus
        std_rect_b, std_focus_b = std_comp_feat_b.rect, std_comp_feat_b.focus
        exchanged = self._adjust_relative_subject(user_rect_a, user_rect_b)
        if exchanged:
            user_focus_b, user_focus_a, std_focus_b, std_focus_a = \
                user_focus_a, user_focus_b, std_focus_a, std_focus_b
        metric, labels = self._eval_relative_position(user_focus_a, user_focus_b, std_focus_a, std_focus_b,
                                                      len_ratio_thresh, len_bias, radian_thresh)
        # TODO: relative shape?
        labels['exchanged'] = exchanged  # 起点对象是否发生交换
        return metric, labels

    def _adjust_relative_subject(self, user_rect_a, user_rect_b):
        """ 以小面积为主体，exchanged是否发生交换 """
        user_area_a = self.get_rect_area(user_rect_a)
        user_area_b = self.get_rect_area(user_rect_b)
        if user_area_a > user_area_b:
            exchanged = True
        else:
            exchanged = False
        return exchanged

    @staticmethod
    def _eval_relative_position(user_focus_a, user_focus_b, std_focus_a, std_focus_b,
                                len_ratio_thresh, len_bias, radian_thresh=0.25) -> (dict, dict):
        """ 评估user的ab相对位置与std的ab的差异。若有差异，返回以a为对象的label和delta """
        user_radian, user_dist = get_pos_diff(user_focus_a, user_focus_b, reverse_y=True)
        std_radian, std_dist = get_pos_diff(std_focus_a, std_focus_b, reverse_y=True)
        dist_label, delta_dist = compute_deformation(user_dist, std_dist, len_ratio_thresh, len_bias)
        rotation_label, included_radian = compute_rotation(user_radian, std_radian, radian_thresh)
        mv_radian, mv_dist = get_shift_for_revise(user_radian, user_dist, std_radian, std_dist)
        mv_direct_label = compute_direction(mv_radian)
        mv_label, delta_mv = compute_movement(mv_dist, std_dist, len_ratio_thresh, len_bias)
        mv_direct_label = mv_direct_label if mv_label else None
        metric = {'included_radian': float(included_radian),  # 夹角弧度
                  'delta_dist': float(delta_dist),  # 距离差异
                  'delta_mv': float(delta_mv),  # 移动距离差异
                  }
        labels = {'rotation_label': rotation_label,  # 旋转标签，不变或顺/逆时针。如果发生旋转，则表示结构关系出错
                  'dist_label': dist_label,  # 距离变化标签，不变或过长/短
                  'mv_direct_label': mv_direct_label,  # 偏移方向标签
                  }
        return metric, labels

    def _eval_position(self, user_centroid, std_centroid) -> (dict, dict):
        """ 评价位置
            输入：
                user_centroid: 待测区域中心点
                std_centroid: 标准中心点
            返回：
                pos_label: user偏移位置标签，9种，其中8种为偏移方向，剩下1种为正常
                distance: user偏移位置距离
        """
        radian, distance = get_pos_diff(std_centroid, user_centroid, reverse_y=True)
        dist_label = is_too_far(distance, radian=radian, threshold=self.contour_dist_t)
        direct_label = compute_direction(radian, self.direct_range)
        pos_label = select_position_label(dist_label, direct_label)
        metric = {'distance': float(distance)}
        labels = {'pos_label': pos_label}
        return metric, labels

    def _eval_shape(self, user_rect, std_rect, user_convexhull, std_convexhull) -> (dict, dict):
        """ 评价形状（矩形）
            输入：
                user_rect: 待测矩形xywh
                std_rect: 标准矩形xywh
            返回：
                shape_label: 形状差异标签
                delta_h_norm:
                delta_w_norm:
                delta_area_norm:
        """
        user_h, user_w, user_area = get_rect_shape(user_rect)
        std_h, std_w, std_area = get_rect_shape(std_rect)
        h_label, delta_h = compute_deformation(user_h, std_h, self.contour_delta_len_t, self.contour_len_bias)
        w_label, delta_w = compute_deformation(user_w, std_w, self.contour_delta_len_t, self.contour_len_bias)
        area_label, delta_area = compute_deformation(user_area, std_area, self.contour_delta_area_t, self.contour_area_bias)
        # 宽高比，用于确定shape_label
        ar_label, _ = compute_deformation(user_w / user_h, std_w / std_h, 0)
        shape_label = select_shape_label(h_label, w_label, area_label, ar_label, delta_h, delta_w)
        overlap_label, delta_overlap = compute_overlap(user_convexhull, std_convexhull, self.struct_overlap_t)
        metric = {'delta_h': float(delta_h),
                  'delta_w': float(delta_w),
                  'delta_area': float(delta_area),
                  'delta_overlap': float(delta_overlap)  # delta_xx
                  }
        labels = {'shape_label': shape_label, 'overlap_label': overlap_label}
        return metric, labels

    def _eval_stro_inter_dist(self, u_dist_mat: np.ndarray, s_dist_mat: np.ndarray,
                              u_radi_mat: np.ndarray, s_radi_mat: np.ndarray) -> list:
        """ 评价笔画间距离差异
            输入：
                u_dist_mat: 待测汉字的笔划间距离矩阵，索引顺序为标准笔顺
                s_dist_mat: 标准汉字的笔划间距离矩阵
            返回：
                results:
        """
        assert u_dist_mat.shape == s_dist_mat.shape, 'u_dist_mat.shape与s_dist_mat.shape必须一致'
        results = []
        # np版计算绝对距离标签，参考compute_abs_deformation
        delta_dist_mat = u_dist_mat - s_dist_mat
        for idx in zip(*np.where(delta_dist_mat > self.stro_delta_inter_dist_t)):
            i, j = idx[0], idx[1]
            if i > j:
                # 记录i与其他笔画的平均距离差，用于确定问题优先级
                # 调整索引顺序，将问题主体索引放到第一位
                avg_delta_dist, avg_delta_j = np.mean(delta_dist_mat[i]), np.mean(delta_dist_mat[j])
                if avg_delta_dist < avg_delta_j:
                    idx = (j, i)
                    avg_delta_dist = avg_delta_j
                user_radian, user_dist = u_radi_mat[idx], u_dist_mat[idx]
                std_radian, std_dist = s_radi_mat[idx], s_dist_mat[idx]
                mv_radian, mv_dist = get_shift_for_revise(user_radian, user_dist, std_radian, std_dist)
                mv_direct_label = compute_direction(mv_radian)
                results.append({
                    'metric': {'delta_dist': delta_dist_mat[idx], 'avg_delta_dist': avg_delta_dist},
                    'labels': {'dist_label': 'more', 'idx': idx, 'mv_direct_label': mv_direct_label}
                })
        for idx in zip(*np.where(delta_dist_mat < -self.stro_delta_inter_dist_t)):
            i, j = idx[0], idx[1]
            if i > j:
                avg_delta_dist, avg_delta_j = np.mean(delta_dist_mat[i]), np.mean(delta_dist_mat[j])
                if avg_delta_dist < avg_delta_j:
                    idx = (j, i)
                    avg_delta_dist = avg_delta_j
                user_radian, user_dist = u_radi_mat[idx], u_dist_mat[idx]
                std_radian, std_dist = s_radi_mat[idx], s_dist_mat[idx]
                mv_radian, mv_dist = get_shift_for_revise(user_radian, user_dist, std_radian, std_dist)
                mv_direct_label = compute_direction(mv_radian)
                results.append({
                    'metric': {'delta_dist': delta_dist_mat[idx], 'avg_delta_dist': avg_delta_dist},
                    'labels': {'dist_label': 'less', 'idx': idx, 'mv_direct_label': mv_direct_label}
                })
        for idx in zip(*np.where(
                (-self.stro_delta_inter_dist_t <= delta_dist_mat) & (delta_dist_mat <= self.stro_delta_inter_dist_t))):
            i, j = idx[0], idx[1]
            if i > j:
                avg_delta_dist, avg_delta_j = np.mean(delta_dist_mat[i]), np.mean(delta_dist_mat[j])
                if avg_delta_dist < avg_delta_j:
                    idx = (j, i)
                    avg_delta_dist = avg_delta_j
                user_radian, user_dist = u_radi_mat[idx], u_dist_mat[idx]
                std_radian, std_dist = s_radi_mat[idx], s_dist_mat[idx]
                mv_radian, mv_dist = get_shift_for_revise(user_radian, user_dist, std_radian, std_dist)
                mv_direct_label = compute_direction(mv_radian)
                results.append({
                    'metric': {'delta_dist': delta_dist_mat[idx], 'avg_delta_dist': avg_delta_dist},
                    'labels': {'dist_label': None, 'idx': idx, 'mv_direct_label': mv_direct_label}
                })
        # 对于一个主体，只保留最大差异的项
        remain = {}
        for i, result in enumerate(results):
            idx = result['labels']['idx'][0]
            delta = abs(result['metric']['delta_dist'])
            if idx in remain:
                i_saved = remain[idx]
                delta_saved = abs(results[i_saved]['metric']['delta_dist'])
                if delta > delta_saved:
                    remain[idx] = i
            else:
                remain[idx] = i
        results = [results[v] for _, v in remain.items()]
        return results

    def _eval_segs_curvature(self, user_curvs, std_curvs, u_segs_ratio, user_stro_length, seg_curv_tolerance_coef,
                             user_idx) -> list:
        results = []
        if len(user_curvs) != len(std_curvs):
            return results

        for idx, curv_pair in enumerate(zip(user_curvs, std_curvs)):
            if idx >= len(seg_curv_tolerance_coef):
                multi_ratio = 0
            else:
                multi_ratio = seg_curv_tolerance_coef[idx]
            frag_length = user_stro_length * u_segs_ratio[idx]
            user_curv, std_curv = map(np.array, curv_pair)
            delta_curv, curv_label = \
                compute_bend(user_curv, std_curv, frag_length, multi_ratio, self.curv_fit_t, self.curv_status_t)
            results.append({'metric': {'delta_curv': float(delta_curv)},
                            'labels': {'idx': idx + user_idx,  # 用户书写时的笔段索引
                                       'curv_label': curv_label}
                            })
        return results

    def _eval_segs_radian(self, user_radians, std_radians, user_idx) -> list:
        """ 评价笔段弧度
            处理笔划中所有笔段，当笔段数与标准不一致时，返回空列表
            输入：
                user_radians: 待测笔段弧度列表
                std_radians: 标准笔段弧度列表
                user_ratios: 待测笔段长度比例，此处与结果打包，便于衡量重要程度
            返回：
                results: 笔段弧度评测结果列表（为空时表示笔划书写错误）
                    每一项包含idx、rotation_label、included_radian、frag_ratio
                    idx: 笔段索引
                    rotation_label: 是否旋转
                    included_radian: 向标准弧度修正所需旋转的弧度
                    frag_ratio: 笔段长度占该笔划长度的比例
        """
        results = []
        if len(user_radians) != len(std_radians):
            return results

        for idx, (user_radian, std_radian) in enumerate(zip(user_radians, std_radians)):
            rotation_label, included_radian = compute_frag_rotation(user_radian, std_radian, self.stro_radian_t)
            results.append({'metric': {'included_radian': float(included_radian)},  # 笔段旋转弧度
                            'labels': {'idx': idx + user_idx,  # 用户书写时的笔段索引
                                       'rotation_label': rotation_label}  # 笔段旋转标签
                            })
        return results

    def _eval_segs_ratio(self, user_ratios, std_ratios, user_idx) -> list:
        """ 评价笔段长度
            此处评价长度占比，用于衡量笔划结构
            输入：
                user_ratios: 待测笔段长度比例
                std_ratios: 目标笔段长度比例
            返回：
                results: 结果字典，为空时表示笔划书写错误，
                    每一项包含idx、ratio_label、delta_ratio、ratio
                    idx: 笔段索引
                    ratio_label: 笔段长度比例是否正确
                    delta_ratio: 长度比例差异
                    ratio: 长度比例值
        """
        results = []
        if len(user_ratios) != len(std_ratios):
            return results
        for idx, (user_frag_ratio, std_frag_ratio) in enumerate(zip(user_ratios, std_ratios)):
            label, delta = compute_deformation(user_frag_ratio, std_frag_ratio, self.seg_delta_len_t)
            results.append({'metric': {'delta_ratio': float(delta),
                                       'ratio': float(user_frag_ratio)},
                            'labels': {'idx': idx + user_idx,  # 用户书写时的笔段索引
                                       'ratio_label': label}
                            })
        return results

    @staticmethod
    def get_rect_centroid(rect):
        x, y, w, h = rect
        centroid = np.array([y + h / 2, x + w / 2])
        return centroid

    @staticmethod
    def get_rect_area(rect):
        x, y, w, h = rect
        area = w * h
        return area


def compute_direction(radian, direct_range=DIRECT_RANGE):
    assert 0 <= radian <= 2
    for dr in direct_range:
        label, upper = dr
        if 0 <= radian <= upper:
            return label
    return None


def compute_abs_deformation(user_v, std_v, thresh=0.1):
    assert 0 <= thresh <= 1
    assert user_v >= 0 and std_v >= 0
    delta = user_v - std_v
    label = triple_label(delta, thresh)
    return label, delta


def compute_deformation(user_v, std_v, thresh=0.1, bias=1e-7):
    """ 判断形变程度，即差值与较小值的比值
        输入：
            user_v: 带判断值
            std_v: 标准值
            ratio_thresh: 变化比例阈值
            bias: 较小值偏置
        返回：
            label: more超过，less低于，None相近
            delta_v_norm: 差异
    """
    assert 0 <= thresh <= 1
    assert user_v >= 0 and std_v >= 0
    delta = (user_v - std_v) / (min(user_v, std_v) + bias)
    label = triple_label(delta, thresh)
    return label, delta


def triple_label(value, thresh):
    if value > thresh:
        return 'more'
    elif value < -thresh:
        return 'less'
    else:
        return None


def compute_overlap(user_convexhull, std_convexhull, thresh):
    if len(user_convexhull) == 0 or len(std_convexhull) == 0:
        delta_overlap = 0.
    else:
        overlap = get_convex_overlap_ratio(user_convexhull, std_convexhull)
        delta_overlap = 1 - overlap
    overlap_label = False if delta_overlap < thresh else True
    return overlap_label, delta_overlap


def compute_movement(m, b, ratio_thresh, bias=1e-7):
    assert 0 <= ratio_thresh <= 1
    assert b >= 0 and m >= 0
    delta = m / (b + bias)
    if delta > ratio_thresh:
        return True, delta
    else:
        return False, delta


def compute_rotation(user_radian: float, std_radian: float, radian_thresh: float):
    """ 判断旋转
        输入：
            user_radian:
            std_radian:
        返回：
            rotation_label: anti-clockwise向逆时针偏移，clockwise向顺时针
            include_radian: 待测弧度到标准弧度所需要旋转的弧度大小
    """
    included_radian = get_delta_radian(std_radian, user_radian)
    if abs(included_radian) > radian_thresh:
        if included_radian > 0:
            rotation_label = 'anti_clockwise'
        else:
            rotation_label = 'clockwise'
    else:
        rotation_label = None
    return rotation_label, included_radian


def compute_bend(user_curv, std_curv, frag_length, seg_multi=1.0,
                 curv_fit_t: float = 0.2, curv_status_t: float = 0.01):
    # TODO: seg_multi是什么，从何得到？
    """ 判断弯曲情况
        弯曲度一致性：user与std的弯曲度按位相减，对每一位取绝对值后求平均，若结果小于阈值则一致；反之相反
        弯曲度方向一致性：若user与std的弯曲度按位相加后的和大于等于相减后的和，则方向一致；反之相反
        弯曲度状态：user与std的弯曲度取标准差后相减，若高于小于阈值表示过弯；小于阈值表示过直；绝对值小于阈值表示正常
        输入：
            user_curv: user弯曲度
            std_curv: std弯曲度
            curv_fit_t: 弯曲度一致性阈值
            curv_status_t: 弯曲状态阈值
        返回：
            delta_curv: 弯曲度差异
            curv_fit_label: 弯曲度一致性标签(True/False)
            curv_direct_label: 弯曲度方向一致性标签(True/False)
            curv_status_label: 弯曲度状态:过于弯曲、过于笔直、锯齿('more'/'less'/None)
    """
    # user_curv = norm_curvature(user_curv)
    # std_curv = norm_curvature(std_curv)
    diff_std = np.std(user_curv) - np.std(std_curv)
    delta_curv_diff = np.sum(np.abs(user_curv - std_curv))
    delta_curv_undiff = np.sum(np.abs(user_curv + std_curv))
    delta_curv_self = np.sum(np.abs(user_curv))
    # TODO: 为什么取最小值
    curv_result = min(delta_curv_diff, delta_curv_undiff, delta_curv_self)
    curv_result *= seg_multi
    curv_result = curv_result * min(frag_length, 0.5)
    curv_fit_label = True if np.mean(curv_result) < curv_fit_t else False
    # curv_direct_label = True if accum_curv >= delta_curv else False
    curv_status_label = triple_label(diff_std, curv_status_t)

    if curv_fit_label is True:
        curv_label = None
    else:
        if curv_status_label is None:
            curv_label = 'shake'
        elif curv_status_label == 'more':
            curv_label = 'more'
        elif curv_status_label == 'less':
            curv_label = 'less'
        else:
            curv_label = None
    return curv_result, curv_label


def compute_frag_rotation(user_radian: float, std_radian: float, radian_thresh: float = STROKE_RADIAN_T,
                          mis_direct_radian_t: float = STROKE_MIS_DIRECT_RADIAN_T):
    """ 获取笔段角度平竖斜标签
    输入:
        user_radian (float): 标准弧度 (范围：0~2 -> [0-2π])
        std_radian (float): 手写笔段弧度 (范围：0~2 -> [0-2π])
        include_radian (float): 弧度夹角 (范围：0~2 -> [0-2π])
    返回:
        tilt_label (str): 角度平竖斜标签
    """
    assert 0 <= user_radian <= 2
    assert 0 <= std_radian <= 2
    included_radian = get_delta_radian(std_radian, user_radian)
    if abs(included_radian) >= mis_direct_radian_t:  # 方向错误
        label = 'mis_direct'
    elif abs(included_radian) >= radian_thresh:
        user_direct, user_type, user_diff = _compute_frag_direction(user_radian)
        std_direct, std_type, std_diff = _compute_frag_direction(std_radian)
        # 当user和std属于相同方向，且std误差大于user，则过于与方向一致
        if abs(std_diff) > abs(user_diff) and (user_direct == std_direct):
            label = STROKE_DIRECT_LABEL[std_type]
        # 与方向不够一致
        else:
            label = 'no_' + STROKE_DIRECT_LABEL[std_type]
    else:
        label = None
    return label, included_radian


def _compute_frag_direction(radian: float):
    frag_direct = round(radian / 0.25)
    frag_direct_diff = radian - frag_direct * 0.25
    frag_direct_type = frag_direct % 4
    return frag_direct, frag_direct_type, frag_direct_diff


def select_position_label(dist_label, direct_label):
    if dist_label:
        return direct_label
    else:
        return None


def select_shape_label(h_label, w_label, area_label, ar_label, delta_h, delta_w):
    delta_h, delta_w = abs(delta_h), abs(delta_w)
    if h_label == w_label == area_label == 'more':
        return 'area_more'
    elif h_label == w_label == area_label == 'less':
        return 'area_less'
    elif h_label == w_label == 'more':
        return 'w_more' if ar_label == 'more' else 'h_more'
    elif h_label == w_label == 'less':
        return 'w_less' if ar_label == 'less' else 'h_less'
    elif h_label is None and w_label == 'more':
        return 'w_more'
    elif h_label is None and w_label == 'less':
        return 'w_less'
    elif w_label is None and h_label == 'more':
        return 'h_more'
    elif w_label is None and h_label == 'less':
        return 'h_less'
    elif h_label == 'more' and w_label == 'less':
        return 'h_more' if delta_h > delta_w else 'w_less'
    elif h_label == 'less' and w_label == 'more':
        return 'h_less' if delta_h >= delta_w else 'w_more'
    else:
        return None


def select_shape_relation_label():
    pass


def get_rect_shape(std_rect):
    std_w, std_h = std_rect[-2:]
    std_area = std_w * std_h
    return std_h, std_w, std_area
