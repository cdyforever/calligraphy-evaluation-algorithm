
from calligraphy_evaluation.functions.preprocess import Evaluation, EvalMeta
from calligraphy_evaluation.functions.eval.param import \
    PEAK_INCLINE_FACTOR, PEAK_FLATTEN_FACTOR, STROKE_REL_FACTOR, OVERLAP_FACTOR, INTER_STRO_DIST_FACTOR, STROKE_ORD_FACTOR, \
    ENSEMBLE_STATIS, COMPONENTS_STATIS, STRUCT_ADJ_STATIS, STRUCT_EC_STATIS, STROKES_STATIS, SEGMENTS_STATIS, \
    SHAPE_H_COEF, SHAPE_W_COEF, SHAPE_AREA_COEF, SHAPE_COEF, DIS_COEF, OVERLAP_COEF, INTER_STROKES_COEF, SEG_LEN_COEF, SEG_CURV_COEF, SEG_RADIAN_COEF, \
    STROKE_LEN_COEF, STROKE_TREND_COEF, STROKE_MV_COEF, STROKE_TIP_DISCOUNT_COEF, \
    COMP_RElATION_COEF, COMP_CONTOUR_COEF, STROKE_REL_COEF, ENSEMBLE_COEF, STRUCTURE_COEF, STROKE_COEF, STROKE_NUM_COEF, STROKE_ORDER_COEF, \
    DEFECT_DIM_FACTOR, DEFECT_OBJ_FACTOR, DEFECT_STR_FACTOR, DEFECT_REL_FACTOR, DEFECT_SEG_FACTOR, DEFECT_ITS_FACTOR, \
    BASE_STR, BASE_OBJ, BASE_SEG, BASE_DIM, BASE_REL, BASE_ITS
from calligraphy_evaluation.functions.label import ADJ_STRUCT, EC_STRUCT
from calligraphy_evaluation.functions.eval.utils import delta_to_nd_grade, delta_to_grade, gather_to_score, \
    get_effect_weights

from collections import OrderedDict
import numpy as np


class _ScoreBase(object):

    def __init__(self, idx=None):
        # 分数转换参数
        self.ensemble_statis = ENSEMBLE_STATIS
        self.components_statis = COMPONENTS_STATIS
        self.struct_adj_statis = STRUCT_ADJ_STATIS
        self.struct_ec_statis = STRUCT_EC_STATIS
        self.strokes_statis = STROKES_STATIS
        self.segments_statis = SEGMENTS_STATIS
        self.stroke_rel_factor = STROKE_REL_FACTOR
        self.overlap_factor = OVERLAP_FACTOR
        self.inter_stro_dist_factor = INTER_STRO_DIST_FACTOR
        self.stroke_ord_factor = STROKE_ORD_FACTOR
        self.p_incline = PEAK_INCLINE_FACTOR
        self.p_flatten = PEAK_FLATTEN_FACTOR
        # 占格
        self.shape_h_coef = SHAPE_H_COEF
        self.shape_w_coef = SHAPE_W_COEF
        self.shape_area_coef = SHAPE_AREA_COEF
        self.shape_coef = SHAPE_COEF
        self.dist_coef = DIS_COEF
        # 结构
        self.comp_relation_coef = COMP_RElATION_COEF
        self.comp_contour_coef = COMP_CONTOUR_COEF
        self.stroke_rel_coef = STROKE_REL_COEF
        self.overlap_coef = OVERLAP_COEF
        self.inter_stro_coef = INTER_STROKES_COEF
        # 笔划
        self.seg_len_coef = SEG_LEN_COEF
        self.seg_curv_coef = SEG_CURV_COEF
        self.seg_radian_coef = SEG_RADIAN_COEF
        self.stroke_len_coef = STROKE_LEN_COEF
        self.stroke_trend_coef = STROKE_TREND_COEF
        self.stroke_mv_coef = STROKE_MV_COEF
        self.stroke_tip_discount_coef = STROKE_TIP_DISCOUNT_COEF
        # 汇总
        self.ensemble_coef = ENSEMBLE_COEF
        self.structure_coef = STRUCTURE_COEF
        self.stroke_coef = STROKE_COEF
        self.stroke_order_coef = STROKE_ORDER_COEF
        self.stroke_num_coef = STROKE_NUM_COEF
        # 缺陷影响系数，使评分非线性
        self.defect_dim_factor = DEFECT_DIM_FACTOR
        self.defect_seg_factor = DEFECT_SEG_FACTOR
        # 平均系数
        self.base_dim = BASE_DIM
        self.base_seg = BASE_SEG

        self.score = None
        self._idx = idx

    def __call__(self):
        return round(self.score, 3)

    @property
    def idx(self):
        return self._idx


class _ComposedScoreBase(_ScoreBase):

    def __init__(self, scores: list, factor: float, base: float, coefs: list = None):
        super(_ComposedScoreBase, self).__init__()
        if len(scores) > 0:
            self.items_score = scores
            self.grades = [score() for score in scores]
            self.weights = get_effect_weights(grades=self.grades, coefs=coefs, factor=factor, base=base)
            self.score = gather_to_score(grades=self.grades, weights=self.weights)
        else:
            self.items_score = []
            self.grades = []
            self.weights = []
            self.score = None

    @property
    def details(self):
        details = OrderedDict()
        for idx, (grade, weight) in enumerate(zip(self.grades, self.weights)):
            details[idx] = (grade, weight)
        return details

    @property
    def sub_scores(self):
        scores = OrderedDict()
        for idx, score in enumerate(self.items_score):
            scores[idx] = score
        return scores


class _ContourScore(_ScoreBase):

    def __init__(self, delta_h: float, delta_w: float, delta_area: float, delta_overlap: float = None, distance: float = None,
                 idx=None):
        super(_ContourScore, self).__init__(idx=idx)
        # 默认使用整体轮廓统计量
        self.statis = self.ensemble_statis
        self.keys = []
        self.grades = {}
        self.weights = {}
        self.coefs = {}

        self.keys.append('shape')
        self.coefs['shape'] = self.shape_coef
        self.grades['shape'] = self._grade_contour_shape(delta_h, delta_w, delta_area)
        if distance is not None:
            self.keys.append('dist')
            self.coefs['dist'] = self.dist_coef
            self.grades['dist'] = self._grade_contour_distance(distance)
        if delta_overlap is not None:
            self.keys.append('overlap')
            self.coefs['overlap'] = self.overlap_coef
            self.grades['overlap'] = self._grade_contour_overlap(delta_overlap)
        weights = get_effect_weights(grades=[self.grades[k] for k in self.keys],
                                     coefs=[self.coefs[k] for k in self.keys],
                                     factor=self.defect_dim_factor,
                                     base=self.base_dim)
        self.weights = {self.keys[i]: w for i, w in enumerate(weights)}
        self.score = gather_to_score(grades=[self.grades[k] for k in self.keys],
                                     weights=[self.weights[k] for k in self.keys])

    def _grade_contour_shape(self, delta_h, delta_w, delta_area):
        h_grade = delta_to_nd_grade(delta_h, self.statis['delta_h'], self.p_incline, self.p_flatten)
        w_grade = delta_to_nd_grade(delta_w, self.statis['delta_w'], self.p_incline, self.p_flatten)
        area_grade = delta_to_nd_grade(delta_area, self.statis['delta_area'], self.p_incline, self.p_flatten)
        grades = [h_grade, w_grade, area_grade]
        coefs = [self.shape_h_coef, self.shape_w_coef, self.shape_area_coef]
        weights = get_effect_weights(grades=grades, coefs=coefs, factor=self.defect_dim_factor, base=self.base_dim)
        shape_grade = gather_to_score(grades=grades, weights=weights)
        return shape_grade

    def _grade_contour_distance(self, distance):
        return delta_to_nd_grade(distance, self.statis['distance'], self.p_incline, self.p_flatten)

    def _grade_contour_overlap(self, delta_overlap):
        return delta_to_grade(delta_overlap, self.overlap_factor['max_delta'], self.overlap_factor['factor'])

    @property
    def details(self):
        return {k: (self.grades[k], self.weights[k]) for k in self.keys}


class EnsembleContourScore(_ContourScore):

    def __init__(self, delta_h: float, delta_w: float, delta_area: float, delta_overlap: float = None, distance: float = None):
        super(EnsembleContourScore, self).__init__(
            delta_h, delta_w, delta_area, delta_overlap, distance=distance)
        self.statis = self.ensemble_statis


class SingleComponentContourScore(_ContourScore):

    def __init__(self, delta_h: float, delta_w: float, delta_area: float, delta_overlap: float = None, distance: float = None, idx=None):
        super(SingleComponentContourScore, self).__init__(
            delta_h, delta_w, delta_area, delta_overlap, distance=distance, idx=idx)
        self.statis = self.components_statis


class ComponentContourScore(_ComposedScoreBase):

    def __init__(self, scores: list):
        self.defect_obj_factor = DEFECT_OBJ_FACTOR
        self.base_obj = BASE_OBJ
        super(ComponentContourScore, self).__init__(scores=scores,
                                                    factor=self.defect_obj_factor,
                                                    base=self.base_obj)


class _StructRelationScore(_ScoreBase):

    def __init__(self, idx, delta_mv: float):
        super(_StructRelationScore, self).__init__(idx=idx)
        self.statis = self.struct_adj_statis
        self.score = self._grade_struct_delta_mv(delta_mv)
        self.weight = 1

    def _grade_struct_delta_mv(self, delta_mv):
        return delta_to_nd_grade(delta_mv, self.statis['delta_mv'], self.p_incline, self.p_flatten)

    @property
    def details(self):
        return {
            'mv': (self.score, self.weight),
        }


class ADJCompRelationScore(_StructRelationScore):

    def __init__(self, delta_mv: float, idx=None):
        super(ADJCompRelationScore, self).__init__(idx, delta_mv)
        self.statis = self.struct_adj_statis


class ECCompRelationScore(_StructRelationScore):

    def __init__(self, delta_mv: float, idx=None):
        super(ECCompRelationScore, self).__init__(idx, delta_mv)
        self.statis = self.struct_ec_statis


class ComponentRelationScore(_ComposedScoreBase):

    def __init__(self, scores: list):
        self.defect_rel_factor = DEFECT_REL_FACTOR
        self.base_rel = BASE_REL
        super(ComponentRelationScore, self).__init__(scores=scores,
                                                     factor=self.defect_rel_factor,
                                                     base=self.base_rel)


class StructureOverLapScore(_ScoreBase):

    def __init__(self, delta_overlap: float, idx=None):
        super(StructureOverLapScore, self).__init__(idx=idx)

        self.score = self._grade_structure_overlap(delta_overlap)
        self.weight = 1

    def _grade_structure_overlap(self, delta_overlap):
        return delta_to_grade(delta_overlap, self.overlap_factor['max_delta'], self.overlap_factor['factor'])

    @property
    def details(self):
        return {
            'overlap': (self.score, self.weight),
        }


class StrokeRelationScore(_ScoreBase):

    def __init__(self, delta_rel: float):
        super(StrokeRelationScore, self).__init__()
        self.grade = self._grade_stroke_relation_delta_rel(delta_rel)
        self.score = self.grade

    def _grade_stroke_relation_delta_rel(self, delta_rel):
        return delta_to_grade(delta_rel, self.stroke_rel_factor['max_delta'], self.stroke_rel_factor['factor'])

    def details(self):
        return {'stroke_rel': (self.grade, 1)}


class SingleInterStrokesScore(_ScoreBase):

    def __init__(self, delta_dist, idx):
        super(SingleInterStrokesScore, self).__init__(idx=idx)
        self.score = self._grade_delta_dist(delta_dist)
        self.weight = 1

    def _grade_delta_dist(self, delta_dist):
        return delta_to_grade(delta_dist, self.inter_stro_dist_factor['max_delta'], self.inter_stro_dist_factor['factor'])

    @property
    def details(self):
        return {
            'dist': (self.score, self.weight),
        }


class InterStrokesScore(_ComposedScoreBase):

    def __init__(self, scores: list):
        self.defect_its_factor = DEFECT_ITS_FACTOR
        self.base_its = BASE_ITS
        super(InterStrokesScore, self).__init__(scores=scores,
                                                factor=self.defect_its_factor,
                                                base=self.base_its)


class StructureScore(_ScoreBase):

    def __init__(self,
                 comp_contour_score=None,
                 comp_relation_score=None,
                 stro_relation_score=None,
                 overlap_score=None,
                 inter_strokes_score=None):
        super(StructureScore, self).__init__()
        self.score_obj = {
            'comp_contour': comp_contour_score,
            'comp_relation': comp_relation_score,
            'stro_relation': stro_relation_score,
            'overlap': overlap_score,
            'inter_strokes': inter_strokes_score,
        }
        self.coef = {
            'comp_contour': self.comp_contour_coef,
            'comp_relation': self.comp_relation_coef,
            'stro_relation': self.stroke_rel_coef,
            'overlap': self.overlap_coef,
            'inter_strokes': self.inter_stro_coef,
        }
        self.keys = [k for k, v in self.score_obj.items() if v is not None]
        assert len(self.keys) > 0
        weights = get_effect_weights(grades=[self.score_obj[k]() for k in self.keys],
                                     coefs=[self.coef[k] for k in self.keys],
                                     factor=self.defect_dim_factor,
                                     base=self.base_dim)
        self.weights = {'comp_contour': None, 'comp_relation': None, 'stro_relation': None, 'overlap': None,
                        'inter_strokes': None}
        for i, weight in enumerate(weights):
            self.weights[self.keys[i]] = weight
        self.score = gather_to_score(grades=[self.score_obj[k]() for k in self.keys],
                                     weights=[self.weights[k] for k in self.keys])

    @property
    def details(self):
        return {k: (self.score_obj[k](), self.weights[k]) for k in self.keys}

    @property
    def sub_scores(self):
        return {k: self.score_obj[k] for k in self.keys}


class SingleSegmentScore(_ScoreBase):

    def __init__(self, idx, delta_ratio: float, delta_curv: float, included_radian: float):
        super(SingleSegmentScore, self).__init__(idx=idx)
        self.length_grade = self._grade_seg_delta_ratio(delta_ratio)
        self.curv_grade = self._grade_seg_delta_curv(delta_curv)
        self.radian_grade = self._grade_seg_delta_radian(included_radian)
        self.length_weight, self.curv_weight, self.radian_weight = \
            get_effect_weights(grades=[self.length_grade, self.curv_grade, self.radian_grade],
                               coefs=[self.seg_len_coef, self.seg_curv_coef, self.seg_radian_coef],
                               factor=self.defect_dim_factor,
                               base=self.base_dim)
        self.score = gather_to_score(grades=[self.length_grade, self.curv_grade, self.radian_grade],
                                     weights=[self.length_weight, self.curv_weight, self.radian_weight])

    def _grade_seg_delta_ratio(self, delta_ratio):
        return delta_to_nd_grade(delta_ratio, self.segments_statis['delta_ratio'], self.p_incline, self.p_flatten)

    def _grade_seg_delta_curv(self, delta_curv):
        return delta_to_nd_grade(delta_curv, self.segments_statis['delta_curv'], self.p_incline, self.p_flatten)

    def _grade_seg_delta_radian(self, included_radian):
        return delta_to_nd_grade(included_radian, self.segments_statis['included_radian'], self.p_incline,
                                 self.p_flatten)

    @property
    def details(self):
        return {
            'length': (self.length_grade, self.length_weight),
            'curv': (self.curv_grade, self.curv_weight),
            'radian': (self.radian_grade, self.radian_weight)
        }


class SingleStrokeScore(_ScoreBase):

    def __init__(self, idx,
                 delta_len: float,  # 长度差异
                 std_len: float,  # 笔画标准长度
                 tip_labels: tuple,  # 起笔落笔多余或缺失
                 segments_score: list  # 笔段分数
                 ):
        super(SingleStrokeScore, self).__init__(idx=idx)
        self.tip_labels = tip_labels
        self.std_len = std_len
        self.items_score = segments_score
        self.length_grade = self._grade_stroke_delta_len(delta_len)
        # 当笔段数为0时，表示笔划书写错误
        if len(segments_score) > 0:
            self.trend_grade = self._gather_scores()
        else:
            self.trend_grade = 0
        self.length_weight, self.trend_weight = \
            get_effect_weights(grades=[self.length_grade, self.trend_grade],
                               coefs=[self.stroke_len_coef, self.stroke_trend_coef],
                               factor=self.defect_dim_factor,
                               base=self.base_dim)
        self.score = gather_to_score(grades=[self.length_grade, self.trend_grade],
                                     weights=[self.length_weight, self.trend_weight])
        self.score = self._adjust_score_by_tip(self.score, self.tip_labels)

    def _grade_stroke_delta_len(self, delta_len):
        return delta_to_nd_grade(delta_len, self.strokes_statis['delta_len'], self.p_incline, self.p_flatten)

    def _gather_scores(self):
        if len(self.items_score) > 1:
            grades = [score() for score in self.items_score]
            weights = get_effect_weights(grades=grades,
                                         factor=self.defect_seg_factor,
                                         base=self.base_seg)
            grade = gather_to_score(grades=grades, weights=weights)
        else:  # 当只有一段时，用该段弧度表示笔划走势分数
            grade = self.items_score[0].details['radian'][0]
        return grade

    def _adjust_score_by_tip(self, score, tip_labels):
        head_label, rear_label = tip_labels
        if head_label is not None:
            score *= (1 - self.stroke_tip_discount_coef)
        if rear_label is not None:
            score *= (1 - self.stroke_tip_discount_coef)
        return score

    @property
    def details(self):
        return {
            'length': (self.length_grade, self.length_weight),
            'trend': (self.trend_grade, self.trend_weight),
        }

    @property
    def sub_scores(self):
        return {idx: score for idx, score in enumerate(self.items_score)}

    @property
    def tips(self):
        return self.tip_labels


class StrokeScore(_ComposedScoreBase):

    def __init__(self, scores: list):
        self.defect_str_factor = DEFECT_STR_FACTOR
        self.base_str = BASE_STR
        self.coefs = [score.std_len for score in scores]
        super(StrokeScore, self).__init__(scores=scores,
                                          factor=self.defect_str_factor,
                                          coefs=self.coefs,
                                          base=self.base_str)


class StrokeOrderScore(_ScoreBase):

    def __init__(self, delta_order: float):
        super(StrokeOrderScore, self).__init__()
        self.score = self._grade_delta_order(delta_order)
        self.weight = 1

    def _grade_delta_order(self, delta_order):
        return delta_to_grade(delta_order, self.stroke_ord_factor['max_delta'], self.stroke_ord_factor['factor'])

    @property
    def details(self):
        return {
            'order': (self.score, self.weight),
        }


class StrokeNumScore(_ScoreBase):

    def __init__(self):
        super(StrokeNumScore, self).__init__()
        self.score = 1.
        self.weight = 1.

    @property
    def details(self):
        return {
            'stroke_num': (self.score, self.weight),
        }


# TODO 添加笔顺和笔画数分数
class FinialScore(_ScoreBase):

    def __init__(self,
                 ensemble_score: _ScoreBase,
                 structure_score: _ScoreBase,
                 stroke_score: _ScoreBase,
                 stroke_order_score: _ScoreBase,
                 stroke_num_score: _ScoreBase):
        """ 输入 """
        super(FinialScore, self).__init__()
        self.score_obj = {
            'ensemble': ensemble_score,
            'structure': structure_score,
            'stroke': stroke_score,
            'stroke_order': stroke_order_score,
            'stroke_num': stroke_num_score,
        }
        self.coef = {
            'ensemble': self.ensemble_coef,
            'structure': self.structure_coef,
            'stroke': self.stroke_coef,
            'stroke_order': self.stroke_order_coef,
            'stroke_num': self.stroke_num_coef,
        }
        self.weights = self.coef
        self.keys = [k for k, v in self.score_obj.items() if v is not None]
        self.score = gather_to_score(grades=[self.score_obj[k]() for k in self.keys],
                                     weights=[self.weights[k] for k in self.keys])

    @property
    def details(self):
        return {k: (self.score_obj[k](), self.weights[k]) for k in self.keys}

    @property
    def sub_scores(self):
        return {k: self.score_obj[k] for k in self.keys}


class Rater(object):

    def __init__(self):
        self.rate_details = RaterDetails()
        self.STAR_INTERVAL = [1, 0.9, 0.85, 0.80, 0.70, 0.60, 0.50, 0.30]

    def __call__(self, evaluation: Evaluation, meta: EvalMeta):
        assert isinstance(evaluation, Evaluation)
        self.ensemble = evaluation.ensemble
        self.components = evaluation.component['sub']
        self.structure = evaluation.structure
        self.relations = evaluation.structure['sub']
        self.strokes = evaluation.stroke['sub']
        self.strokes_relation = evaluation.strokes_relation
        self.inter_strokes = evaluation.inter_strokes.get('sub')
        self.order = evaluation.order
        self.meta = evaluation.meta

        finial_score = self.forward()
        details = self.rate_details(finial_score)
        scores = self.unpack_finial_score(finial_score)
        return scores, details

    def forward(self):
        ensemble_score = self.grade_ensemble()
        structure_score = self.grade_structure()
        stroke_score = self.grade_stroke()
        stroke_order_score = self.grade_stroke_order()
        stroke_num_score = self.grade_stroke_num()
        return FinialScore(ensemble_score=ensemble_score,
                           structure_score=structure_score,
                           stroke_score=stroke_score,
                           stroke_order_score=stroke_order_score,
                           stroke_num_score=stroke_num_score)

    @staticmethod
    def unpack_finial_score(finial_score):
        sub_scores = finial_score.sub_scores
        ensemble_score = sub_scores.get('ensemble')
        structure_score = sub_scores.get('structure')
        stroke_score = sub_scores.get('stroke')
        stroke_order_score = sub_scores.get('stroke_order')
        stroke_num_score = sub_scores.get('stroke_num')
        return {
            'ensemble': ensemble_score(),
            'structure': structure_score() if structure_score else None,
            'stroke': stroke_score(),
            'stroke_order': stroke_order_score(),
            'stroke_num': stroke_num_score(),
            'total': finial_score()
        }

    def grade_ensemble(self):
        return self.rate_ensemble(self.ensemble)

    def grade_structure(self):
        # 无部件，或无结构关系时，返回None
        has_comp = len(self.components) >= 2
        has_stru = len(self.relations) >= 1
        has_inter_stro = len(self.strokes) > 1
        has_srel = self.strokes_relation is not None

        stro_relation_score = None
        comp_contour_score = None
        comp_relation_score = None
        inter_stro_score = None
        overlap_score = None

        if has_inter_stro:
            inter_stro_score = InterStrokesScore(
                [self.rate_inter_strokes(its) for its in self.inter_strokes])
            # 对于多笔划字，评测轮廓交并比；单笔划字面积相关分数
            overlap_score = self.rate_struct_overlap(struct=self.structure)
        if has_comp:
            comp_contour_score = ComponentContourScore(
                [self.rate_component(component) for component in self.components])
        if has_stru:
            if self.meta['structure_name'] in ADJ_STRUCT:
                comp_relation_score = ComponentRelationScore(
                    [self.rate_struct_adj(relation) for relation in self.relations])
            elif self.meta['structure_name'] in EC_STRUCT:
                comp_relation_score = ComponentRelationScore(
                    [self.rate_struct_ec(relation) for relation in self.relations])
            else:  # 当既不是相邻结构也不是包围结构时，按相邻结构处理
                comp_relation_score = ComponentRelationScore(
                    [self.rate_struct_adj(relation) for relation in self.relations])
        if has_srel:
            stro_relation_score = self.rate_stroke_rel(self.strokes_relation)

        if stro_relation_score is None and comp_contour_score is None and comp_relation_score is None and \
                inter_stro_score is None and overlap_score is None:
            return None
        return StructureScore(comp_contour_score=comp_contour_score,
                              comp_relation_score=comp_relation_score,
                              stro_relation_score=stro_relation_score,
                              overlap_score=overlap_score,
                              inter_strokes_score=inter_stro_score
                              )

    def grade_stroke(self):
        return StrokeScore(
            [self.rate_stroke(stroke) for stroke in self.strokes])

    def grade_stroke_order(self):
        return self.rate_stroke_order(self.order)

    def grade_stroke_num(self):
        return self.rate_stroke_num()

    def score_to_rank(self, score: float):
        rank = 10
        for i in range(len(self.STAR_INTERVAL) - 1):
            if self.STAR_INTERVAL[i + 1] < score <= self.STAR_INTERVAL[i]:
                return rank - i
        if rank == 0:
            return 0

    @staticmethod
    def rate_ensemble(ensemble):
        ensemble_metric = ensemble['metric']
        return EnsembleContourScore(delta_h=ensemble_metric['delta_h'],
                                    delta_w=ensemble_metric['delta_w'],
                                    delta_area=ensemble_metric['delta_area'],
                                    distance=ensemble_metric['distance'])

    @staticmethod
    def rate_component(component):
        component_metric = component['metric']
        return SingleComponentContourScore(delta_h=component_metric['delta_h'],
                                           delta_w=component_metric['delta_w'],
                                           delta_overlap=component_metric['delta_overlap'],
                                           delta_area=component_metric['delta_area'])

    @staticmethod
    def rate_stroke_rel(stroke_rel):
        strokes_rel_metric = stroke_rel['metric']
        return StrokeRelationScore(delta_rel=strokes_rel_metric['delta_rel'])

    @staticmethod
    def rate_inter_strokes(its):
        its_metric = its['metric']
        idx = its['labels']['idx'][0]
        return SingleInterStrokesScore(delta_dist=its_metric['delta_dist'], idx=idx)

    @staticmethod
    def rate_struct_adj(relation):
        relation_metric = relation['metric']
        return ADJCompRelationScore(delta_mv=relation_metric['delta_mv'])

    @staticmethod
    def rate_struct_ec(relation):
        relation_metric = relation['metric']
        return ECCompRelationScore(delta_mv=relation_metric['delta_mv'])
    
    @staticmethod
    def rate_struct_overlap(struct):
        struct_metric = struct['metric']
        return StructureOverLapScore(delta_overlap=struct_metric['delta_overlap'])

    @staticmethod
    def rate_stroke(stroke):
        stroke_metric = stroke['metric']
        stroke_labels = stroke['labels']
        segments = stroke['sub']
        segments_score = [SingleSegmentScore(idx=segment['labels']['idx'],
                                             delta_ratio=segment['metric']['delta_ratio'],
                                             delta_curv=segment['metric']['delta_curv'],
                                             included_radian=segment['metric']['included_radian'])
                          for segment in segments]
        return SingleStrokeScore(idx=stroke_labels['idx'],
                                 delta_len=stroke_metric['delta_len'],
                                 std_len=stroke_metric['std_len'],
                                 tip_labels=(stroke_labels['head_label'], stroke_labels['rear_label']),
                                 segments_score=segments_score)

    @staticmethod
    def rate_stroke_order(order):
        stroke_order_metric = order['metric']
        return StrokeOrderScore(delta_order=stroke_order_metric['delta_order'])

    @staticmethod
    def rate_stroke_num():
        return StrokeNumScore()


class RaterDetails(object):

    def __call__(self, finial_score: FinialScore):
        self.finial_details = {'key': [], 'score': [], 'weight': []}
        self.ensemble_details = {'key': [], 'score': [], 'weight': []}
        self.structure_details = {'key': [], 'score': [], 'weight': []}
        self.stroke_details = {'sub_idx': [], 'key': [], 'score': [], 'weight': []}
        ensemble_score = finial_score.sub_scores.get('ensemble')
        structure_score = finial_score.sub_scores.get('structure')
        stroke_score = finial_score.sub_scores.get('stroke')
        self._add_finial_detail(finial_score)
        self._add_ensemble_details(ensemble_score)
        if structure_score:
            self._add_structure_details(structure_score)
        self._add_stroke_details(stroke_score)
        return {
            'finial_details': self.finial_details,
            'ensemble_details': self.ensemble_details,
            'structure_details': self.structure_details,
            'stroke_details': self.stroke_details
        }

    def _add_finial_detail(self, finial_score):
        assert isinstance(finial_score, FinialScore)
        self._add_details(self.finial_details, score=finial_score)

    def _add_ensemble_details(self, ensemble_score):
        assert isinstance(ensemble_score, _ContourScore)
        self._add_details(self.ensemble_details, score=ensemble_score)

    def _add_structure_details(self, structure_score):
        assert isinstance(structure_score, StructureScore)
        self._add_details(self.structure_details, score=structure_score)

    def _add_stroke_details(self, stroke_score):
        assert isinstance(stroke_score, StrokeScore)
        for _, sub_score in stroke_score.sub_scores.items():
            self._add_details(self.stroke_details, score=sub_score)

    def _add_details(self, details_dict, score):
        idx = score.idx
        for key in score.details.keys():
            detail_item = score.details[key]
            if detail_item:
                self._push(details_dict, detail_item=detail_item, key=key, sub_idx=idx)
        self._push(details_dict, detail_item=score(), key='total', sub_idx=idx)

    @staticmethod
    def _push(details_dict, detail_item, key, sub_idx=None):
        if isinstance(detail_item, tuple):
            details_dict['key'].append(key)
            details_dict['score'].append(detail_item[0])
            details_dict['weight'].append(detail_item[1])
        else:
            details_dict['key'].append(key)
            details_dict['score'].append(detail_item)
            details_dict['weight'].append(0)
        if 'sub_idx' in details_dict.keys():
            details_dict['sub_idx'].append(sub_idx)
