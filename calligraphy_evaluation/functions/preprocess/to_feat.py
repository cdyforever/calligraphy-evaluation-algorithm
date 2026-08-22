""" 获取汉字书写数据特征


"""
from calligraphy_evaluation.functions.preprocess import EvalFeature, WritingData, StdCharWritingData
from calligraphy_evaluation.functions.algorithm import \
    GetStrokesRelation, GetCharFeature, GetPartFeature, GetStrokeFeature, GetStrokeCurvature
from calligraphy_evaluation.functions.algorithm.geom_feat.get_derivative_feat import get_wd_convexhull


class ComputeEvalFeature(object):

    def __init__(self):
        self.get_char_feature = GetCharFeature()
        self.get_part_feature = GetPartFeature()
        self.get_stroke_feature = GetStrokeFeature()
        self.get_strokes_relation = GetStrokesRelation()

    def __call__(self, wd: WritingData, components=None, stro_seq=None):
        """ 计算书写数据特征
            输入：
                wd: 书写数据
                components: 部件包含的笔画索引
                strokes_seq: 笔画索引按正确笔顺排序序列
                strokes_corner: 笔画拐点在轨迹中的索引
            返回：
                feat: EvalFeature对象，包含该书写的所有特征
        """
        if stro_seq is None:
            stro_seq = [idx for idx in range(len(wd.strokes))]
        if components is None:
            components = [list(range(len(wd.strokes)))]
        stros_relation = self.get_strokes_relation(wd)
        char_feat = self.get_char_feature(wd)
        comps_feat = self.get_part_feature(cchar_wd=wd, components=components, strokes_seq=stro_seq)
        stros_feat = self.get_stroke_feature(cchar_wd=wd, stro_seq=stro_seq)
        feat_data = {
            'char_feat': char_feat,
            'comps_feat': comps_feat,
            'strokes_feat': stros_feat,
            'strokes_seq': stro_seq,
            'strokes_relation': stros_relation
        }
        feature = wrap_to_eval_feat(**feat_data)
        self.update_derivative_features(wd, feature, components)
        return feature

    def update_derivative_features(self, wd: WritingData, feat: EvalFeature, components: list):
        """ 更新派生特征，需要依赖基础特征以计算 """
        self._update_convex_hull(wd, feat, components)

    @staticmethod
    def _update_convex_hull(wd, feat: EvalFeature, components: list):
        stros_feat = feat.strokes_feat
        feat.cchar_feat.convexhull = get_wd_convexhull(wd, stros_feat)[0]
        for i, convexhull in enumerate(get_wd_convexhull(wd, stros_feat, components)):
            feat.components_feat[i].convexhull = convexhull


class UpdateStdFeature(ComputeEvalFeature):
    """ 补充标准字缺失特征 """

    def __init__(self):
        super().__init__()
        self.get_stroke_curvature = GetStrokeCurvature()

    def update_missing_features(self, wd: StdCharWritingData):
        feat = wd.feature
        components = wd.components
        self._update_convex_hull(wd, feat, components)
        self._update_stroke_curvature(wd, feat)

    def _update_stroke_curvature(self, wd, feat: EvalFeature):
        for swd, sfeat in zip(wd.strokes, feat.strokes_feat):
            corner = sfeat.corners
            sfeat.curvature = self.get_stroke_curvature(swd, corner)


def db_to_eval_feat(stros_seq, char_rect, char_focus,
                    components, components_rect, components_focus,
                    stros_len, stros_focus, stros_corners, stros_vertices,
                    stros_seg_ratios, stros_seg_radians, stros_seg_curvs, stros_relation,
                    char_convexhull, components_convexhull,
                    ):
    char_feat = {'focus': char_focus, 'box': char_rect, 'convexhull': char_convexhull}
    comps_feat = []
    for i in range(len(components)):
        comp_sidx = components[i]
        comp_rect = components_rect[i]
        comp_focus = components_focus[i]
        # TODO: 旧版字库为保存该特征，更新后可删除
        comp_convexhull = components_convexhull[i] if components_convexhull else None
        comps_feat.append(
            {'strokes_idx': comp_sidx, 'focus': comp_focus, 'box': comp_rect, 'convexhull': comp_convexhull})
    stros_feat = []
    for i in range(len(stros_seq)):
        idx = stros_seq[i]
        length = stros_len[i]
        focus = stros_focus[i]
        corners = stros_corners[i]
        # TODO: 旧版字库为保存该特征，更新后可删除
        vertices = stros_vertices[i] if stros_vertices else None
        seg_ratios = stros_seg_ratios[i]
        seg_radians = stros_seg_radians[i]
        seg_curvs = stros_seg_curvs[i]
        stros_feat.append(
            {'stroke_idx': idx, 'length': length, 'focus': focus, 'radians': seg_radians,
             'len_ratio': seg_ratios, 'corners': corners, 'vertices': vertices, 'curvature': seg_curvs})
    feat_data = {
        'char_feat': char_feat,
        'comps_feat': comps_feat,
        'strokes_feat': stros_feat,
        'strokes_seq': stros_seq,
        'strokes_relation': stros_relation}
    return wrap_to_eval_feat(**feat_data)


def wrap_to_eval_feat(strokes_seq, char_feat, comps_feat, strokes_feat, strokes_relation):
    return EvalFeature(strokes_seq=strokes_seq,
                       char_feat=char_feat,
                       comps_feat=comps_feat,
                       strokes_feat=strokes_feat,
                       strokes_relation=strokes_relation)


if __name__ == '__main__':
    pass
