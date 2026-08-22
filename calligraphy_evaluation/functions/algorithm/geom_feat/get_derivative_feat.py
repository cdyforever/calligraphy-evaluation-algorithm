""" 派生特征，即：需要利用其他特征得到 """


from calligraphy_evaluation.functions.preprocess.custom_type import WritingData
from calligraphy_evaluation.functions.utils.geom_func import get_convex_hull


def get_wd_convexhull(wd: WritingData, stros_feat: list, components: list = None):
    """ 计算书写轨迹图像凸包
        输入：
            wd: 书写源数据
            stros_feat: 笔画特征列表
            components: 标准序笔画索引集合列表，按照该列表组合成部件，返回部件凸包；None返回整字凸包
        返回：
            convexhull: 闭包轮廓点集列表，与components顺序对应
    """
    assert len(stros_feat) == len(wd.strokes), "wd.strokes必须与stros_feat一致"
    if components is None:
        components = [list(range(len(wd.strokes)))]

    convexhull = []
    for comp in components:
        stros_feat_in_comp = [stros_feat[i] for i in comp]
        vertices = [vertex for vertex in _get_vertices(wd, stros_feat_in_comp)]
        convexhull.append(get_convex_hull(vertices))
    return convexhull


def _get_vertices(wd: WritingData, stros_feat: list):
    for stro_feat in stros_feat:
        swd = wd.strokes[stro_feat.idx]
        for pt_idx in stro_feat.corners:
            yield swd.track[pt_idx].tolist()
