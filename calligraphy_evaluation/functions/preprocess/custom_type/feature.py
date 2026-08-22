""" 特征类型用于评价模块输入，类型分为三种：汉字、部件、笔划
    汉字特征：1.汉字类别 2.纠正后的笔划序列 3.外接矩形坐标 4.图像重心
    部件特征：1.部件类别 2.所包含笔划索引 3.外接矩形坐标 4.部件重心
    笔划特征：1.笔划类别 2.笔划长度 3.笔划中心 4.各笔段弧度 5.各笔段长度比
    对1个汉字书写样本评测产生1个汉字特征、1-3个部件特征、1-20+个笔划特征

    作者：金秋
    创建日期：03/25/2022
    修订日期：04/15/2022 陈禹、06/20/2023 陈禹
"""
from calligraphy_evaluation.functions.utils.check_type import check_var_type, check_list_type, check_list_length, \
    compare_list_length


class EvalMeta(object):
    """ 评价所需元信息，用于决定评价逻辑 """
    def __init__(self, cchar_name, comps_name, strokes_name, structure_name, components):
        assert len(comps_name) == len(components), '部件名称和部件分组数量不一致，检查标准字库：%s' % cchar_name
        self._cchar_name = cchar_name
        self._comps_name = comps_name
        self._strokes_name = strokes_name
        self._structure_name = structure_name
        self._components = components

    def __call__(self):
        result = {
            'cchar_name': self.cchar_name,
            'comps_name': self.comps_name,
            'strokes_name': self.strokes_name,
            'structure_name': self.structure_name,
            'components': self._components,
            'n_comps': self.n_comps,
            'n_strokes': self.n_strokes,
        }
        return result

    @property
    def cchar_name(self):
        return self._cchar_name

    @property
    def comps_name(self):
        return self._comps_name

    @property
    def strokes_name(self):
        return self._strokes_name

    @property
    def structure_name(self):
        return self._structure_name

    @property
    def components(self):
        return self._components

    @property
    def n_comps(self):
        return len(self._comps_name)

    @property
    def n_strokes(self):
        return len(self._strokes_name)


class EvalFeature(object):
    """ 评价所需特征 """
    def __init__(self, strokes_seq, char_feat, comps_feat, strokes_feat, strokes_relation):
        self._initialize(strokes_seq, char_feat, comps_feat, strokes_feat)
        self._strokes_relation = strokes_relation
        self._strokes_seq = strokes_seq
        self._check_variable()

    def _initialize(self,strokes_seq, char_data, comps_data, strokes_data):
        self._cchar_feat = self.wrap2char_feat(char_data, strokes_seq=strokes_seq)
        self._components_feat = self.wrap2components_feat(comps_data)
        self._strokes_feat = self.wrap2strokes_feat(strokes_data)

    def _check_variable(self):
        assert check_var_type(self._cchar_feat, _type=CCharFeature), "cchar_feat必须为CCharFeature类型"
        assert check_list_type(self._components_feat, _type=ComponentFeature), \
            "components_feat每一项必须为ComponentFeature类型"
        assert check_list_type(self._strokes_feat,_type=StrokeFeature), \
            "strokes_feat每一项必须为StrokeFeature类型"

    def __call__(self):
        return {
            'ensemble': self._cchar_feat(),
            'component': [comp_feat() for comp_feat in self._components_feat],
            'stroke': [stro_feat() for stro_feat in self._strokes_feat],
            'strokes_relation': self._strokes_relation,
            'strokes_seq': self._strokes_seq
        }

    @staticmethod
    def wrap2char_feat(char_data: dict, strokes_seq=None):
        cchar_feat = CCharFeature(strokes_seq=strokes_seq,
                                  rect=char_data['box'],
                                  focus=char_data['focus'],
                                  convexhull=char_data.get('convexhull'))
        return cchar_feat

    @staticmethod
    def wrap2components_feat(components_data: list):
        components_feat = []
        for comp_data in components_data:
            comp_data = ComponentFeature(strokes_idx=comp_data['strokes_idx'],
                                         rect=comp_data['box'],
                                         focus=comp_data['focus'],
                                         convexhull=comp_data.get('convexhull'))
            components_feat.append(comp_data)
        return components_feat

    @staticmethod
    def wrap2strokes_feat(strokes_data: list):
        strokes_feat = []
        for stroke_data in strokes_data:
            stroke_feat = StrokeFeature(stroke_idx=stroke_data['stroke_idx'],
                                        stroke_len=stroke_data['length'],
                                        focus=stroke_data['focus'],
                                        radians=stroke_data['radians'],
                                        ratios=stroke_data['len_ratio'],
                                        corners=stroke_data['corners'],
                                        vertices=stroke_data['vertices'],
                                        curvature=stroke_data['curvature'])
            strokes_feat.append(stroke_feat)
        return strokes_feat

    @property
    def cchar_feat(self):
        return self._cchar_feat

    @property
    def components_feat(self):
        return self._components_feat

    @property
    def strokes_feat(self):
        return self._strokes_feat

    @property
    def strokes_relation(self):
        return self._strokes_relation

    @property
    def strokes_seq(self):
        return self._strokes_seq


class _ContourFeature(object):

    def __init__(self,
                 strokes_seq: list,
                 rect: list,
                 focus: list,
                 convexhull: list = None,
                 name: str = ''):
        self._name = name  # 汉字类型
        self._strokes_seq = strokes_seq  # 将“按轨迹顺序产生的笔划索引”按正确笔序排序后的索引列表
        self._rect = rect  # 汉字图像外接矩形xywh（归一化坐标）
        self._focus = focus  # 汉字图像重心（归一化坐标）
        self._convexhull = convexhull
        self._check_variable()

        self._x, self._y, self._w, self._h = self._rect
        # 图像中心
        self._centroid = (self._y + self._h / 2, self._x + self._w / 2)

    def _check_variable(self):
        assert check_var_type(self._name, _type=str), "name必须为str类型"
        assert check_list_length(self._rect, _num=4), "rect必须为长度4的列表"
        assert check_list_length(self._focus, _num=2), "focus必须为长度2的列表"
        assert check_list_type(self._strokes_seq, _type=int), "strokes_seq每一项必须为int类型"
        assert check_list_type(self._rect, _type=float), "rect每一项必须为float类型"
        assert check_list_type(self._focus, _type=float), "focus每一项必须为float类型"

    def __call__(self):
        return {
            'label': self._name,
            'strokes_seq': self._strokes_seq,
            'width': self._w,
            'height': self._h,
            'area': self._w * self._h,
            'focus': self._focus,
            'centroid': self._centroid,
            'convexhull': self._convexhull
        }

    @property
    def name(self):
        return self._name

    @property
    def strokes_seq(self):
        return self._strokes_seq

    @property
    def rect(self):
        return self._rect

    @property
    def focus(self):
        return self._focus

    @property
    def convexhull(self):
        return self._convexhull

    @convexhull.setter
    def convexhull(self, convexhull):
        self._convexhull = convexhull

    @property
    def centroid(self):
        return self._centroid


class CCharFeature(_ContourFeature):
    """ 汉字特征，一个字包含一个汉字特征 """

    def __init__(self,
                 strokes_seq: list,
                 rect: list,
                 focus: list,
                 convexhull: list = None,
                 name: str = ''):
        super().__init__(name=name, strokes_seq=strokes_seq, rect=rect, focus=focus, convexhull=convexhull)


class ComponentFeature(_ContourFeature):
    """ 笔划部件，一个字包含多个的部件特征 """

    def __init__(self,
                 strokes_idx: list,
                 rect: list,
                 focus: list,
                 convexhull: list = None,
                 name: str = ''):
        min_idx = min(strokes_idx)
        strokes_seq = [i - min_idx for i in strokes_idx]
        super().__init__(name=name, strokes_seq=strokes_seq, rect=rect, focus=focus, convexhull=convexhull)
        self._strokes_idx = strokes_idx

    @property
    def strokes_idx(self):
        return self._strokes_idx


class StrokeFeature(object):
    """ 笔划特征，一个字包含多个有序的笔划特征 """

    def __init__(self,
                 stroke_idx: int,
                 stroke_len: float,
                 focus: list,
                 radians: list,
                 ratios: list,
                 corners: list,
                 vertices: list,
                 curvature: list,
                 stroke_label: str = ''):
        self._stroke_idx = stroke_idx  # 书写时的顺序索引
        self._stroke_label = stroke_label  # 笔划类型/名称
        self._stroke_len = stroke_len  # 长度（归一化坐标系）
        self._focus = focus  # 图像中心位置yx（归一化坐标系）
        self._radians = radians  # 笔段弧度列表，每项取值0-2
        self._ratios = ratios  # 笔段长度比例列表，每项取值0-1
        self._corners = corners
        self._vertices = vertices
        self._curvature = curvature
        self._check_variable()

    def _check_variable(self):
        assert compare_list_length(self._radians, self._ratios), "radians与ratios长度不一致"
        assert check_var_type(self._stroke_label, _type=str), "stroke_type必须为str类型"
        assert check_list_length(self._focus, 2), "stroke_pos必须为长度2的列表"
        assert check_list_type(self._focus, _type=float), "stroke_focus每一项必须为float类型"
        assert check_list_type(self._radians, _type=float), "radians每一项必须为float类型"
        assert check_list_type(self._ratios, _type=float), "ratios每一项必须为float类型"

    def __call__(self):
        return {
            'idx': self._stroke_idx,
            'label': self._stroke_label,
            'length': self._stroke_len,
            'focus': self._focus,
            'radians': self._radians,
            'corners': self._corners,
            'vertices': self._vertices,
            'curvature': self._curvature,
            'ratios': self._ratios,
        }

    @property
    def idx(self):
        return self._stroke_idx

    @property
    def label(self):
        return self._stroke_label

    @property
    def length(self):
        return self._stroke_len

    @property
    def focus(self):
        return self._focus

    @property
    def radians(self):
        return self._radians

    @property
    def corners(self):
        return self._corners

    @property
    def vertices(self):
        return self._vertices

    @property
    def curvature(self):
        return self._curvature
    
    @curvature.setter
    def curvature(self, curve):
        self._curvature = curve

    @property
    def ratios(self):
        return self._ratios
