""" 书法评测文本描述生成器
    描述包括：整体、部件、笔画、笔顺，文本通用结构为“定语”+“描述”（多个）+“结束语”
    作者：陈禹
    创建日期：05/05/2022
    修改日期：09/22/2022、12/07/2022(文本分段，附带文本段hash_key)
"""
from calligraphy_evaluation.functions.eval.language.corpus import Corpus
from calligraphy_evaluation.functions.preprocess import Evaluation, EvalFeature
from calligraphy_evaluation.functions.label import SEG_NUM_FOR_STROKE
import numpy as np

# 评论对象数量
COMPONENT_K = 1
STRUCT_K = 1
STROKE_RELATION_K = 1
INTER_STROKE_K = 1
STROKE_K = 1
FRAGMENT_K = 1


class Commentator(object):
    """ 评论模块，用于将评价数据转化为文本描述 """

    def __init__(self,
                 comp_k=COMPONENT_K,
                 stru_k=STRUCT_K,
                 stro_rel_k=STROKE_RELATION_K,
                 inter_stro_k=INTER_STROKE_K,
                 stro_k=STROKE_K,
                 frag_k=FRAGMENT_K):
        self.corpus = Corpus()

        self.comp_k = comp_k
        self.stru_k = stru_k
        self.stro_rel_k = stro_rel_k
        self.inter_stro_k = inter_stro_k
        self.stro_k = stro_k
        self.frag_k = frag_k

        self.cur_feat = None

        self.sent_sep = '。'  # 句子分隔符
        self.desc_sep = '，'  # 描述分隔符

    def __call__(self, evaluation: Evaluation, user_feat: EvalFeature):
        """ 将评价数据转化为评语
            输入：
                evaluation:
            返回：
                ensemble_text:
                components_text:
                strokes_text:
                order_text:
        """
        self.cur_feat = user_feat
        self.ensemble = evaluation.ensemble
        self.components = evaluation.component.get('sub')
        self.structure = evaluation.structure
        self.relations = evaluation.structure.get('sub')
        self.strokes_relation = evaluation.strokes_relation.get('sub') if evaluation.strokes_relation else None
        self.inter_strokes = evaluation.inter_strokes.get('sub')
        self.strokes = evaluation.stroke.get('sub')
        self.order = evaluation.order
        self.meta = evaluation.meta
        # TODO:.....
        ensemble_text = self.describe_ensemble()
        structure_text = self.describe_structure()
        stroke_num_text = self.describe_stroke_num()
        strokes_text = self.describe_strokes()
        order_text = self.describe_order()
        return ensemble_text, structure_text, strokes_text, order_text, stroke_num_text

    def describe_ensemble(self):
        sentences = []
        sentence = self.suggest_ensemble(self.ensemble['labels'])
        if sentence:  # 当无描述文本时，返回肯定结束语
            sentences.append(sentence)
            return sentences
        sentences.append(self.corpus.positive_ensemble_sentence())
        return sentences
    
    def describe_stroke_num(self):
        sentences = []
        sentences.append(self.corpus.positive_stroke_num_sentence())
        return sentences

    def describe_structure(self):
        # TODO 不同结构不同描述
        # 无部件，或无结构关系时，返回空
        has_crel = len(self.components) >= 2 or len(self.relations) >= 1
        has_srel = self.strokes_relation is not None
        if not has_crel and not has_srel:
            return [self.corpus.positive_structure_sentence()]
        # 结构错误，直接指出
        sentences = []
        sentence = self.suggest_struct_corr(self.structure['labels'], self.meta)
        if sentence:
            sentences.append(sentence)
            return sentences
        # 评价轮廓交并比
        sentence = self.suggest_overlap(self.structure['labels'])
        if sentence:
            sentences.append(sentence)
        # 评价笔画间特征问题
        inter_stro_cp = self.find_comment_points_in_inter_strokes(self.inter_strokes, self.inter_stro_k)
        for idx, labels_type in inter_stro_cp.items():
            inter_stro = self.inter_strokes[idx]
            sentence = self.suggest_inter_strokes(inter_stro['labels'], self.meta, labels_type)
            if sentence:
                sentences.append(sentence)
        # 寻找评论点
        if has_crel:
            comps_cp = self.find_comment_points_in_components(self.components, self.comp_k)
            stru_cp = self.find_comment_points_in_relations(self.relations, self.stru_k)
            for rela_idx, labels_type in stru_cp.items():
                relation = self.relations[rela_idx]
                sentence = self.suggest_relation(relation['labels'], labels_type)
                if sentence:
                    sentences.append(sentence)
            for comp_idx, labels_type in comps_cp.items():
                component = self.components[comp_idx]
                sentence = self.suggest_component(component['labels'], labels_type)
                if sentence:
                    sentences.append(sentence)
        # 当笔画关系评价存在时，对其给出评语
        if has_srel:
            for idx, stroke_relation in enumerate(self.strokes_relation):
                if idx < self.stro_rel_k:
                    sentence = self.suggest_stroke_rel(stroke_relation['labels'], self.meta)
                    if sentence:
                        sentences.append(sentence)
                else:
                    break
        sentences = sentences if len(sentences) else [self.corpus.positive_structure_sentence()]
        return sentences

    def describe_strokes(self):
        strokes_cp, frags_cp_in_strokes = self.find_comment_points_in_strokes(self.strokes, self.stro_k, self.frag_k)
        sentences = []
        for idx, labels_type in strokes_cp.items():
            stroke = self.strokes[idx]
            frags = stroke['sub']
            stroke_name = stroke['labels']['name']
            if len(frags) == 1 or SEG_NUM_FOR_STROKE[stroke_name] == 1:  # 单段笔画描述，笔段描述放到笔画中
                sentence = self.suggest_stroke(stroke['labels'], frags, idx, labels_type)
                if sentence:
                    sentences.append(sentence)
            elif len(frags) > 1:  # 多段笔画描述，除笔画描述外还需要另外描述笔段
                sentence = []
                text = self.suggest_stroke(stroke['labels'], frags, idx, labels_type)
                if text:
                    sentence.append(text)
                frags_cp = frags_cp_in_strokes[idx]
                for frag_idx, frag_labels_type in frags_cp.items():
                    frag = frags[frag_idx]
                    frag_labels_type = [flt for flt in frag_labels_type if flt in labels_type]
                    add_sub = False if len(sentence) > 0 else True
                    text = self.suggest_frag(frag['labels'], stroke['labels'], idx, frag_labels_type, add_sub)
                    if text:
                        sentence.append(text)
                sentences.extend(sentence)
            else:  # 当笔段数为0时，笔画书写错误
                sentence = self.suggest_stroke_corr(stroke['labels'], idx)
                sentences.append(sentence)
        sentences = sentences if len(sentences) else [self.corpus.positive_stroke_sentence()]
        return sentences

    def describe_order(self):
        sentences = []
        if self.order:
            sentence = self.suggest_order(self.order['labels'], self.meta)
            if sentence:
                sentences.append(sentence)
        sentences = sentences if len(sentences) else [self.corpus.positive_order_sentence()]
        return sentences

    def suggest_order(self, order_label, meta):
        if order_label['idx']:
            user_idx, std_idx = order_label['idx']
            stroke_label = meta['strokes_name'][std_idx]
            suggest = self.corpus.order_description_sentence(stroke_idx=std_idx, stroke_label=stroke_label)
            if suggest and self.cur_feat:
                suggest['mark']['stroke_idx'].append(user_idx)
            return suggest
        else:
            return None

    def suggest_validity(self, invalid_label, char_label=None, match_dict=None):
        suggest = self.corpus.validity_description_sentence(invalid_label, char_label, match_dict)
        if suggest and match_dict:
            extra_ids = match_dict['extra_ids']
            suggest['mark']['stroke_idx'].append(extra_ids)
        return suggest

    def suggest_ensemble(self, ensemble_label):
        cchar_label = ensemble_label.get('name')
        pos_label = ensemble_label.get('pos_label')
        shape_label = ensemble_label.get('shape_label')
        suggest = self.corpus.ensemble_description_sentence(
            cchar_label, pos_label=pos_label, shape_label=shape_label)
        if suggest and self.cur_feat:
            suggest['mark']['contour'].append(self.cur_feat.cchar_feat.convexhull)
        return suggest

    def suggest_struct_corr(self, struct_label, meta):
        cchar_label = struct_label.get('name')
        structure_label = meta['structure_name']
        if not struct_label.get('struct_corr_label'):
            suggest = self.corpus.structure_instruction_sentence(structure_label, char_label=cchar_label)
            if suggest and self.cur_feat:
                suggest['mark']['contour'].append(self.cur_feat.cchar_feat.convexhull)
            return suggest
        else:
            return None
        
    def suggest_overlap(self, contour_label):
        cchar_label = contour_label.get('name')
        overlap_label = contour_label['overlap_label']
        suggest = self.corpus.overlap_description_sentence(overlap_label=overlap_label, char_label=cchar_label)
        if suggest and self.cur_feat:
            suggest['mark']['contour'].append(self.cur_feat.cchar_feat.convexhull)
        return suggest

    def suggest_inter_strokes(self, inter_strokes_label, meta, labels_type=None):
        sia, sib = inter_strokes_label['idx']
        uia, uib = inter_strokes_label['u_idx']
        sla, slb = meta['strokes_name'][sia], meta['strokes_name'][sib]
        dist_label = inter_strokes_label.get('dist_label')
        mv_direct_label = inter_strokes_label.get('mv_direct_label') if 'mv_direct_label' in labels_type else None
        suggest = self.corpus.inter_strokes_description_sentence(
            stroke_idx=sia, stroke_name=sla, dist_label=dist_label, mv_direct_label=mv_direct_label)
        if suggest:
            suggest['mark']['stroke_idx'].append(uia)
        return suggest

    def suggest_component(self, component_label, labels_type=None):
        comp_label = component_label.get('name')
        if labels_type is None:
            pos_label = component_label.get('pos_label')
            shape_label = component_label.get('shape_label')
        else:
            pos_label = component_label.get('pos_label') if 'pos_label' in labels_type else None
            shape_label = component_label.get('shape_label') if 'shape_label' in labels_type else None
        suggest = self.corpus.component_description_sentence(
            comp_label, pos_label=pos_label, shape_label=shape_label)
        if suggest and self.cur_feat:
            suggest['mark']['contour'].append(self.cur_feat.components_feat[component_label['idx']].convexhull)
        return suggest

    def suggest_relation(self, relation_label, labels_type=None):
        comp_label_a, comp_label_b = relation_label.get('name')
        if labels_type is None:
            dist_label = relation_label.get('dist_label')
            mv_direct_label = relation_label.get('mv_direct_label')
        else:
            dist_label = relation_label.get('dist_label') if 'dist_label' in labels_type else None
            mv_direct_label = relation_label.get('mv_direct_label') if 'mv_direct_label' in labels_type else None
        suggest = self.corpus.structure_description_sentence(comp_label_a, comp_label_b, dist_label, mv_direct_label)
        if suggest and self.cur_feat:
            for idx in relation_label['idx']:
                suggest['mark']['contour'].append(self.cur_feat.components_feat[idx].convexhull)
        return suggest

    def suggest_stroke(self, stroke_label, frags=None, stroke_idx=None, labels_type=None):
        stroke_name = stroke_label.get('name')
        stroke_idx = stroke_idx if stroke_idx is not None else stroke_label.get('idx')
        if labels_type is None:
            len_label = stroke_label.get('len_label')
            # mv_direct_label = stroke_label.get('mv_direct_label')
        else:
            len_label = stroke_label.get('len_label') if 'len_label' in labels_type else None
            # mv_direct_label = stroke_label.get('mv_direct_label') if 'mv_direct_label' in labels_type else None
        # 当笔段数为1，笔段评语放到笔画中
        if frags and len(frags) == 1:
            if labels_type is None:
                rotat_label = frags[0]['labels'].get('rotation_label')
                curv_label = frags[0]['labels'].get('curv_label')
            else:
                rotat_label = frags[0]['labels'].get('rotation_label') if 'rotation_label' in labels_type else None
                curv_label = frags[0]['labels'].get('curv_label') if 'curv_label' in labels_type else None
            suggest = self.corpus.stroke_description_sentence(
                stroke_idx=stroke_idx, stroke_name=stroke_name, len_label=len_label, rotation_label=rotat_label,
                curv_label=curv_label)
        else:
            suggest = self.corpus.stroke_description_sentence(
                stroke_idx=stroke_idx, stroke_name=stroke_name, len_label=len_label)
        if suggest:
            # 标记索引为书写索引
            suggest['mark']['stroke_idx'].append(stroke_label['idx'])
        return suggest

    def suggest_stroke_corr(self, stroke_label, stroke_idx=None):
        stroke_name = stroke_label.get('name')
        stroke_idx = stroke_idx if stroke_idx is not None else stroke_label.get('idx')
        suggest = self.corpus.stroke_error_sentence(stroke_idx, stroke_name)
        suggest['mark']['stroke_idx'].append(stroke_label['idx'])
        return suggest

    def suggest_stroke_rel(self, stroke_relation_label, meta):
        sia, sib = stroke_relation_label['idx']
        uia, uib = stroke_relation_label['u_idx']
        sla, slb = meta['strokes_name'][sia], meta['strokes_name'][sib]
        u_label, s_label = stroke_relation_label['u_label'], stroke_relation_label['s_label']
        suggest = self.corpus.stroke_rel_description_sentence(sia, sib, u_label, s_label, sla, slb)
        if suggest:
            suggest['mark']['stroke_idx'].append(uia)
            suggest['mark']['stroke_idx'].append(uib)
        return suggest

    def suggest_frag(self, frag_label, stroke_label, stroke_idx, labels_type, add_sub=False):
        if labels_type is None:
            ratio_label = frag_label.get('ratio_label')
            rotation_label = frag_label.get('rotation_label')
            curv_label = frag_label.get('curv_label')
        else:
            ratio_label = frag_label.get('ratio_label') if 'ratio_label' in labels_type else None
            rotation_label = frag_label.get('rotation_label') if 'rotation_label' in labels_type else None
            curv_label = frag_label.get('curv_label') if 'curv_label' in labels_type else None

        stroke_idx = stroke_idx if stroke_idx is not None else stroke_label.get('idx')
        if add_sub:  # 当无描述时，增加笔画定语
            suggest = self.corpus.frag_description_sentence(
                frag_idx=frag_label.get('idx'), stroke_idx=stroke_idx, stroke_name=stroke_label.get('name'),
                ratio_label=ratio_label, rotation_label=rotation_label, curv_label=curv_label)
        else:  # 当有描述时，只需要笔段定语
            suggest = self.corpus.frag_description_sentence(
                frag_idx=frag_label.get('idx'), stroke_idx=None, stroke_name=stroke_label.get('name'),
                ratio_label=ratio_label, rotation_label=rotation_label, curv_label=curv_label)
        if suggest:
            suggest['mark']['stroke_idx'].append(stroke_label['idx'])
        return suggest

    def find_comment_points_in_components(self, components, k=1):
        """ 查找部件评论点（由于添加了结构评价，因此此处不包含位置评论点） """
        shape_attn = []
        for comp in components:
            delta_h = comp['metric']['delta_h']
            delta_w = comp['metric']['delta_w']
            delta_area = comp['metric']['delta_area']
            shape_attn.append(self.get_attn(delta_h, delta_w, delta_area))
        shape_idxes = _find_top_idxes(shape_attn, k=k)
        comments_cp = self.collect_comment_points(idxes_list=[shape_idxes],
                                                  labels_type=['shape_label'],
                                                  n=len(components))
        return comments_cp

    def find_comment_points_in_relations(self, structure, k=1):
        dist_attn = []
        rotation_attn = []
        for struct in structure:
            delta_dist = struct['metric']['delta_dist']
            included_radian = struct['metric']['included_radian']
            dist_attn.append(self.get_attn(delta_dist))
            rotation_attn.append(self.get_attn(included_radian))
        dist_idxes = _find_top_idxes(dist_attn, k=k)
        rotation_attn = _find_top_idxes(rotation_attn, k=k)
        comments_cp = self.collect_comment_points(idxes_list=[dist_idxes, rotation_attn],
                                                  labels_type=['dist_label', 'rotation_label'],
                                                  n=len(structure))
        return comments_cp

    def find_comment_points_in_inter_strokes(self, inter_strokes, k=1):
        avg_delta_dist_attn = []
        for inter_stro in inter_strokes:
            delta_dist = inter_stro['metric']['avg_delta_dist']
            avg_delta_dist_attn.append(self.get_attn(delta_dist))
        mv_idxes = _find_top_idxes(avg_delta_dist_attn, k=k)
        comments_cp = self.collect_comment_points(idxes_list=[mv_idxes],
                                                  labels_type=['mv_direct_label'],
                                                  n=len(inter_strokes))
        return comments_cp

    def find_comment_points_in_strokes(self, strokes, stroke_k=1, frag_k=1):
        len_attn, mv_attn, rotat_attn, ratio_attn, curv_attn = [], [], [], [], []
        frags_cp_each_stroke = []
        for stroke in strokes:
            delta_len = stroke['metric']['delta_len']
            frags = stroke['sub']
            frags_cp, stroke_attn = self._comment_points_in_frags(frags, k=frag_k)
            frags_cp_each_stroke.append(frags_cp)
            len_attn.append(self.get_attn(delta_len))
            rotat_attn.append(stroke_attn['rotation'])
            ratio_attn.append(stroke_attn['ratio'])
            curv_attn.append(stroke_attn['curvature'])
        len_idxes = _find_top_idxes(len_attn, k=stroke_k)
        rotat_idxes = _find_top_idxes(rotat_attn, k=stroke_k)
        ratio_idxes = _find_top_idxes(rotat_attn, k=stroke_k)
        curv_idxes = _find_top_idxes(curv_attn, k=stroke_k)
        strokes_cp = self.collect_comment_points(
            idxes_list=[len_idxes, curv_idxes, rotat_idxes, ratio_idxes],
            labels_type=['len_label', 'curv_label', 'rotation_label', 'ratio_label'],
            n=len(strokes))
        return strokes_cp, frags_cp_each_stroke

    def _comment_points_in_frags(self, frags, k=1):
        if len(frags) == 0:
            return dict(), {'rotation': 0., 'curvature': 0., 'ratio': 0.}
        ratio_attn, curv_attn, rotat_attn = [], [], []
        for frag in frags:
            delta_ratio = frag['metric']['delta_ratio']
            delta_curv = frag['metric']['delta_curv']
            included_radian = frag['metric']['included_radian']
            ratio_attn.append(self.get_attn(delta_ratio))
            curv_attn.append(self.get_attn(delta_curv))
            rotat_attn.append(self.get_attn(included_radian))
        ratio_idxes = _find_top_idxes(ratio_attn, k=k)
        curv_idxes = _find_top_idxes(curv_attn, k=k)
        rotation_idxes = _find_top_idxes(rotat_attn, k=k)
        frags_cp = self.collect_comment_points(idxes_list=[ratio_idxes, curv_idxes, rotation_idxes],
                                               labels_type=['ratio_label', 'curv_label', 'rotation_label'],
                                               n=len(frags))
        stroke_attn = {
            'ratio': ratio_attn[ratio_idxes[0]],
            'rotation': rotat_attn[rotation_idxes[0]],
            'curvature': curv_attn[curv_idxes[0]]
        }
        return frags_cp, stroke_attn

    @staticmethod
    def collect_comment_points(idxes_list, labels_type, n):
        assert len(idxes_list) == len(labels_type)
        summary = dict()
        for idx in range(n):
            summary[idx] = []
            for t, cp_idxes in enumerate(idxes_list):
                if idx in cp_idxes:
                    summary[idx].append(labels_type[t])
        return summary

    @staticmethod
    def get_attn(*values):
        return max([abs(v) for v in values])


def _find_top_idxes(values, k=1, reverse=False):
    """ 寻找排名靠前的项
        输入：
            values: 项对应的分值
            k: top-k
            reverse: False寻找分值最大的k项，True寻找分值最小，默认False
    """
    k = k if k <= len(values) else len(values)
    if reverse:
        return np.argsort(values)[:k]
    else:
        return np.argsort(values)[::-1][:k]
