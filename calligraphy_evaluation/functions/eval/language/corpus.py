from collections import defaultdict

from calligraphy_evaluation.functions.eval.language.corpus_elem import *


class Corpus(object):
    """ 语料库，文本模块从中获取组成评语所需的文本 """

    def __init__(self):
        self.sep = '，'

    @staticmethod
    def ensemble_description_sentence(char_label=None, pos_label=None, shape_label=None):
        if shape_label is None and pos_label is None:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(EnsembleSub(char_label))
            if pos_label:
                corpus_elements.append(ContourPosDesc(pos_label))
            if shape_label:
                corpus_elements.append(ContourShapeDesc(shape_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def component_description_sentence(comp_label, pos_label=None, shape_label=None):
        if shape_label is None and pos_label is None:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(ComponentSub(comp_label))
            if pos_label:
                corpus_elements.append(ContourPosDesc(pos_label))
            if shape_label:
                corpus_elements.append(ContourShapeDesc(shape_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def structure_description_sentence(comp_label_a, comp_label_b, dist_label=None, mv_direct_label=None):
        if dist_label is None or mv_direct_label is None:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(StructureSub(comp_label_a, comp_label_b))
            corpus_elements.append(StructureDistDesc(dist_label, mv_direct_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def structure_instruction_sentence(structure_label=None, char_label=None):
        if structure_label is None:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(EnsembleSub(char_label))
            corpus_elements.append(StructureTypeDesc(structure_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def inter_strokes_description_sentence(stroke_idx, stroke_name=None, dist_label=None, mv_direct_label=None):
        if dist_label is None or mv_direct_label is None:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(StrokeSub(stroke_idx=stroke_idx, stroke_label=stroke_name))
            corpus_elements.append(StrokePosDesc(mv_direct_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def stroke_description_sentence(stroke_idx, stroke_name=None,
                                    len_label=None, rotation_label=None, curv_label=None):
        if len_label is None and rotation_label is None and curv_label is None:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(StrokeSub(stroke_idx=stroke_idx, stroke_label=stroke_name))
            if len_label:
                corpus_elements.append(StrokeLengthDesc(len_label))
            if rotation_label:
                corpus_elements.append(StrokeRadianDesc(rotation_label))
            if curv_label:
                corpus_elements.append(StrokeCurvDesc(curv_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def stroke_error_sentence(stroke_idx, stroke_name=None):
        corpus_elements = list()
        corpus_elements.append(StrokeSub(stroke_idx=stroke_idx, stroke_label=stroke_name))
        corpus_elements.append(StrokeTypeErrorDesc())
        return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def frag_description_sentence(frag_idx, frag_label=None, stroke_idx=None, stroke_name=None,
                                  ratio_label=None, rotation_label=None, curv_label=None):
        if ratio_label is None and rotation_label is None and curv_label is None:
            return None
        elif frag_idx == -1:
            return None
        else:
            frag_label = stroke_name[frag_idx]
            corpus_elements = list()
            if stroke_idx is not None:
                corpus_elements.append(StrokeSub(stroke_idx=stroke_idx, stroke_label=stroke_name))
            corpus_elements.append(FragmentSub(frag_idx=frag_idx, frag_label=frag_label))
            if ratio_label:
                corpus_elements.append(FragmentRatioDesc(ratio_label))
            if rotation_label:
                corpus_elements.append(FragmentRadianDesc(rotation_label))
            if curv_label:
                corpus_elements.append(FragmentCurvDesc(curv_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def stroke_rel_description_sentence(sia, sib, u_label, s_label, sla=None, slb=None):
        if u_label == s_label:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(StrokeRelationSub(sia, sib, sla, slb))
            corpus_elements.append(StrokeRelationDesc(u_label, s_label))
            return _dump_corpus_elements(corpus_elements)
    
    @staticmethod
    def overlap_description_sentence(overlap_label, char_label=None):
        if overlap_label is not True:
            return None
        corpus_elements = list()
        corpus_elements.append(EnsembleSub(char_label))
        corpus_elements.append(OverlapDesc(overlap_label))
        return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def order_description_sentence(stroke_idx, stroke_label=None):
        if stroke_idx is None:
            return None
        else:
            corpus_elements = list()
            corpus_elements.append(StrokeSub(stroke_idx=stroke_idx))
            corpus_elements.append(OrderDesc(stroke_label))
            return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def validity_description_sentence(invalid_label, char_label=None, match_dict=None):
        corpus_elements = list()
        corpus_elements.append(EnsembleSub(char_label))
        if match_dict is None:
            if invalid_label == INVALID_TYPE['none']:
                corpus_elements.append(ValidityDesc())
            elif invalid_label == INVALID_TYPE['ocr']:
                corpus_elements.append(InValidityDesc())
            else:
                corpus_elements.append(RedoInValidityDesc())
        else:
            if invalid_label == INVALID_TYPE['less_strokes']:
                corpus_elements.append(StrokesLessDesc(match_dict))
            elif invalid_label == INVALID_TYPE['more_strokes']:
                corpus_elements.append(StrokesMoreDesc(match_dict))
        return _dump_corpus_elements(corpus_elements)
    
    @staticmethod
    def positive_stroke_num_sentence():
        corpus_elements = list()
        corpus_elements.append(PositiveStrokeNumPero())
        return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def positive_ensemble_sentence():
        corpus_elements = list()
        corpus_elements.append(PositiveEnsemblePero())
        return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def positive_structure_sentence():
        corpus_elements = list()
        corpus_elements.append(PositiveStructurePero())
        return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def positive_stroke_sentence():
        corpus_elements = list()
        corpus_elements.append(PositiveStrokePero())
        return _dump_corpus_elements(corpus_elements)

    @staticmethod
    def positive_order_sentence():
        corpus_elements = list()
        corpus_elements.append(PositiveOrderPero())
        return _dump_corpus_elements(corpus_elements)


class SpecificCorpus(object):
    """ 对于特殊字，在特定条件下触发的语料 """

    def __init__(self):
        pass


def _dump_corpus_elements(corpus_elements: list):
    data = {'hash_key': [], 'text': [], 'simple_text': [],
            'mark': {'stroke_idx': [], 'contour': []}}
    for elem in corpus_elements:
        data['hash_key'].append(elem.hash_key)
        data['text'].append(elem.text)
        data['simple_text'].append(elem.simple_text)
    if len(data['text']) > 0:
        data['text'][-1] += "。"
        data['simple_text'][-1] += "。"
    return data
