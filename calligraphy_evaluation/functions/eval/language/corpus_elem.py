import random

from calligraphy_evaluation.functions.label import LABEL_TO_ANTONYM, LABEL_TO_TEXT, INVALID_TYPE


CORPUS_VERSION = 'v1'


def char_label2char_name(char_label):
    is_char = True
    while char_label.startswith('_'):
        char_label = char_label[1:]
        is_char = False
    return char_label, is_char


def corpus_hash_key_encode(t, **kwargs):
    hash_key = [t]
    for key in sorted(kwargs.keys()):
        if kwargs[key] is not None:
            field = str(key)
            value = kwargs[key]
            value = value if isinstance(value, tuple) or isinstance(value, list) else (value, )
            value = '?'.join(map(str, value))
            hash_key.append('/'.join([field, value]))
    hash_key = '&'.join(hash_key) + '_%s' % CORPUS_VERSION
    return hash_key


def corpus_hash_key_decode(hash_key):
    def _convert_str_label(str_label):
        try:
            return eval(str_label)
        except:
            return str_label
    hash_key = hash_key.split('_')
    version = hash_key[-1]
    hash_key = '_'.join(hash_key[:-1])
    items = hash_key.split('&')
    title, items = items[0], items[1:]
    labels = {}
    for item in items:
        field, value = item.split('/')[:2]
        value = tuple(map(_convert_str_label, value.split('?')))
        value = value if len(value) > 1 else value[0]
        labels[field] = value
    return title, labels, version


class CorpusElement(object):

    def __init__(self, title, **labels):
        self.title = title
        self.labels = labels

    def _get_hash_key(self):
        return corpus_hash_key_encode(self.title, **self.labels)

    def _get_text(self):
        pass

    def _get_simple_text(self):
        pass

    def __call__(self):
        return {
            'hash_key': self._get_hash_key(),
            'text': self._get_text(),
            'simple_text': self._get_simple_text()
        }

    @property
    def hash_key(self):
        return self._get_hash_key()

    @property
    def text(self):
        return self._get_text()

    @property
    def simple_text(self):
        return self._get_simple_text()


class ListenText(CorpusElement):

    def __init__(self, char_label=None):
        super(ListenText, self).__init__('listen', char_label=char_label)

    def _get_text(self):
        char_label = self.labels['char_label']
        char_name, is_char = char_label2char_name(char_label)
        text = '%s' % char_name
        return text

    def _get_simple_text(self):
        return self._get_text()


class EnsembleSub(CorpusElement):

    def __init__(self, char_label=None):
        super(EnsembleSub, self).__init__('ense_sub', char_label=char_label)

    def _get_text(self):
        char_label = self.labels['char_label']
        if char_label:
            char_name, is_char = char_label2char_name(char_label)
            text = '“%s”字' % char_name if is_char else '%s' % char_name
        else:
            text = '这个字'
        return text

    def _get_simple_text(self):
        # char_label = self.labels['char_label']
        # if char_label:
        #     char_name, is_char = char_label2char_name(char_label)
        #     text = '“%s”字' % char_name if is_char else '%s' % char_name
        # else:
        #     text = ''
        text = ''
        return text


class ComponentSub(CorpusElement):

    def __init__(self, comp_label, char_label=None):
        super(ComponentSub, self).__init__('comp_sub', comp_label=comp_label, char_label=char_label)

    def _get_text(self):
        char_label = self.labels['char_label']
        comp_label = self.labels['comp_label']
        if char_label:
            char_name, is_char = char_label2char_name(char_label)
            text = '“%s”字的%s' % (char_name, comp_label) if is_char else '%s的%s' % (char_name, comp_label)
        else:
            text = '%s' % comp_label
        return text

    def _get_simple_text(self):
        comp_label = self.labels['comp_label']
        text = '%s' % comp_label
        return text


class StructureSub(CorpusElement):

    def __init__(self, comp_label_a, comp_label_b):
        super(StructureSub, self).__init__('stru_sub', comp_label_a=comp_label_a, comp_label_b=comp_label_b)

    def _get_text(self):
        comp_label_a = self.labels['comp_label_a']
        comp_label_b = self.labels['comp_label_b']
        return '%s与%s' % (comp_label_a, comp_label_b)

    def _get_simple_text(self):
        return self._get_text()
    

class StrokeSub(CorpusElement):

    def __init__(self, stroke_idx, stroke_label=None):
        super(StrokeSub, self).__init__('stro_sub', stroke_idx=stroke_idx, stroke_label=stroke_label)

    def _get_text(self):
        stroke_idx = self.labels['stroke_idx']
        stroke_label = self.labels['stroke_label']
        if stroke_label:
            text = '第%d笔%s' % (stroke_idx + 1, stroke_label)
        else:
            text = '第%d笔' % (stroke_idx + 1)
        return text

    def _get_simple_text(self):
        stroke_idx = self.labels['stroke_idx']
        return '第%d笔' % (stroke_idx + 1)


class StrokeRelationSub(CorpusElement):

    def __init__(self, sia, sib, sla=None, slb=None):
        super(StrokeRelationSub, self).__init__('stro_rel_sub', sia=sia, sib=sib, sla=sla, slb=slb)

    def _get_text(self):
        sub_a = StrokeSub(self.labels['sia'], self.labels['sla']).text
        sub_b = StrokeSub(self.labels['sib'], self.labels['slb']).text
        text = '与'.join([sub_b, sub_a])
        return text

    def _get_simple_text(self):
        sub_a = StrokeSub(self.labels['sia']).text
        sub_b = StrokeSub(self.labels['sib']).text
        text = '与'.join([sub_b, sub_a])
        return text


class FragmentSub(CorpusElement):

    def __init__(self, frag_idx, frag_label=None):
        super(FragmentSub, self).__init__('frag_sub', frag_idx=frag_idx, frag_label=frag_label)

    def _get_text(self):
        frag_idx = self.labels['frag_idx']
        frag_label = self.labels['frag_label']
        if frag_label is not None:
            text = '第%d段%s' % (frag_idx + 1, frag_label)
        else:
            text = '第%d段' % (frag_idx + 1)
        return text

    def _get_simple_text(self):
        return self._get_text()


class DescribeElement(CorpusElement):

    def __init__(self, title, sentences, **labels):
        temp_idx = random.randint(0, len(sentences) - 1)
        labels['temp_idx'] = temp_idx
        self.sentence = sentences[temp_idx]
        super(DescribeElement, self).__init__(title, **labels)

    def _get_sentences(self, *args, **kwargs):
        pass

    def _get_text(self):
        return self.sentence


class ContourPosDesc(DescribeElement):

    def __init__(self, pos_label):
        self._get_sentences(pos_label)
        super(ContourPosDesc, self).__init__('contour_pos', self.sentences, pos_label=pos_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['position'][label]
        self.word = LABEL_TO_TEXT['position'][label]
        self.word_ant = LABEL_TO_TEXT['position'][label_ant]
        self.sentences = [
            '书写位置写得靠%s了' % self.word,
            '写偏了，应该再往%s一点' % self.word_ant,
            '写得偏%s了，应该往%s一点' % (self.word, self.word_ant)
        ]

    def _get_simple_text(self):
        return '位置偏%s' % self.word


class OverlapDesc(DescribeElement):

    def __init__(self, overlap_label):
        self.overlap_label = overlap_label
        self._get_sentences()
        super(OverlapDesc, self).__init__('overlap', self.sentences, overlap_label=overlap_label)

    def _get_sentences(self):
        self.sentences = ['汉字外形不标准，多观察一下例字']

    def _get_simple_text(self):
        text = '形状错误'
        return text


class ContourShapeDesc(DescribeElement):

    def __init__(self, shape_label):
        self._get_sentences(shape_label)
        super(ContourShapeDesc, self).__init__('contour_shape', self.sentences, shape_label=shape_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['shape'][label]
        self.word = LABEL_TO_TEXT['shape'][label]
        self.word_ant = LABEL_TO_TEXT['shape'][label_ant]
        self.sentences = [
            '写得%s了一点，再调整一下' % self.word,
            '大小不准确，应该写%s一点' % self.word_ant,
        ]

    def _get_simple_text(self):
        return '形状偏%s' % self.word


class StructureDistDesc(DescribeElement):

    def __init__(self, dist_label, mv_direct_label):
        self._get_sentences(dist_label, mv_direct_label)
        super(StructureDistDesc, self).__init__('stru_dist', self.sentences, dist_label=dist_label, mv_direct_label=mv_direct_label)

    def _get_sentences(self, dist_label, mv_direct_label):
        dist_label_ant = LABEL_TO_ANTONYM['distance'][dist_label]
        self.dist_word = LABEL_TO_TEXT['distance'][dist_label]
        self.dist_word_ant = LABEL_TO_TEXT['distance'][dist_label_ant]
        mv_direct_label_ant = LABEL_TO_ANTONYM['position'][mv_direct_label]
        self.mv_word = LABEL_TO_TEXT['position'][mv_direct_label]
        self.mv_word_ant = LABEL_TO_TEXT['position'][mv_direct_label_ant]
        self.sentences = [
            '间距没有控制好，写得太%s了' % self.dist_word,
            '应该再%s一些' % self.dist_word_ant,
            '写得太%s了，应该往%s一点' % (self.dist_word, self.mv_word_ant),
        ]

    def _get_simple_text(self):
        return '结构%s' % self.dist_word


class StructureTypeDesc(DescribeElement):

    def __init__(self, structure_name):
        # structure_label为中文文本，直接放到模板中
        self.sentences = [
            '是%s，写的时候要注意' % structure_name
        ]
        super(StructureTypeDesc, self).__init__('stru_type', self.sentences, structure_name=structure_name)

    def _get_simple_text(self):
        return '结构不对'


class InterStrokesDistDesc(DescribeElement):

    def __init__(self, mv_direct_label):
        self._get_sentences(mv_direct_label)
        super(InterStrokesDistDesc, self).__init__('inter_stro_dist', self.sentences, mv_direct_label=mv_direct_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['position'][label]
        self.word = LABEL_TO_TEXT['position'][label]
        self.word_ant = LABEL_TO_TEXT['position'][label_ant]
        self.sentences = [
            '写得偏%s了，注意汉字结构' % self.word,
            '应该往%s一点，注意汉字结构' % self.word_ant
        ]

    def _get_simple_text(self):
        return '偏%s' % self.word


class StrokeLengthDesc(DescribeElement):

    def __init__(self, len_label):
        self._get_sentences(len_label)
        super(StrokeLengthDesc, self).__init__('stro_len', self.sentences, len_label=len_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['shape'][label]
        self.word = LABEL_TO_TEXT['shape'][label]
        self.word_ant = LABEL_TO_TEXT['shape'][label_ant]
        self.sentences = [
            '写的太%s了' % self.word,
            '应该写%s一点' % self.word_ant,
            '写的太%s了，应该%s一点' % (self.word, self.word_ant)
        ]

    def _get_simple_text(self):
        return '过%s' % self.word


class StrokeRadianDesc(DescribeElement):

    def __init__(self, rotat_label):
        self._get_sentences(rotat_label)
        super(StrokeRadianDesc, self).__init__('stro_radian', self.sentences, rotat_label=rotat_label)

    def _get_sentences(self, label):
        self.label = label
        self.word = LABEL_TO_TEXT['radian'][label]
        if label != 'mis_direct':
            label_ant = LABEL_TO_ANTONYM['radian'][label]
            self.word_ant = LABEL_TO_TEXT['radian'][label_ant]
            self.sentences = [
                '书写角度不要太%s，应该%s一点' % (self.word, self.word_ant),
            ]
        else:
            self.sentences = [
                '书写%s' % self.word
            ]

    def _get_simple_text(self):
        if self.label == 'mis_direct':
            return '%s' % self.word
        else:
            return '过于%s' % self.word


class StrokePosDesc(DescribeElement):

    def __init__(self, mv_direct_label):
        self._get_sentences(mv_direct_label)
        super(StrokePosDesc, self).__init__('stro_pos', self.sentences, mv_direct_label=mv_direct_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['position'][label]
        self.word = LABEL_TO_TEXT['position'][label]
        self.word_ant = LABEL_TO_TEXT['position'][label_ant]
        self.sentences = [
            '位置有些偏差，再往%s就好了' % self.word_ant,
            '写得偏%s了，注意笔画位置' % self.word,
            '写得偏%s了，应该往%s一点' % (self.word, self.word_ant)
        ]

    def _get_simple_text(self):
        return '偏%s' % self.word


class StrokeCurvDesc(DescribeElement):

    def __init__(self, curv_label):
        self._get_sentences(curv_label)
        super(StrokeCurvDesc, self).__init__('stro_curv', self.sentences, curv_label=curv_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['curvature'][label]
        self.word = LABEL_TO_TEXT['curvature'][label]
        self.word_ant = LABEL_TO_TEXT['curvature'][label_ant]
        self.sentences = [
            '行笔应该再%s一点' % self.word_ant,
            '注意不要过于%s' % self.word,
        ]

    def _get_simple_text(self):
        return '过于%s' % self.word


class StrokeTypeErrorDesc(DescribeElement):

    def __init__(self):
        self._get_sentences()
        super(StrokeTypeErrorDesc, self).__init__('stro_type', self.sentences)

    def _get_sentences(self):
        self.sentences = [
            '书写不规范，请对照老师书写示范进行调整',
            '书写不正确，请对照例字认真书写'
        ]

    def _get_simple_text(self):
        return '写错'


class FragmentRatioDesc(DescribeElement):

    def __init__(self, ratio_label):
        self._get_sentences(ratio_label)
        super(FragmentRatioDesc, self).__init__('frag_ratio', self.sentences, ratio_label=ratio_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['shape'][label]
        self.word = LABEL_TO_TEXT['shape'][label]
        self.word_ant = LABEL_TO_TEXT['shape'][label_ant]
        self.sentences = [
            '比例不准确，写得太%s，要注意调整一下' % self.word,
            '比例要%s一点，注意长度' % self.word_ant,
            '比例太%s，应该写%s一点' % (self.word, self.word_ant),
        ]

    def _get_simple_text(self):
        return '比例偏%s' % self.word


class FragmentRadianDesc(DescribeElement):

    def __init__(self, rotat_label):
        self._get_sentences(rotat_label)
        super(FragmentRadianDesc, self).__init__('frag_radian', self.sentences, rotat_label=rotat_label)

    def _get_sentences(self, label):
        self.label = label
        self.word = LABEL_TO_TEXT['radian'][label]
        if label != 'mis_direct':
            label_ant = LABEL_TO_ANTONYM['radian'][label]
            self.word_ant = LABEL_TO_TEXT['radian'][label_ant]
            self.sentences = [
                '角度过于%s，要稍微调整一下' % self.word,
                '角度应该%s一点会更合适' % self.word_ant,
                '角度不要太%s，应该%s一点' % (self.word, self.word_ant)
            ]
        else:
            self.sentences = [
                '书写%s' % self.word
            ]

    def _get_simple_text(self):
        if self.label == 'mis_direct':
            return '%s' % self.word
        else:
            return '过于%s' % self.word


class FragmentCurvDesc(DescribeElement):

    def __init__(self, curv_label):
        self._get_sentences(curv_label)
        super(FragmentCurvDesc, self).__init__('frag_curv', self.sentences, curv_label=curv_label)

    def _get_sentences(self, label):
        label_ant = LABEL_TO_ANTONYM['curvature'][label]
        self.word = LABEL_TO_TEXT['curvature'][label]
        self.word_ant = LABEL_TO_TEXT['curvature'][label_ant]
        self.sentences = [
            '不要过于%s，应该%s一些' % (self.word, self.word_ant),
            '写得太%s，稍微%s会更自然' % (self.word, self.word_ant),
            '应该要再写%s一点' % self.word_ant
        ]

    def _get_simple_text(self):
        return '过于%s' % self.word


class StrokeRelationDesc(DescribeElement):

    def __init__(self, u_label, s_label):
        self._get_sentences(u_label=u_label, s_label=s_label)
        super(StrokeRelationDesc, self).__init__('stro_rel', self.sentences, u_label=u_label, s_label=s_label)

    def _get_sentences(self, u_label, s_label):
        self.u_word = LABEL_TO_TEXT['stroke_relation'][u_label]
        self.s_word = LABEL_TO_TEXT['stroke_relation'][s_label]
        if s_label == 'cut_off' and u_label == 'crossed':
            self.sentences = ['应该%s，注意不要出头' % self.s_word]
        elif s_label == 'connected' and u_label == 'cut_off':
            self.sentences = ['应该%s，注意不要出头' % self.s_word]
        elif s_label == 'detached' and u_label != 'detached':
            self.sentences = ['书写的时候不要连在一起']
        elif u_label == 'detached' and s_label != 'detached':
            self.sentences = ['书写的时候不要分开']
        else:
            self.sentences = ['应该%s，不要写成%s' % (self.s_word, self.u_word)]

    def _get_simple_text(self):
        return '关系不对'


class OrderDesc(DescribeElement):

    def __init__(self, stroke_name=None):
        self._get_sentences(stroke_name)
        super(OrderDesc, self).__init__('order', self.sentences, stroke_name=stroke_name)

    def _get_sentences(self, stroke_name):
        if stroke_name:
            self.sentences = ['笔顺不对噢，应该写%s，请仔细对比老师书写示范进行调整' % stroke_name]
        else:
            self.sentences = ['再认真观察一下例字，不要把笔顺写错哦']

    def _get_simple_text(self):
        return '笔顺不对'
    

class ValidityDesc(DescribeElement):

    def __init__(self):
        self._get_sentences()
        super(ValidityDesc, self).__init__('valid', self.sentences)

    def _get_sentences(self):
        self.sentences = ['笔画数正确，很棒哦']

    def _get_simple_text(self):
        return '笔画数正确'


class InValidityDesc(DescribeElement):

    def __init__(self):
        self._get_sentences()
        super(InValidityDesc, self).__init__('invalid', self.sentences)

    def _get_sentences(self):
        self.sentences = ['写得不对，请仔细观察老师书写']

    def _get_simple_text(self):
        return '写错了'
    

class RedoInValidityDesc(DescribeElement):

    def __init__(self):
        self._get_sentences()
        super(RedoInValidityDesc, self).__init__('invalid', self.sentences)

    def _get_sentences(self):
        self.sentences = ['拍照图片太模糊, AI不能给出正确的笔迹还原图, 请使用2B铅笔或中芯笔书写']

    def _get_simple_text(self):
        return '重评不能给出正确的笔迹还原图'


class StrokesMoreDesc(DescribeElement):

    def __init__(self, match_dict):
        self._get_sentences(match_dict)
        super(StrokesMoreDesc, self).__init__("more_strokes", self.sentences, stroke_ids=self.stroke_ids)

    def _get_sentences(self, match_dict):
        sentence_dict = self._get_match_dict_sentence(match_dict)
        self.sentences = sentence_dict["sentence"]
        self.stroke_ids = sentence_dict["stroke_ids"]

    def _get_match_dict_sentence(self, match_dict):
        """
        根据匹配的结果，确定多写或者少写的笔划
        """
        extra_ids = match_dict['extra_ids']
        sentence_dict = {}
        assert len(extra_ids) > 0, "只有笔画数量不等的时候，才会获取对应评语"
        sentence_dict["stroke_ids"] = extra_ids
        sentence_dict["sentence"] = ['笔画数量多了，多写了{}笔'.format(len(extra_ids)),
                                     '笔画写多了，请注意不要填笔']
        return sentence_dict

    def _get_simple_text(self):
        return '写多了'
        

class StrokesLessDesc(DescribeElement):

    def __init__(self, match_dict):
        self._get_sentences(match_dict)
        super(StrokesLessDesc, self).__init__("less_strokes", self.sentences, stroke_ids=self.stroke_ids)

    def _get_sentences(self, match_dict):
        sentence_dict = self._get_match_dict_sentence(match_dict)
        self.sentences = sentence_dict["sentence"]
        self.stroke_ids = sentence_dict["stroke_ids"]

    def _get_match_dict_sentence(self, match_dict):
        """
        根据匹配的结果，确定多写或者少写的笔划
        """
        lack_ids = match_dict['lack_ids']
        lack_names = match_dict['lack_names']
        sentence_dict = {}
        assert len(lack_ids) > 0, "只有笔画数量不等的时候，才会获取对应评语"
        if len(lack_ids) > 1:
            sentence_dict["stroke_ids"] = lack_ids
            sentence_dict["sentence"] = ['笔画数量少了，少写了{}笔'.format(len(lack_ids)),
                                         '笔画写少了，请注意不要漏笔']
        elif len(lack_ids) == 1:
            sentence_dict["stroke_ids"] = lack_ids
            sentence_dict["sentence"] = ['笔画数量少了，少写了第{}笔{}'.format(lack_ids[0] + 1, lack_names[0]),
                                         '笔画写少了，请注意不要漏笔']
        return sentence_dict

    def _get_simple_text(self):
        return '写少了'


class PerorationElement(CorpusElement):

    def __init__(self, title, sentences):
        temp_idx = random.randint(0, len(sentences) - 1)
        labels = {'temp_idx': temp_idx}
        self.sentence = sentences[temp_idx]
        super(PerorationElement, self).__init__(title, **labels)

    def _get_text(self):
        return self.sentence


class NegativePero(PerorationElement):

    def __init__(self):
        sentences = [
            '多对照下书写示范吧',
            '细节上还有进步空间哦',
            '还需多加练习哦',
            '再勤加练习，能写得更好哦'
        ]
        super(NegativePero, self).__init__('neg_aux', sentences)

    def _get_simple_text(self):
        return '有待提升'


class PositiveEnsemblePero(PerorationElement):

    def __init__(self):
        sentences = [
            '字面大小恰当，占格正确，很棒噢',
        ]
        super(PositiveEnsemblePero, self).__init__('pos_ense_pero', sentences)

    def _get_simple_text(self):
        return '占格正确'

class PositiveStrokeNumPero(PerorationElement):

    def __init__(self):
        sentences = [
            '笔画数正确，很棒噢',
        ]
        super(PositiveStrokeNumPero, self).__init__('pos_stro_num_pero', sentences)

    def _get_simple_text(self):
        return '笔画数正确'

class PositiveStructurePero(PerorationElement):

    def __init__(self):
        sentences = [
            '字迹工整，结构合理，很不错噢',
        ]
        super(PositiveStructurePero, self).__init__('pos_stru_pero', sentences)

    def _get_simple_text(self):
        return '结构合理'


class PositiveStrokeRelationPero(PerorationElement):

    def __init__(self):
        sentences = [
            '书写规范，笔画关系把握准确，很棒哦',
        ]
        super(PositiveStrokeRelationPero, self).__init__('pos_stro_rel_pero', sentences)

    def _get_simple_text(self):
        return '书写规范'


class PositiveStrokePero(PerorationElement):

    def __init__(self):
        sentences = [
            '笔画写得很标准，不错哦',
        ]
        super(PositiveStrokePero, self).__init__('pos_stro_pero', sentences)

    def _get_simple_text(self):
        return '笔画标准'


class PositiveOrderPero(PerorationElement):

    def __init__(self):
        sentences = [
            '笔顺书写正确，很棒哦'
        ]
        super(PositiveOrderPero, self).__init__('pos_order_pero', sentences)

    def _get_simple_text(self):
        return '笔顺正确'


if __name__ == '__main__':

    pass