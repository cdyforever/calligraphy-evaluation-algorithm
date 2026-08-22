""" 几种保存测评结果的数据结构
    1. Evaluation: Evaluator的返回，表示一个完整的评测结果；包含几种EvalResult
    2. EvalResult: 某一项的评测结果；包含labels评测标签、metric评测数值、sub子项EvalResult列表
    3. EvalMessage: 用于载入DB的评测记录，转换为Evaluation便于模块处理

    作者：陈禹
    创建日期：09/13/2023
"""
from calligraphy_evaluation.functions.preprocess.custom_type.feature import EvalMeta


class EvalResult(object):

    def __init__(self, metric: dict = None, labels: dict = None, sub: list = []):
        self._metric = metric
        self._labels = labels
        self._sub = sub

    def __call__(self):
        return {
            'metric': self.metric,
            'labels': self.labels,
            'sub': [er() for er in self.sub if isinstance(er, EvalResult)]
        }

    @property
    def visit_metric(self):
        return {'metric': self.metric,
                'sub_metric': [er.visit_metric for er in self.sub if isinstance(er, EvalResult)]
                }

    @property
    def visit_labels(self):
        return {'labels': self.labels,
                'sub_labels': [er.visit_labels for er in self.sub if isinstance(er, EvalResult)]
                }

    @property
    def metric(self):
        return self._metric

    @property
    def labels(self):
        return self._labels

    @property
    def sub(self):
        return self._sub


class Evaluation(object):
    """ 用于整合评测数值 """

    def __init__(self):
        self._ensemble = None
        self._component = None
        self._structure = None
        self._stroke = None
        self._strokes_relation = None
        self._inter_strokes = None
        self._order = None
        self._meta = None

    def __call__(self):
        return {
            'ensemble': self.ensemble,
            'component': self.component,
            'structure': self.structure,
            'stroke': self.stroke,
            'strokes_relation': self.strokes_relation,
            'inter_strokes': self.inter_strokes,
            'order': self.order,
            'meta': self.meta,
        }

    @property
    def visit_metric(self):
        return {
            'ensemble': self._visit_metric(self._ensemble),
            'component': self._visit_metric(self._component),
            'structure': self._visit_metric(self._structure),
            'stroke': self._visit_metric(self._stroke),
            'strokes_relation': self._visit_metric(self._strokes_relation),
            'inter_strokes': self._visit_metric(self._inter_strokes),
            'order': self._visit_metric(self._order)
        }

    @property
    def visit_labels(self):
        return {
            'ensemble': self._visit_labels(self._ensemble),
            'component': self._visit_labels(self._component),
            'structure': self._visit_labels(self._structure),
            'stroke': self._visit_labels(self._stroke),
            'strokes_relation': self._visit_labels(self._strokes_relation),
            'inter_strokes': self._visit_labels(self._inter_strokes),
            'order': self._visit_labels(self._order)
        }

    @property
    def ensemble(self):
        return self._parse(self._ensemble)

    @property
    def component(self):
        return self._parse(self._component)

    @property
    def structure(self):
        return self._parse(self._structure)

    @property
    def stroke(self):
        return self._parse(self._stroke)

    @property
    def strokes_relation(self):
        return self._parse(self._strokes_relation)

    @property
    def inter_strokes(self):
        return self._parse(self._inter_strokes)

    @property
    def order(self):
        return self._parse(self._order)

    @property
    def meta(self):
        return self._meta()

    @staticmethod
    def _parse(results):
        if results is None:
            return None
        elif isinstance(results, EvalResult):
            return results()
        else:
            if not isinstance(results, list):
                results = list(results)
            return [r() for r in results if isinstance(r, EvalResult)]

    @staticmethod
    def _visit_labels(results):
        if results is None:
            return None
        elif isinstance(results, EvalResult):
            return results.visit_labels
        else:
            if not isinstance(results, list):
                results = list(results)
            return [r.visit_labels for r in results if isinstance(r, EvalResult)]

    @staticmethod
    def _visit_metric(results):
        if results is None:
            return None
        elif isinstance(results, EvalResult):
            return results.visit_metric
        else:
            if not isinstance(results, list):
                results = list(results)
            return [r.visit_metric for r in results if isinstance(r, EvalResult)]

    def update_ensemble(self, data: EvalResult):
        self._ensemble = data

    def update_component(self, data: EvalResult):
        self._component = data

    def update_structure(self, data: EvalResult):
        self._structure = data

    def update_stroke(self, data: EvalResult):
        self._stroke = data

    def update_strokes_relation(self, data: EvalResult):
        self._strokes_relation = data

    def update_inter_strokes(self, data: EvalResult):
        self._inter_strokes = data

    def update_order(self, data: EvalResult):
        self._order = data

    def update_meta(self, meta):
        self._meta = meta


class EvalMessage(object):
    """ 加载用户书写记录 """

    def __init__(self, char_id, score, num_star, invalid_label, order_label, labels=None, metric=None, meta=None, comment=None):
        self._char_id = char_id
        self._labels = labels
        self._metric = metric
        self._meta = meta
        self._score = score
        self._num_star = num_star
        self._comment = comment
        self._invalid_label = invalid_label
        self._order_label = order_label

    def __call__(self, *args, **kwargs):
        result = {
            'char_id': self._char_id,
            'labels': self._labels,
            'metric': self._metric,
            'meta': self.meta,
            'score': self._score,
            'num_star': self._num_star,
            'comment': self._comment,
            'invalid_label': self._invalid_label,
            'order_label': self._order_label,
        }
        return result

    def to_evaluation(self):
        evaluation = Evaluation()
        evaluation.update_ensemble(_to_eval_result(self._metric['ensemble'], self._labels['ensemble']))
        evaluation.update_component(_to_eval_result(self._metric['component'], self._labels['component']))
        evaluation.update_stroke(_to_eval_result(self._metric['stroke'], self._labels['stroke']))
        evaluation.update_structure(_to_eval_result(self._metric['structure'], self._labels['structure']))
        evaluation.update_strokes_relation(_to_eval_result(self._metric['strokes_relation'], self._labels['strokes_relation']))
        evaluation.update_inter_strokes(_to_eval_result(self._metric['inter_strokes'], self._labels['inter_strokes']))
        evaluation.update_order(_to_eval_result(self._metric['order'], self._labels['order']))
        meta = EvalMeta(
            cchar_name=self._meta.get('cchar_name'),
            comps_name=self._meta.get('comps_name'),
            strokes_name=self._meta.get('strokes_name'),
            structure_name=self._meta.get('structure_name'),
            components=self._meta.get('components')
        )
        evaluation.update_meta(meta)
        return evaluation

    @property
    def char_id(self):
        return self._char_id

    @property
    def labels(self):
        return self._labels

    @property
    def metric(self):
        return self._metric

    @property
    def meta(self):
        return self._meta

    @property
    def score(self):
        return self._score

    @property
    def num_star(self):
        return self._num_star

    @property
    def comment(self):
        return self._comment

    @property
    def invalid_label(self):
        return self._invalid_label

    @property
    def order_label(self):
        return self._order_label


def _to_eval_result(visit_metric, visit_labels):
    metric, labels = None, None
    sub_metric, sub_labels = None, None
    if visit_metric:
        metric, sub_metric = visit_metric['metric'], visit_metric['sub_metric']
    if visit_labels:
        labels, sub_labels = visit_labels['labels'], visit_labels['sub_labels']
    if sub_metric and sub_labels:
        sub = [_to_eval_result(vm, vl) for vm, vl in zip(sub_metric, sub_labels)]
    else:
        sub = []
    return EvalResult(metric=metric, labels=labels, sub=sub)
