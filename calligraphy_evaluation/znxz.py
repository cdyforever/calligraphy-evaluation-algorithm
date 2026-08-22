""" 智能写字业务接口
    包含：
        1. 控笔书写评测
        2. 学习报告
        3. 班级问题数量统计
    作者：陈禹
    日期：02/15/2023
"""
from calligraphy_evaluation.functions.eval import GetComProblems, GetRadarScore
from calligraphy_evaluation.functions.preprocess import EvalMessage

from collections import defaultdict


class SummarizeBatchResults(object):

    def __init__(self):
        self.get_com_problems = GetComProblems()
        self.get_radar_score = GetRadarScore()

    def __call__(self, emsgs: list):
        """ 概括批量样本评测情况 """
        com_problems, greatest_progress = self.get_com_problems(emsgs)
        radar_score = self.get_radar_score(emsgs)
        summary = {
            'problems': com_problems,
            'progress': greatest_progress,
            'radar': radar_score
        }
        return summary


class CountBatchProblems(object):

    def __init__(self):
        self.summarize_batch_results = SummarizeBatchResults()

    def __call__(self, emsgs: list):
        """ 统计批量样本问题数 """
        summary = self.summarize_batch_results(emsgs)
        return self._cnt_problems(summary)

    @staticmethod
    def _cnt_problems(summary):
        problems = summary['problems']
        result = list()
        for prob in problems:
            char_id = prob['char_id']
            prob_items = defaultdict(set)
            for k in ['ensemble', 'structure', 'strokes']:
                for item in prob[k]:
                    text = ''.join(item['simple_text'])
                    ids = item['ids']
                    for i in ids:
                        prob_items[text].add(i)
            prob_items = [{'text': k, 'cnt': len(v)} for k, v in prob_items.items()]
            result.append({'char_id': char_id, 'items': prob_items})
        return result


def fetch_emsg(record):
    emsg = EvalMessage(
        char_id=record['char_id'], labels=record['labels'], metric=record['metric'], meta=record['meta'],
        score=record['score'], num_star=record['num_star'], order_label=record['order_label'], comment=record['text'],
        invalid_label=record['invalid_label'])
    return emsg
