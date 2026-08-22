""" 总体评价模块
    概括批量结果中常见问题，指明问题对应的样本

    总体得分模块
    返回的结果用于绘制五边形(四边形)
    返回当前作业按文字的总体得分情况
    返回的每个文字的属性有: stroke_num_score, order_score, ensemble_score, structure_score, stroke_score

    作者：陈国栋
    创建日期：09/13/2022
    修改日期：
    09/27/2022 陈禹
    09/14/2023 陈禹（添加笔画关系问题统计）
"""
from calligraphy_evaluation.functions.eval import Commentator
from calligraphy_evaluation.functions.preprocess import EvalMessage
from calligraphy_evaluation.functions.label import INVALID_TYPE
from calligraphy_evaluation.functions.utils.check_type import check_list_type

from collections import defaultdict
import numpy as np

# TODO:
N_TOP = 5  # 大类下的建议数量
N_MIN = 3  # 共性问题最小样本数


class AllProblems(object):

    def __init__(self):
        self.base_routes = [['order'],
                            ['invalid'],
                            ['ensemble'],
                            ['structure', 'components'],
                            ['structure', 'relations'],
                            ['strokes_relation'],
                            ['strokes']]
        self.filter_lt = {
            'ensemble': ['struct_corr_label'],
            'strokes': ['head_label', 'rear_label'],
        }
        self.records = self._initialize_records()
        self._top = defaultdict(list)

        self.n_top = N_TOP
        self.n_min = N_MIN

    def _initialize_records(self):
        records = dict()
        for base_route in self.base_routes:
            cur_tree = records
            i = 0
            while i < len(base_route):
                cur_tree.setdefault(base_route[i], dict())
                cur_tree = cur_tree[base_route[i]]
                i += 1
        return records

    def push_invalid(self, idx, lt):
        self.records['invalid'].setdefault(lt, list())
        self.records['invalid'][lt].append(idx)

    def push_order(self, idx, lt):
        self.records['order'].setdefault(lt, list())
        self.records['order'][lt].append(idx)

    def push_ensemble(self, idx, lt, lv):
        if lt not in self.filter_lt['ensemble'] and lv is not None:
            self.records['ensemble'].setdefault(lt, dict())
            self.records['ensemble'][lt].setdefault(lv, list())
            self.records['ensemble'][lt][lv].append(idx)

    def push_component(self, idx, i, lt, lv):
        if lv is not None:
            self.records['structure']['components'].setdefault(i, dict())
            self.records['structure']['components'][i].setdefault(lt, dict())
            self.records['structure']['components'][i][lt].setdefault(lv, list())
            self.records['structure']['components'][i][lt][lv].append(idx)

    def push_relation(self, idx, i, lt, lv):
        if lv is not None:
            self.records['structure']['relations'].setdefault(i, dict())
            self.records['structure']['relations'][i].setdefault(lt, dict())
            self.records['structure']['relations'][i][lt].setdefault(lv, list())
            self.records['structure']['relations'][i][lt][lv].append(idx)

    def push_stroke_relation(self, idx, i, lt):
        self.records['strokes_relation'].setdefault(i, dict())
        self.records['strokes_relation'][i].setdefault(lt, list())
        self.records['strokes_relation'][i][lt].append(idx)

    def push_stroke(self, idx, i, lt, lv):
        if lt not in self.filter_lt['strokes'] and lv is not None:
            self.records['strokes'].setdefault(i, dict())
            self.records['strokes'][i].setdefault(lt, dict())
            self.records['strokes'][i][lt].setdefault(lv, list())
            self.records['strokes'][i][lt][lv].append(idx)

    def push_frag(self, idx, i, j, lt, lv):
        if lv is not None:
            self.records['strokes'].setdefault(i, dict())
            stroke_record = self.records['strokes'][i]
            stroke_record.setdefault('frags', dict())
            stroke_record['frags'].setdefault(j, dict())
            stroke_record['frags'][j].setdefault(lt, dict())
            stroke_record['frags'][j][lt].setdefault(lv, list())
            stroke_record['frags'][j][lt][lv].append(idx)

    @property
    def top(self):
        for base_route in self.base_routes:
            base_tree = self.records
            for sub_rt in base_route:
                base_tree = base_tree[sub_rt]
            routes, seqs = self._dfs(base_route, base_tree)

            rc = []
            for route, seq in list(zip(routes, seqs)):
                if route[0] == 'invalid' or route[0] == 'order':
                    rc.append((route, seq))
                elif len(seq) >= self.n_min:
                    rc.append((route, seq))

            # 对于无效书写轨迹，区分原因（错别字/笔画数不对）
            if base_route[0] == 'invalid':
                for idx, (route, seq) in enumerate(rc):
                    top_type = '_'.join([route[0], route[1]])
                    self._top[top_type] = rc[idx: idx + 1]
            else:
                top_type = base_route[0]
                if top_type == 'structure':
                    self._top[top_type] += find_tops(rc, self.n_top)
                else:
                    self._top[top_type] = find_tops(rc, self.n_top)
        return self._top

    def _dfs(self, route: list, tree):
        all_routes, all_seqs = [], []
        if isinstance(tree, dict):
            for node, sub_tree in tree.items():
                cur_route = route + [node]
                routes, seqs = self._dfs(cur_route, sub_tree)
                all_routes.extend(routes)
                all_seqs.extend(seqs)
            return all_routes, all_seqs
        else:
            seq = tree
            return [route], [seq]


class RadarScore(object):

    def __init__(self):
        self.record = {
            "stroke_num_correct": list(),
            "order_correct": list(),
            "ensemble_score": list(),
            "structure_score": list(),
            "stroke_score": list()
        }
        self.score = {
            "stroke_num": None,
            "order": None,
            "ensemble": None,
            "structure": None,
            "stroke": None
        }

    def __call__(self):
        return self.score

    def push_eval_msg(self, eval_msg):
        score = eval_msg.score
        invalid_label = eval_msg.invalid_label
        if invalid_label == INVALID_TYPE["more_strokes"] or invalid_label == INVALID_TYPE["less_strokes"]:
            self.record["stroke_num_correct"].append(0)
        elif invalid_label == INVALID_TYPE["none"]:
            self.record["stroke_num_correct"].append(1)
            self.record["ensemble_score"].append(score["ensemble"])
            if score["structure"] is not None:
                self.record["structure_score"].append(score["structure"])
            self.record["stroke_score"].append(score["stroke"])
            order = eval_msg.labels['order']
            # 兼容旧数据：order为None时表示笔顺无误
            if order is None:
                self.record["order_correct"].append(1)
            else:
                if order['labels'].get('idx'):
                    self.record["order_correct"].append(0)
                else:
                    self.record["order_correct"].append(1)
        self._update_score()

    def _update_score(self):
        self.score["stroke_num"] = self.get_avg(self.record["stroke_num_correct"])
        self.score["order"] = self.get_avg(self.record["order_correct"])
        self.score["ensemble"] = self.get_avg(self.record["ensemble_score"])
        self.score["structure"] = self.get_avg(self.record["structure_score"])
        self.score["stroke"] = self.get_avg(self.record["stroke_score"])

    @staticmethod
    def get_avg(values):
        avg = np.mean(np.array(values)) if len(values) else None
        return avg


# TODO: 重构，使用Evaluation作为入参
class GetComProblems(object):
    """ 找到每种字的共性问题，给出评语并指出对应样本索引 """

    def __init__(self):
        self.ct = Commentator()
        self.suggest_func = {
            'invalid': self.ct.suggest_validity,
            'struct_corr': self.ct.suggest_struct_corr,
            'order': self.ct.suggest_order,
            'ensemble': self.ct.suggest_ensemble,
            'component': self.ct.suggest_component,
            'relation': self.ct.suggest_relation,
            'stroke_relation': self.ct.suggest_stroke_rel,
            'stroke': self.ct.suggest_stroke,
            'frag': self.ct.suggest_frag,
        }

    def __call__(self, emsgs):
        """ 输入：
                eval_msgs: 评测结果消息EvalMessage列表，每一项代表一个评测样本
            返回:
                summary_by_char_id: 概括每种字出现的共性问题
                    invalid: 书写错误
                    ensemble: 整体问题
                    structure: 结构问题
                    strokes: 笔划问题
        """
        if not isinstance(emsgs, list):
            emsgs = [emsgs]
        assert check_list_type(emsgs, EvalMessage), 'All input types must be Evaluation!'

        # 绑定输入时的顺序，返回时按此顺序标注样本
        self.all_emsgs = [(i, eval_msg) for i, eval_msg in enumerate(emsgs)]
        emsgs_by_char_id = self._group_by_char_id(self.all_emsgs)
        gp_by_char_id = self._get_greatest_progress(emsgs_by_char_id)

        problems_comment_by_char_id = []
        for char_id, sub_emsgs in emsgs_by_char_id.items():
            comment = self._get_problems_comment(sub_emsgs)
            comment['char_id'] = char_id
            problems_comment_by_char_id.append(comment)
        return problems_comment_by_char_id, gp_by_char_id

    def _get_greatest_progress(self, items_by_char_id):
        gp_by_char_id = []
        for char_id, items in items_by_char_id.items():
            delta_score, ids = self._find_greatest_progress(items)
            if delta_score is not None:
                gp_by_char_id.append((char_id, ids, delta_score))
        if len(gp_by_char_id) > 0:
            char_id, ids, delta_score = sorted(gp_by_char_id, key=lambda x: x[-1])[-1]
        else:
            char_id, ids, delta_score = None, None, None
        gp = {'char_id': char_id, 'ids': ids, 'delta_score': delta_score}
        return gp

    @staticmethod
    def _find_greatest_progress(items):
        valid_seq = []
        score_seq = []
        for idx, (_, emsg) in enumerate(items):
            if emsg.score is not None:
                valid_seq.append(idx)
                score_seq.append(emsg.score['total'])
        if len(score_seq) > 0:
            min_idx = np.argmin(score_seq)
            max_idx = np.argmax(score_seq)
            delta_score = score_seq[max_idx] - score_seq[min_idx]
            ids = (items[valid_seq[min_idx]][0], items[valid_seq[max_idx]][0])
            return delta_score, ids
        else:
            return None, None

    def _get_problems_comment(self, emsgs):
        top_problems = self._get_top_problems(emsgs)
        com_problem = {}
        for pt, problems in top_problems.items():
            com_problem[pt] = []
            for route, ids in problems:
                std_emsg = self.all_emsgs[ids[0]]  # 由于ids表示的item都有相同问题，任取一个用于提取评语
                suggest_type, suggest_input = self._parse_route(route, std_emsg)
                func = self.suggest_func[suggest_type]
                suggest = func(**suggest_input)
                if suggest is not None:  # 无文本则不需要归纳
                    # 对于独体字，不评价部件
                    _, eval_msg = std_emsg
                    if suggest_type == 'component' and len(eval_msg.labels['component']['sub_labels']) <= 1:
                        continue
                    # 将结构正确性归为structure
                    if suggest_type == 'struct_corr':
                        com_problem['structure'].append(
                            {'text': suggest['text'], 'simple_text': suggest['simple_text'],
                             'hash_key': suggest['hash_key'], 'ids': ids})
                    else:
                        com_problem[pt].append(
                            {'text': suggest['text'], 'simple_text': suggest['simple_text'],
                             'hash_key': suggest['hash_key'], 'ids': ids})
        return com_problem

    def _get_top_problems(self, items):
        aps = AllProblems()
        invalid, items = self._separate_invalid_items(items)
        self._push_invalid(aps, invalid)
        self._push_valid(aps, items)
        return aps.top

    @staticmethod
    def _group_by_char_id(items):
        items_by_char_id = defaultdict(list)
        for item in items:
            idx, eval_msg = item
            char_id = eval_msg.char_id
            items_by_char_id[char_id].append(item)
        return items_by_char_id

    @staticmethod
    def _separate_invalid_items(items):
        """ 分离错误样本 """
        invalid = {'ocr': [], 'more_strokes': [], 'less_strokes': []}
        remain = []
        for item in items:
            idx, eval_msg = item
            if eval_msg.invalid_label == INVALID_TYPE['ocr']:
                invalid['ocr'].append(item)
            elif eval_msg.invalid_label == INVALID_TYPE['more_strokes']:
                invalid['more_strokes'].append(item)
            elif eval_msg.invalid_label == INVALID_TYPE['less_strokes']:
                invalid['less_strokes'].append(item)
            else:
                remain.append(item)
        return invalid, remain

    @staticmethod
    def _push_invalid(aps, invalid):
        for label, items in invalid.items():
            for idx, eval_msg in items:
                aps.push_invalid(idx, label)

    def _push_valid(self, aps, items):
        for item in items:
            self._push_order(aps, item)
            self._push_ensemble(aps, item)
            self._push_structure(aps, item)
            self._push_strokes(aps, item)
            self._push_strokes_relation(aps, item)

    @staticmethod
    def _push_order(aps, item):
        idx, eval_msg = item
        order_label = eval_msg.labels['order']
        if order_label:
            order_idx = order_label['labels']['idx']
            if order_idx:
                user_idx, std_idx = order_idx
                aps.push_order(idx, std_idx)

    @staticmethod
    def _push_ensemble(aps, item):
        idx, eval_msg = item
        ensemble_label = eval_msg.labels['ensemble']
        for lt, lv in ensemble_label['labels'].items():
            if lt.endswith('_label'):
                aps.push_ensemble(idx, lt, lv)

    def _push_structure(self, aps, item):
        idx, eval_msg = item
        is_corr_struct = eval_msg.labels['ensemble']['labels'].get('struct_corr_label')
        # 当结构不正确时，不再考虑部件和部件关系评价
        if not is_corr_struct:
            aps.push_ensemble(idx, 'struct_corr_label', is_corr_struct)
        else:
            self._push_components(aps, item)
            self._push_relations(aps, item)

    @staticmethod
    def _push_components(aps, item):
        idx, eval_msg = item
        component_label = eval_msg.labels['component']
        for i, comp_label in enumerate(component_label['sub_labels']):
            for lt, lv in comp_label['labels'].items():
                if lt.endswith('_label'):
                    aps.push_component(idx, i, lt, lv)

    @staticmethod
    def _push_relations(aps, item):
        idx, eval_msg = item
        relation_label = eval_msg.labels['structure']
        for rela_label in relation_label['sub_labels']:
            i = tuple(rela_label['labels']['idx'])
            for lt, lv in rela_label['labels'].items():
                if lt.endswith('_label'):
                    aps.push_relation(idx, i, lt, lv)

    @staticmethod
    def _push_strokes_relation(aps, item):
        idx, eval_msg = item
        strokes_relation_label = eval_msg.labels['strokes_relation']
        if strokes_relation_label:
            for stro_rela_label in strokes_relation_label['sub_labels']:
                labels = stro_rela_label['labels']
                i = tuple(labels['idx'])
                lt = (labels['s_label'], labels['u_label'])
                aps.push_stroke_relation(idx, i, lt)

    def _push_strokes(self, aps, item):
        idx, eval_msg = item
        stroke_label = eval_msg.labels['stroke']
        for i, stro_label in enumerate(stroke_label['sub_labels']):
            for lt, lv in stro_label['labels'].items():
                if lt.endswith('_label'):
                    aps.push_stroke(idx, i, lt, lv)
            if len(stro_label['sub_labels']) != 1:
                self._push_frags(aps, item, i)

    @staticmethod
    def _push_frags(aps, item, i):
        idx, eval_msg = item
        fragment_label = eval_msg.labels['stroke']['sub_labels'][i]
        for j, frag_label in enumerate(fragment_label['sub_labels']):
            for lt, lv in frag_label['labels'].items():
                if lt.endswith('_label'):
                    aps.push_frag(idx, i, j, lt, lv)

    @staticmethod
    def _parse_route(route, emsg):
        _, emsg = emsg
        labels, meta = emsg.labels, emsg.meta
        # structure为包含了多个评价维度
        route = route[1:] if route[0] == 'structure' else route
        root = route[0]
        suggest_input, suggest_type = {}, None
        if root == 'order':
            suggest_type = 'order'
            suggest_input = {'order_label': labels['order']['labels'], 'meta': meta}
        elif root == 'ensemble':
            _, lt, lv = route
            if lt == 'struct_corr':
                suggest_type = 'struct_corr'
                suggest_input = {'ensemble_label': labels['ensemble']['labels'], 'meta': meta}
            else:
                suggest_type = 'ensemble'
                suggest_input = {'ensemble_label': labels['ensemble']['labels']}
        elif root == 'components':
            _, i, lt, lv = route
            suggest_type = 'component'
            suggest_input = {'component_label': labels['component']['sub_labels'][i]['labels'], 'labels_type': [lt]}
        elif root == 'relations':
            _, i, lt, lv = route
            suggest_type = 'relation'
            sl = match_i(labels['structure']['sub_labels'], i)
            suggest_input = {'relation_label': sl['labels'], 'labels_type': [lt]}
        elif root == 'strokes_relation':
            _, i, lt = route
            suggest_type = 'stroke_relation'
            sl = match_i(labels['strokes_relation']['sub_labels'], i)
            suggest_input = {'stroke_relation_label': sl['labels'], 'meta': meta}
        elif root == 'strokes':
            if 'frags' not in route:
                _, i, lt, lv = route
                suggest_type = 'stroke'
                suggest_input = {'stroke_label': labels['stroke']['sub_labels'][i]['labels'], 'labels_type': [lt], 'stroke_idx': i}
            else:
                _, i, _, j, lt, lv = route
                suggest_type = 'frag'
                stroke_label = labels['stroke']['sub_labels'][i]
                suggest_input = {'frag_label': stroke_label['sub_labels'][j]['labels'], 'stroke_label': stroke_label['labels'], 'labels_type': [lt], 'stroke_idx': i, 'add_sub': True}
        elif root == 'invalid':
            _, lt = route
            suggest_type = 'invalid'
            suggest_input = {'invalid_label': INVALID_TYPE[lt]}
        return suggest_type, suggest_input


def match_i(sub_labels, i):
    for sub_label in sub_labels:
        if tuple(sub_label['labels']['idx']) == i:
            return sub_label
    return None


def find_tops(problems, top_k: int):
    top_problems = sorted(problems, key=lambda x: -len(x[1]))
    top_problems = top_problems[: top_k]
    return top_problems


class GetRadarScore(object):
    """
    获取单份作业的雷达图信息
    """
    def __init__(self):
        self.CHAR_LABEL = 'char_id'
        self.APP_LABEL = 'app_labels'
        self.INVALID_LABEL = 'invalid'
        self.get_radar_text = GetRadarText()

    def __call__(self, eval_msgs):
        radar_score = RadarScore()
        for eval_msg in eval_msgs:
            radar_score.push_eval_msg(eval_msg)
        score = radar_score()
        text = self.get_radar_text(score)
        return {'score': score, 'text': text}


class GetRadarText(object):

    def __init__(self):
        # TODO: 此处阈值应与N_MIN关联，而不是直接设置
        self.t = {
            'stroke_num': [1, 0.90, 0],
            'order': [1, 0.90, 0],
            'ensemble': [1, 0.8, 0.6, 0],
            'structure': [1, 0.8, 0.6, 0],
            'stroke': [1, 0.8, 0.6, 0]
        }
        self.texts = {
            'stroke_num': ['笔画数正确', '不要填笔或漏笔'],
            'order': ['笔顺正确', '要注意笔顺规范'],
            'ensemble': ['大小准确，位置适中', '要注意整字的占格', '整字大小要适当，位置要居中'],
            'structure': ['结构协调', '要注意汉字结构', '结构要规范，多观察例字'],
            'stroke': ['笔画规范', '笔画可以写得更好', '笔画书写要规范']
        }
        self.keys = ['stroke_num', 'order', 'ensemble', 'structure', 'stroke']
        self.n_sent = 2

    def __call__(self, score_dict: dict):
        positive_texts = []
        negative_texts = []
        for key in self.sort_keys(score_dict):
            i, text = self.get_single_text(score_dict[key], self.texts[key], self.t[key])
            if i == 0:
                positive_texts.append(text)
            else:
                if len(negative_texts) <= self.n_sent:
                    negative_texts.append(text)
        return self.link_texts(positive_texts, negative_texts)

    @staticmethod
    def link_texts(positive_texts, negative_texts):
        text = '；'.join(positive_texts)
        if len(negative_texts):
            if len(text):
                text += '。但是，'
            text += '；'.join(negative_texts)
            text += '，还可以再提高噢！'
        else:
            if len(text):
                text += '，真不错！'
            else:
                text = '未发现有效书写。'
        return text

    def sort_keys(self, score_dict: dict):
        keys_attn = dict()
        for k in self.keys:
            if k in score_dict.keys() and score_dict[k] is not None:
                keys_attn[k] = score_dict[k]
        sorted_keys_attn = sorted(keys_attn.items(), key=lambda x: x[1])
        keys = [key for key, attn in sorted_keys_attn]
        return keys

    @staticmethod
    def get_single_text(score, texts: list, t: list):
        for i, (text, top, down) in enumerate(zip(texts, t[:-1], t[1:])):
            if top >= score >= down:
                return i, text
        return -1, None
