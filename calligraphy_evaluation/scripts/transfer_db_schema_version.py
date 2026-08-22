

from calligraphy_evaluation.functions.preprocess import Evaluation, EvalResult, EvalFeature, EvalMeta


class TransferUserWritingSchema20230630(object):

    def __call__(self, record_old):
        eval_data = record_old.pop('eval_data')
        labels, metric = self.trans_eval_data(eval_data)
        meta = eval_data['meta'] if eval_data else None
        record_old['labels'] = labels
        record_old['metric'] = metric
        record_old['meta'] = meta
        return record_old

    def trans_eval_data(self, eval_data):
        if eval_data:
            evaluation = Evaluation()
            evaluation.update_ensemble(self._trans_ensemble(eval_data['ensemble']))
            evaluation.update_component(self._trans_component(eval_data['components']))
            evaluation.update_structure(self._trans_relations(eval_data['relations']))
            evaluation.update_stroke(self._trans_strokes(eval_data['strokes']))
            evaluation.update_strokes_relation(self._trans_strokes_relation(eval_data['stroke_relations']))
            labels = evaluation.visit_labels
            metric = evaluation.visit_metric
            return labels, metric
        else:
            return None, None

    @staticmethod
    def _trans_ensemble(ensemble):
        metric = {
            k: ensemble[k] for k in ['distance', 'delta_h', 'delta_w', 'delta_area']
        }
        metric['struct_corr_label'] = ensemble['struct_corr']
        labels = {
            k: ensemble[k] for k in ['pos_label', 'shape_label']
        }
        labels['name'] = ensemble['label']
        result = EvalResult(metric=metric, labels=labels)
        return result

    @staticmethod
    def _trans_component(components):
        results = []
        for component in components:
            metric = {
                k: component[k] for k in ['distance', 'delta_h', 'delta_w', 'delta_area']
            }
            labels = {
                k: component[k] for k in ['pos_label', 'shape_label']
            }
            labels['name'] = component['label']
            labels['idx'] = component['idx']
            results.append(EvalResult(metric=metric, labels=labels))
        return EvalResult(sub=results)

    @staticmethod
    def _trans_relations(relations):
        results = []
        for relation in relations:
            metric = {
                k: relation[k] for k in ['included_radian', 'delta_dist', 'delta_mv']
            }
            labels = {
                k: relation[k] for k in ['rotation_label', 'dist_label', 'mv_direct', 'exchanged']
            }
            labels['name'] = tuple(relation['label'])
            labels['idx'] = tuple(relation['idx'])
            results.append(EvalResult(metric=metric, labels=labels))
        return EvalResult(sub=results)

    @staticmethod
    def _trans_strokes(strokes):
        results = []
        for stroke in strokes:
            sub_results = []
            for frag in stroke['frags']:
                metric = {
                    k: frag[k] for k in ['included_radian', 'delta_curv', 'delta_ratio']
                }
                labels = {
                    k: frag[k] for k in ['rotation_label', 'curv_label', 'ratio_label']
                }
                labels['src_idx'] = frag['src_idx']
                labels['idx'] = frag['idx']
                sub_results.append(EvalResult(metric=metric, labels=labels))
            metric = {
                k: stroke[k] for k in ['delta_len', 'std_len']
            }
            metric['included_radian'] = stroke['pos']['included_radian']
            metric['delta_mv'] = stroke['pos']['delta_mv']
            metric['delta_dist'] = 0.
            labels = {}
            labels['idx'] = stroke['idx']
            labels['name'] = stroke['label']
            labels['len_label'] = stroke['len_label']
            labels['head_label'] = stroke['tip_status'][0]
            labels['rear_label'] = stroke['tip_status'][1]
            labels['match_status'] = stroke['match_status']
            labels['rotation_label'] = stroke['pos']['rotation_label']
            labels['mv_label'] = stroke['pos']['mv_label']
            labels['dist_label'] = None
            results.append(EvalResult(metric=metric, labels=labels, sub=sub_results))
        return EvalResult(sub=results)

    def _trans_strokes_relation(self, stroke_relations):
        if stroke_relations:
            relations = [EvalResult(labels=labels) for labels in stroke_relations['err_records']]
            metric = {'delta_rel': stroke_relations['delta_rel']}
            return EvalResult(metric=metric, sub=relations)
        else:
            return None


if __name__ == '__main__':
    import asyncio
    from calligraphy_evaluation.resource.dynamic.databases import UserCharRecordDatabases as UserCharRecordDatabasesOld
    from user_writing_conn.resource.dynamic.databases import UserCharRecordDatabases as UserCharRecordDatabases

    tuwdb = TransferUserWritingSchema20230630()

    user_writing_db = UserCharRecordDatabasesOld()
    loop = asyncio.get_event_loop()

    record = loop.run_until_complete(user_writing_db.get('6491218e025461bb032c3f45'))
    print(record)
    print(tuwdb(record))
