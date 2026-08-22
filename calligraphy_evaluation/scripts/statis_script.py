""" 评价数据统计分析，用于估计boxcox分数转换的参数
    统计每一个评价维度各项差异数值分布情况，及均值和方差
    估计每一个评价维度差异分布通过boxcox方法转换正态分布的参数lambda，及转换后的均值、标准差、最值。用于将差异映射到0-1区间的截断正态分布中
    参考：https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.boxcox.html

    作者：陈禹
    创建日期：07/04/2022
"""
import json
import os
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import boxcox

from calligraphy_evaluation.core import EvaluatePageWriting
from calligraphy_evaluation.functions.label import ADJ_STRUCT, INVALID_TYPE


class EvalResultAnalyzer(object):
    """ 一个用于分析“汉字书写样本集在当前算法下的各项评价数据分布”的工具 """

    def __init__(self, ubins=50, save_dir='../../../scripts_output/statis'):
        self.ec = EvaluatePageWriting()

        self.ensemble_data = {'distance': [], 'delta_h': [], 'delta_w': [], 'delta_area': []}
        self.components_data = {'distance': [], 'delta_h': [], 'delta_w': [], 'delta_area': []}
        self.struct_adj_data = {'included_radian': [], 'delta_dist': [], 'delta_mv': []}
        self.struct_ec_data = {'included_radian': [], 'delta_dist': [], 'delta_mv': []}
        self.strokes_data = {'delta_len': [], 'pos_included_radian': [], 'pos_delta_dist': [], 'pos_delta_mv': []}
        self.segments_data = {'delta_ratio': [], 'delta_curv': [], 'included_radian': []}

        self.score = {'ensemble': [], 'structure': [], 'stroke': [], 'total': []}

        self.ubins = ubins
        self.save_dir = save_dir
        self.tmp_data_path = os.path.join(save_dir, 'statis_tmp.npy')
        os.makedirs(self.save_dir, exist_ok=True)

        self.noise_ratio = 0.015  # 噪声数据比例，用于去除原数据中数据数值最高和最低的部分数据
        self.p_offset = 0.3  # 峰度偏移系数，用于调整分数分布
        self.p_flatten = 1.25  # 峰度扁平系数，用于调整分数分布

    def __call__(self, data_path=None, save_dir=None, same_figure=True):
        """ 绘制评价数据的统计图表，必须先调用parse_json得到评价数据文件(.npy)
            输入：
                data_path: 解析后的评价数据文件路径
                save_dir: 保存目录
                same_figure: True拟合前后数据在同一张图中显示，False分别显示
        """
        data_path = data_path if data_path else self.tmp_data_path
        self._load_data(data_path)
        save_dir = save_dir if save_dir else self.save_dir
        os.makedirs(save_dir, exist_ok=True)
        bc_statis = self.analyze(save_dir, same_figure)
        return bc_statis

    async def parse_json(self, json_dir, save_path=None):
        """ 解析字帖书写轨迹数据集，调用评价算法，将每个字的评价（差异和分数）汇总并保存到指定路径用于数据分析
            输入：
                json_dir: 书写轨迹目录
                save_path: 解析后的评价数据文件保存路径
        """
        save_path = save_path if save_path else self.tmp_data_path
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        for file in tqdm(os.listdir(json_dir)):
            file_path = os.path.join(json_dir, file)
            with open(file_path, 'r') as f:
                app_data = json.load(f)
            for result in await self.ec.run(app_data):
                if result['app_labels']['invalid'] == INVALID_TYPE['none']:
                    self._fetch_eval_data(result['data'])
                    self._fetch_eval_scores(result['score'])

        # 差异取绝对值
        for data in [self.ensemble_data, self.components_data, self.struct_adj_data,
                     self.struct_ec_data, self.strokes_data, self.segments_data, self.score]:
            for key, values in data.items():
                data[key] = np.abs(values)

        self._save_data(save_path)

    def analyze(self, save_dir, same_figure=True):
        """ 将评价数据分布转化为正态分布，保存转化前后分布图，并返转化后的统计量
            输入：
                save_dir: 保存目录
                same_figure: True拟合前后数据在同一张图中显示，False分别显示
            返回：
                bc_statis: 各项差异采样数据集用boxcox拟合后的统计量，包括：lambda、mean、std
        """
        ensemble_grades, bc_ensemble_statis = self.boxcox_fit(self.ensemble_data)
        components_grades, bc_components_statis = self.boxcox_fit(self.components_data)
        struct_adj_grades, bc_struct_adj_statis = self.boxcox_fit(self.struct_adj_data)
        struct_ec_grades, bc_struct_ec_statis = self.boxcox_fit(self.struct_ec_data)
        strokes_grades, bc_strokes_statis = self.boxcox_fit(self.strokes_data)
        segments_grades, bc_segments_statis = self.boxcox_fit(self.segments_data)
        norm_scores, bc_score_statis = self.boxcox_fit(self.score, reverse=False)

        if same_figure:
            self._draw_delta(data_x=self.ensemble_data, data_y=ensemble_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'ensemble_fit.png'))
            self._draw_delta(data_x=self.components_data, data_y=components_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'components_fit.png'))
            self._draw_delta(data_x=self.struct_adj_data, data_y=struct_adj_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'struct_adj_fit.png'))
            self._draw_delta(data_x=self.struct_ec_data, data_y=struct_ec_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'struct_ec_fit.png'))
            self._draw_delta(data_x=self.strokes_data, data_y=strokes_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'strokes_fit.png'))
            self._draw_delta(data_x=self.segments_data, data_y=segments_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'segments_fit.png'))
            self._draw_delta(data_x=self.score, data_y=norm_scores, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'score_fit.png'))
        else:
            self._draw_delta(data_x=self.ensemble_data, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'ensemble_delta.png'))
            self._draw_delta(data_x=self.components_data, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'components_delta.png'))
            self._draw_delta(data_x=self.struct_adj_data, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'struct_adj_delta.png'))
            self._draw_delta(data_x=self.struct_ec_data, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'struct_ec_delta.png'))
            self._draw_delta(data_x=self.strokes_data, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'strokes_delta.png'))
            self._draw_delta(data_x=self.segments_data, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'segments_delta.png'))
            self._draw_delta(data_x=self.score, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'score_delta.png'))

            self._draw_delta(data_x=ensemble_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'ensemble_score.png'))
            self._draw_delta(data_x=components_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'components_score.png'))
            self._draw_delta(data_x=struct_adj_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'struct_adj_score.png'))
            self._draw_delta(data_x=struct_ec_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'struct_ec_score.png'))
            self._draw_delta(data_x=strokes_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'strokes_score.png'))
            self._draw_delta(data_x=segments_grades, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'segments_score.png'))
            self._draw_delta(data_x=norm_scores, ubins=self.ubins,
                             save_path=os.path.join(save_dir, 'score_score.png'))
        print('Saved images in %s' % save_dir)
        return {
            'ensemble': bc_ensemble_statis,
            'components': bc_components_statis,
            'struct_adj': bc_struct_adj_statis,
            'struct_ec': bc_struct_ec_statis,
            'strokes': bc_strokes_statis,
            'segments': bc_segments_statis,
            'scores': bc_score_statis,
        }

    def _draw_delta(self, data_x, save_path, ubins=20, data_y=None):
        """ 绘制数据统计图表
            输入：
                data_x: 1D原始数据集
                save_path: 图像保存路径
                ubins: 统计图单位长度bin数量
                data_y: 1D对比数据集
        """
        naxes = len(data_x.keys())
        fig, axes = plt.subplots(1, naxes, figsize=(naxes * 5, 5))
        alpha = 0.75 if data_y else 1
        for i, (key, values) in enumerate(data_x.items()):
            x = values
            x_std = np.nanstd(x)
            x_mean = np.nanmean(x)
            bins = int(round((max(x) - min(x)) * ubins)) + 1
            axes[i].hist(x, bins=bins, label='x', alpha=alpha)
            if data_y:
                y = data_y[key]
                bins = int(round((max(y) - min(y)) * ubins)) + 1
                axes[i].hist(y, bins=bins, label='y', alpha=alpha)
            axes[i].set_xlabel(key)
            axes[i].set_title('std: %.4f mean: %.4f' % (x_std, x_mean))
            axes[i].legend(loc='best')
        fig.suptitle(os.path.basename(save_path).split('.')[0])
        fig.savefig(save_path)

    def boxcox_fit(self, data_x, reverse=True):
        assert 0 <= self.noise_ratio <= 1
        bc_statis = {}
        grades = {}
        for i, (key, values) in enumerate(data_x.items()):
            s_idx = int(round(self.noise_ratio * len(values))) - 1
            e_idx = int(round((1 - self.noise_ratio) * len(values))) - 1
            x = np.partition(values, (s_idx, e_idx))[s_idx: e_idx]
            y, lamb = boxcox(x + 1e-8)
            bc_statis[key] = {'lambda': round(lamb, 4),
                              'y_mean': round(y.mean(), 4),
                              'y_std': round(y.std(), 4),
                              'y_max': round(y.max(), 4),
                              'y_min': round(y.min(), 4),
                              'p_offset': self.p_offset,
                              'p_flatten': self.p_flatten}
            y = (y - y.mean()) / y.std()
            if reverse:
                grade = 1 - (y / (y.max() - y.min()) * self.p_flatten + self.p_flatten * 0.50)
            else:
                grade = y / (y.max() - y.min()) * self.p_flatten + (1 - self.p_flatten * 0.50)
            grade[grade > 1] = 1
            grade[grade < 0] = 0
            grade = np.power(grade, self.p_offset)
            grades[key] = grade
        return grades, bc_statis

    def _save_data(self, save_path):
        data = {
            'ensemble': self.ensemble_data,
            'components': self.components_data,
            'struct_adj': self.struct_adj_data,
            'struct_ec': self.struct_ec_data,
            'strokes': self.strokes_data,
            'segments': self.segments_data,
            'score': self.score
        }
        np.save(save_path, data)
        print('Saved eval data in %s.' % save_path)

    def _load_data(self, data_path):
        data = np.load(data_path, allow_pickle=True).item()
        self.ensemble_data = data['ensemble']
        self.components_data = data['components']
        self.struct_adj_data = data['struct_adj']
        self.struct_ec_data = data['struct_ec']
        self.strokes_data = data['strokes']
        self.segments_data = data['segments']
        self.score = data['score']
        # self.segments_data['delta_curv'] = [d for d in self.segments_data['delta_curv'] if d != 0]
        print('Loaded eval data in %s.' % data_path)

    def _fetch_eval_data(self, eval_data):
        ensemble = eval_data['ensemble']
        self.ensemble_data['distance'].append(ensemble['distance'])
        self.ensemble_data['delta_h'].append(ensemble['delta_h'])
        self.ensemble_data['delta_w'].append(ensemble['delta_w'])
        self.ensemble_data['delta_area'].append(ensemble['delta_area'])
        for component in eval_data['components']:
            self.components_data['distance'].append(component['distance'])
            self.components_data['delta_h'].append(component['delta_h'])
            self.components_data['delta_w'].append(component['delta_w'])
            self.components_data['delta_area'].append(component['delta_area'])
        for relation in eval_data['relations']:
            if eval_data['meta']['structure_label'] in ADJ_STRUCT:
                self.struct_adj_data['included_radian'].append(relation['included_radian'])
                self.struct_adj_data['delta_dist'].append(relation['delta_dist'])
                self.struct_adj_data['delta_mv'].append(relation['delta_mv'])
            else:
                self.struct_ec_data['included_radian'].append(relation['included_radian'])
                self.struct_ec_data['delta_dist'].append(relation['delta_dist'])
                self.struct_ec_data['delta_mv'].append(relation['delta_mv'])
        for stroke in eval_data['strokes']:
            self.strokes_data['delta_len'].append(stroke['delta_len'])
            self.strokes_data['pos_included_radian'].append(stroke['pos']['included_radian'])
            self.strokes_data['pos_delta_dist'].append(stroke['pos']['delta_dist'])
            self.strokes_data['pos_delta_mv'].append(stroke['pos']['delta_mv'])
            for segment in stroke['frags']:
                self.segments_data['delta_ratio'].append(segment['delta_ratio'])
                self.segments_data['delta_curv'].append(segment['delta_curv'])
                self.segments_data['included_radian'].append(segment['included_radian'])

    def _fetch_eval_scores(self, score):
        self.score['ensemble'].append(score['ensemble'])
        if score['structure']:
            self.score['structure'].append(score['structure'])
        self.score['stroke'].append(score['stroke'])
        self.score['total'].append(score['total'])


if __name__ == '__main__':
    import asyncio
    loop = asyncio.get_event_loop()

    era = EvalResultAnalyzer()

    # loop.run_until_complete(era.parse_json('../../../src_data'))
    statis = era()
    print(statis)

