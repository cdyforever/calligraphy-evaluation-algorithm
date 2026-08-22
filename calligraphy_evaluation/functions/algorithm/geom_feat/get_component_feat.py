import numpy as np

from calligraphy_evaluation.functions.algorithm.param import GEOM_PIX_T
from calligraphy_evaluation.functions.utils.geom_func import detach_pix_from_mat, get_focus, get_box, get_convex_hull


class GetPartFeature(object):

    def __init__(self, pix_thresh=GEOM_PIX_T):
        """
        初始化部件特征提取器，传入config
        """
        self.pix_thresh = pix_thresh

    @staticmethod
    def _get_part_mat(stacked_mat, part):
        part_mat = np.max(stacked_mat[part], axis=0)
        return part_mat

    def __call__(self, cchar_wd, components, strokes_seq):
        """ 获取部件特征
            输入：
                cchar_wd: 手写汉字writing_data
                components: 在标准笔序中，每个部件包含的笔划索引
                strokes_seq: 对于cchar_wd，笔划索引按正确笔序排序后的列表
            返回:
                results: 部件特征列表，每一项为字典，其中
                    strokes_idx: 部件包含的笔划索引（书写时的）
                    focus: 部件重心
                    box: 部件外接矩形xywh
        """
        assert len(strokes_seq) == len(cchar_wd.strokes)
        assert sum([len(comp) for comp in components]) == len(cchar_wd.strokes), '‘书写的笔画量’与‘划分为部件的笔画数’不一致'
        results = []
        parts = []
        for component in components:
            parts.append([strokes_seq[i] for i in component])
        for part in parts:
            part_mat = self._get_part_mat(stacked_mat=cchar_wd.stacked_mat, part=part)
            points_y, points_x = detach_pix_from_mat(part_mat, self.pix_thresh)
            result = {
                'strokes_idx': part,
                'focus': get_focus(points_y, points_x),
                'box': get_box(points_y, points_x)
            }
            results.append(result)
        return results
