import numpy as np
from scipy.signal import savgol_filter

from calligraphy_evaluation.functions.utils.geom_func import euclidean_distance


DEFAULT_W_RATIO = 20  # 轨迹还原宽度系数
DEFAULT_W_MIN = 2  # 轨迹还原宽度最小值
DEFAULT_NPU = 50  # 重新采样的轨迹点数/单位长度
DEFAULT_SG_WINDOW = 7  # savgol轨迹平滑窗口大小
DEFAULT_SG_RANK = 2  # savgol轨迹平滑算法级数


class TrackOptimizer(object):
    """ 轨迹优化器，如：平滑 """
    # TODO: 轨迹重采样：区分渲染重采样和简化重采样

    def __init__(self, w_ratio=DEFAULT_W_RATIO, w_min=DEFAULT_W_MIN, npu=DEFAULT_NPU,
                 sg_window=DEFAULT_SG_WINDOW, sg_rank=DEFAULT_SG_RANK):
        self._w_ratio = w_ratio
        self._w_min = w_min
        self._npu = npu
        self._sg_window = sg_window
        self._sg_rank = sg_rank

    def supply_points(self, array):
        """ 按宽度补点，使宽度均匀变化 """
        N, _ = array.shape
        width = (array[:, 2] * self._w_ratio + self._w_min).reshape(-1)
        start_idx = 0
        uniform_array = [array[start_idx].reshape(1, -1)]
        cur_len = 0
        for end_idx in range(1, N):
            # 按宽度差异取补点数量，实现宽度均匀变化
            cur_len += euclidean_distance(array[start_idx], array[end_idx])
            num_l = np.abs(cur_len * self._npu)
            num_w = np.abs(width[start_idx] - width[end_idx])
            num = np.max([num_w, num_l]).round().astype(np.int32)
            num = max(1, num) if end_idx == N - 1 else num
            if num >= 1:
                uniform_array.append(
                    interpolate_points_in_line(array[start_idx], array[end_idx], num)[1:])
                cur_len = 0
                start_idx = end_idx
        uniform_array = np.concatenate(uniform_array, axis=0)
        if len(uniform_array) >= self._sg_window:
            uniform_array = savgol_filter(uniform_array, self._sg_window, self._sg_rank, axis=0)

        # TODO: 梯度阶段，修正W变化趋势
        # # 截断由savgol造成的超出0~1数值
        # uniform_array[uniform_array > 1] = 1
        # uniform_array[uniform_array < 0] = 0
        return uniform_array


def interpolate_points_in_line(pt1, pt2, num):
    """ 在两个相邻轨迹点中插入轨迹点 """
    line = np.linspace(pt1, pt2, num + 1, endpoint=True)
    return line
