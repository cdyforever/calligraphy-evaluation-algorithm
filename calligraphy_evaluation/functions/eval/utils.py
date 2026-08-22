

import math
import numpy as np

from calligraphy_evaluation.functions.utils.geom_func import get_vector_len, get_vector_radian


def get_local_len_threshold(threshold, radian, box_size=(1, 1)):
    h, w = box_size
    w_weight, h_weight = 1, math.tan(radian * math.pi)
    threshold_len = (h * h_weight + w * w_weight) / (h_weight + w_weight) * threshold
    return threshold_len


def is_too_far(distance, radian, threshold, box_size=(1, 1)):
    threshold_len = get_local_len_threshold(threshold, radian, box_size=box_size)
    return distance > threshold_len


def get_pos_diff(pt_a, pt_b, reverse_y=False):
    """ 计算两点的位置差异：角度，距离
        输入：
            pt_a: 起点A，yx
            pt_b: 终点B
            reverse_y: 默认False，如果输入为矩阵坐标，转换为视觉方向则reverse_y为True
        返回：
            radian: AB弧度
            distance: AB距离
    """
    y_a, x_a = pt_a
    y_b, x_b = pt_b
    delta_y = y_b - y_a
    if reverse_y:
        delta_y = - delta_y
    delta_x = x_b - x_a
    radian = get_vector_radian(delta_y, delta_x)
    distance = get_vector_len(delta_y, delta_x)
    return radian, distance


def get_shape_diff(box_a, box_b):
    """ 计算两个矩形形状差异 """
    x_a, y_a, w_a, h_a = box_a
    x_b, y_b, w_b, h_b = box_b
    delta_h = h_b - h_a
    delta_w = w_b - w_a
    delta_area = w_b * h_b - w_a * h_a
    return delta_h, delta_w, delta_area


def get_shape_ratio(box_a, box_b):
    """  """
    x_a, y_a, w_a, h_a = box_a
    x_b, y_b, w_b, h_b = box_b
    area_a = w_a * h_a
    area_b = w_b * h_b
    w_ratio = np.array([w_a, w_b]) / (w_a + w_b)
    h_ratio = np.array([h_a, h_b]) / (h_a + h_b)
    area_ratio = np.array([area_a, area_b]) / (area_a + area_b)
    return w_ratio, h_ratio, area_ratio


def delta_to_nd_grade(x, statis, p_incline=1., p_flatten=1.):
    """ 差异转化为分数
        输入：
            x: 待转换差异数值
            statis: 用于分数转换的参数集，keys包括：lambda、y_mean、y_std、y_max、y_min
            p_incline: 峰度偏移系数，用于调整分数分布
            p_flatten: 峰度扁平系数，用于调整分数分布
        输出：
            score: 0~1区间浮点数
    """
    lmbda = statis['lambda']
    y_mean, y_std = statis['y_mean'], statis['y_std']
    y_max, y_min = statis['y_max'], statis['y_min']
    # boxcox公式
    y = (abs(x)**lmbda - 1) / lmbda if lmbda != 0 else math.log(x)
    y_s = (y - y_mean) / y_std  # 转换为标准正太分布
    # 按标准正态分布转换上下界
    y_s_max = (y_max - y_mean) / y_std
    y_s_min = (y_min - y_mean) / y_std
    # 归一化至0-1区间
    # TODO: 偏移中心
    grade = y_s / (y_s_max - y_s_min) * p_flatten + p_flatten * 0.5  # 转换为0-1数值，并反转为分数
    grade = 1 - grade  # 反转，使分数与差异成反比
    grade = min(max(grade, 0), 1)  # 消除由分布平坦和浮点数精度导致的越界
    grade = math.pow(grade, p_incline)
    return grade


def delta_to_grade(x, max_x, factor=1):
    x = abs(x / max_x)
    x = min(max(x, 0), 1)
    grade = 1 - math.pow(x, factor)
    return grade


def get_effect_weights(grades, coefs=None, factor=1.0, base=0.2):
    """ 计算权重 """
    weights = list()
    if coefs is None:
        coefs = [1. for _ in range(len(grades))]
    else:
        assert len(grades) == len(coefs)
    for coef, grade in zip(coefs, grades):
        weight = math.pow(1 - grade, factor) * coef + 1e-7
        weights.append(weight)
    # 添加平均权重
    num = len(weights)
    sum_weights = sum(weights)
    sum_base = sum_weights * base
    weights = [(weight + sum_base / num) / (sum_weights + sum_base) for weight in weights]
    return weights


def gather_to_score(grades, weights):
    sum_weights = sum(weights)
    score = 0
    for grade, weight in zip(grades, weights):
        score += (weight * grade)
    score /= sum_weights
    return score


def compose_with_factor(scores, factor, coefs=None, base=0.2):
    """ 分数加权求和，按扣分的指数计算加权系数，突出缺陷对总分的影响
        输入：
            scores: 分数列表
            factor: 缺陷影响指数
            weights: 对应权重
        返回：
            complete_score: 总分0~1
            coefs: 与scores每项对应的权重系数
    """
    weights = get_effect_weights(scores, factor, coefs, base)
    complete_score = gather_to_score(scores, weights)
    return complete_score, weights


def combine_texts(start, end, texts, sep=','):
    return start + sep.join(texts) + end


def char_label2char_name(char_label):
    is_char = True
    while char_label.startswith('_'):
        char_label = char_label[1:]
        is_char = False
    return char_label, is_char
