import math
import scipy.interpolate as interpolate
import cv2
from scipy.optimize import leastsq
import numpy as np
from shapely.geometry import Polygon


def get_vector_len(y, x):
    """ 向量长度 """
    return math.sqrt(math.pow(y, 2) + math.pow(x, 2))


def get_vector_radian(y, x):
    """ 向量弧度 """
    return (math.atan2(y, x) / math.pi) % 2


def get_delta_radian(radian_a, radian_b):
    """ 计算弧度B于弧度A的移动距离
        输入：
            radian_a: 弧度A
            radian_b:
        返回：
            result: 弧度B到弧度A的移动距离
    """
    phi = abs(radian_b - radian_a) % 2
    sign = 1
    # used to calculate sign
    if not (0 <= radian_a - radian_b <= 1 or -1 >= radian_a - radian_b >= -2):
        sign = -1
    if phi > 1:
        result = 2 - phi
    else:
        result = phi
    return result * sign


def get_nondirect_delta_radian(radian_a, radian_b):
    """ 计算两个弧度之间的最小角度"""
    max_radian = max(radian_a, radian_b)
    min_radian = min(radian_a, radian_b)
    diff_radian = max_radian - min_radian
    if diff_radian < 0.5:
        return diff_radian
    elif diff_radian < 1:
        return 1 - diff_radian
    elif diff_radian < 1.5:
        return diff_radian - 1
    else:
        return 2 - diff_radian


def get_shift_for_revise(radian_a, distance_a, radian_b, distance_b):
    """ 获取偏移方向(a到b)"""
    a_x = distance_a * math.cos(radian_a * math.pi)
    a_y = distance_a * math.sin(radian_a * math.pi)
    b_x = distance_b * math.cos(radian_b * math.pi)
    b_y = distance_b * math.sin(radian_b * math.pi)
    c_x = b_x - a_x
    c_y = b_y - a_y
    radian_c = get_vector_radian(c_y, c_x)
    distance_c = get_vector_len(c_y, c_x)
    return radian_c, distance_c


def euclidean_distance(pt1, pt2):
    """ 两点的欧氏距离 """
    y1, x1 = pt1[0], pt1[1]
    y2, x2 = pt2[0], pt2[1]
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


def get_points_center(points):
    """ 点集的图像中心 """
    pt1 = np.min(points, axis=0)
    pt2 = np.max(points, axis=0)
    center = (pt1 + pt2) / 2
    return center


def detach_pix_from_mat(mat, pix_thresh=63):
    h, w = mat.shape
    points_y, points_x = np.where(mat > pix_thresh)
    points_y = points_y / h
    points_x = points_x / w
    return points_y, points_x


def get_focus(points_y, points_x):
    """ 计算图像中心点，可以是笔划，也可以是整字，或者部件 """
    focus = (np.mean(points_y), np.mean(points_x))
    return focus


def get_box(points_y, points_x):
    """ 计算图像外包围 """
    left, top = np.min(points_x), np.min(points_y)
    right, bottom = np.max(points_x), np.max(points_y)
    width = right - left
    height = bottom - top
    box = [left, top, width, height]
    return box


def get_euclidean_distance_matrix(points):
    """ 计算有序点集的欧式距离矩阵
        输入：
            points: 轨迹点集
        返回：
            matrix: 距离矩阵，长宽均等于点数，matrix[i][j]表示i到j的欧式距离
    """
    matrix = np.zeros((len(points), len(points)), dtype=np.float32)
    for i in range(len(points) - 1):
        dy, dx = points[i + 1] - points[i]
        dist = get_vector_len(dy, dx)
        matrix[i][i + 1] = dist
        matrix[i + 1][i] = dist
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            if i != j:
                matrix[i][j] = matrix[i][j - 1] + matrix[j - 1][j]
                matrix[j][i] = matrix[i][j]
    return matrix


def find_point_by_distance(points, dm, i, dist, reverse=False):
    """ 按距离找点
        输入：
            points: 轨迹点集
            dist_mat: 轨迹点的距离矩阵
            i: 起点索引
            dist: 待寻点离i的距离
            reverse: 寻找方向，True向右，False向左
        返回：
            point: 离坐标i距离dist的点坐标
            pt_idx: 与point最近的轨迹点索引
            bias: point相对于点pt_idx的偏移距离，正向右，负向左
    """
    length = 0
    cur = i
    seq = range(i + 1, len(dm)) if not reverse else range(i - 1, -1, -1)
    for j in seq:
        seg_len = dm[cur][j]
        length += seg_len
        if length > dist:
            more = length - dist
            supp = seg_len - more
            ratio = more / seg_len
            if more < supp:
                bias, pt_idx = (more, cur - 1) if reverse else (-more, cur + 1)
            else:
                bias = -supp if reverse else supp
                pt_idx = cur
            point = points[j] * (1 - ratio) + points[cur] * ratio
            return point, pt_idx, bias
        cur = j
    point = points[cur]
    pt_idx = cur
    return point, pt_idx, 0


def get_included_radians_in_curve(curve, dm, gap):
    """ 获取曲线中每点的夹角弧度
        输入：
            curve: 曲线轨迹点集
            dist_mat: 轨迹点的距离矩阵
            gap: 计算夹角时的采样距离
        返回：
            curve_included_radian: 每个点的夹角弧度，与curve等长
    """
    left_adj_pts = [find_point_by_distance(curve, dm, i, gap, reverse=True)[0] for i in range(len(curve))]
    right_adj_pts = [find_point_by_distance(curve, dm, i, gap)[0] for i in range(len(curve))]
    # 计算每个点夹角，除首尾点外
    curve_included_radian = []
    for left_pt, cur_pt, right_pt in zip(left_adj_pts[1:-1], curve[1:-1], right_adj_pts[1:-1]):
        left_radian = get_vector_radian(*(cur_pt - left_pt))
        right_radian = get_vector_radian(*(cur_pt - right_pt))
        curve_included_radian.append(abs(get_delta_radian(left_radian, right_radian)))
    curve_included_radian = [0] + curve_included_radian + [0] if len(curve) > 1 else [0]
    return curve_included_radian


def get_middle_in_curve_seg(l_idx, r_idx, points, dm):
    dist = dm[l_idx][r_idx]
    middle_point, pt_idx, bias = find_point_by_distance(points, dm, l_idx, dist / 2)
    return middle_point, pt_idx, bias


def get_segs_len_list(pt_idxes, dm):
    dists = []
    cur = pt_idxes[0]
    for i in pt_idxes:
        dists.append(dm[cur][i])
        cur = i
    return dists


def get_project_length(vec_a, vec_b):
    """ 获取向量A到向量B的投影长度 """
    return np.dot(vec_a, vec_b) / np.dot(vec_b, vec_b)


def get_dot2line_dist(point, line_start, line_end):
    """ 获取点到直线距离 """
    v1 = line_start - point
    v2 = line_end - point
    distance = np.cross(v1, v2) / np.linalg.norm(line_start - line_end)
    return distance


def get_convex_hull(points):
    """ 获取点集的凸包 """
    points = np.array(points, dtype=np.float32)
    convex = cv2.convexHull(points, clockwise=True, returnPoints=True)
    convex_pts = np.squeeze(convex, axis=1).tolist()
    if len(convex_pts) <= 2:
        return []
    return convex_pts


def get_convex_overlap_ratio(user_convexhull, std_convexhull):
    """ 计算两个多边形的相似度 """
    user_convexhull = np.array(user_convexhull)
    std_convexhull = np.array(std_convexhull)
    user_poly = Polygon(user_convexhull)
    std_poly = Polygon(std_convexhull)
    poly1_cx, poly1_cy = user_poly.centroid.x, user_poly.centroid.y
    poly2_cx, poly2_cy = std_poly.centroid.x, std_poly.centroid.y
    area1 = user_poly.area
    area2 = std_poly.area
    scalex, scaley = math.sqrt(area2 / area1), math.sqrt(area2 / area1)
    bias_x = poly2_cx - poly1_cx * scalex
    bias_y = poly2_cy - poly1_cy * scaley
    transformer = np.array([[scalex, 0, 0], [0, scaley, 0], [bias_x, bias_y, 1]])
    user_convexhull = np.hstack((user_convexhull, np.ones((user_convexhull.shape[0], 1))))
    user_convex_new = np.matmul(user_convexhull, transformer)[:, :2]
    user_poly_new = Polygon(user_convex_new)
    interarea = user_poly_new.intersection(std_poly).area
    unionarea = user_poly_new.union(std_poly).area
    similarity = 1.0 * interarea / unionarea
    return similarity


def leastsq_func(p, x):
    k, b = p
    return k * x + b


def leastsq_error(p, x, y):
    return leastsq_func(p, x) - y


def rotate_array(track_array):
    """ 将原始点集旋转到水平，这里假设原始点集的最佳拟合方式为直线 """
    track_x_array = track_array[:, 0]
    track_y_array = track_array[:, 1]
    x_range = max(track_x_array) - min(track_x_array)
    y_range = max(track_y_array) - min(track_y_array)
    if y_range > x_range * 2:
        track_array = track_array[:, ::-1]
        track_x_array = track_array[:, 0]
        track_y_array = track_array[:, 1]
    param_start = [1.0, 1.0]
    Para = leastsq(leastsq_error, param_start, args=(track_x_array, track_y_array))
    k, bias = Para[0]
    angle = - math.atan(k) * 180 / math.pi
    rotate_matrix = cv2.getRotationMatrix2D(angle=angle, center=(0, 0), scale=1.0)[:, :2]
    horizon_track_array = np.matmul(track_array, rotate_matrix)
    new_bias = np.matmul(np.array([0, bias]), rotate_matrix)[1]
    track_sort = np.argsort(horizon_track_array[:, 0])
    horizon_track_array = horizon_track_array[track_sort]
    horizon_track_array = horizon_track_array - new_bias
    return horizon_track_array


def filter_by_nearest(horizon_stroke_array):
    """ 近邻点过滤，通过采样拟合的前提是，笔划内的点间距大于最小间距 (默认256*256的图像 需要大于至少1一个像素) """
    if len(horizon_stroke_array) < 2:
        return horizon_stroke_array
    last_pts = horizon_stroke_array[0]
    for i in range(1, len(horizon_stroke_array)):
        if abs(horizon_stroke_array[i][0] - last_pts[0]) < 0.003:
            horizon_stroke_array[i] = 0
        else:
            last_pts = horizon_stroke_array[i]
    horizon_stroke_array = horizon_stroke_array[horizon_stroke_array[:, 0] != 0]
    return horizon_stroke_array


def track_sample_hist(track_array, sample_num):
    """ 对点集进行曲线拟合和等间隔采样，获取采样后的直方图 (y_hist) """
    # track_array = filter_nearest(track_array)
    _, inds = np.unique(track_array[:, 0], return_index=True)
    track_array = track_array[inds]
    # 长度不足4时，如下处理
    if len(track_array) < 4:
        return np.zeros((1, sample_num), dtype=np.float32)
    track_x_list = track_array[:, 0].tolist()
    track_y_list = track_array[:, 1].tolist()
    track_x_start, track_x_end = track_x_list[0], track_x_list[-1]
    track_y_start, track_y_end = track_y_list[0], track_y_list[-1]
    # 修改采样函数的采样方法，在大量数据上测试，表征采样结果
    interp_func = interpolate.interp1d(track_x_list, track_y_list, kind='linear')
    sample_x_array = np.linspace(track_x_start, track_x_end, num=sample_num, endpoint=True)
    sample_x_list = sample_x_array.tolist()
    sample_y_list = interp_func(sample_x_list)
    sample_hist = sample_y_list / (track_x_end - track_x_start)
    return sample_hist
