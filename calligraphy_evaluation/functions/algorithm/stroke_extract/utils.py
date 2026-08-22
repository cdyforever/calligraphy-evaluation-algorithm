import cv2
import numpy as np
import math
from skimage import morphology
import sklearn.cluster as sc
from .param import SKELETON_CROSS_MAX_NUM, SKELETON_EDGE_PIXEL_SUM, SKELETON_TREE_PIXEL_SUM, \
    SKELETON_APART_DIS, STROKE_MIN_WIDTH, SAMPLE_THREE_PTS, SAMPLE_TWO_PTS, \
    MASK_SIZE, SKELETON_MIN_PIXEL, IGNORE_LENGTH, IGNORE_MAX_RATIO, \
        SKELETON_INSERT_DIS, SKELETON_INSERT_DIS_MAX


def cluster_by_distance(points, eps):
    """
    根据距离聚类
    """
    disnpy = np.array(points)
    model = sc.DBSCAN(eps=eps, min_samples=1)
    cluster_result = model.fit_predict(disnpy)
    cluster_class = len(set(cluster_result))
    cls_dict = {}
    for idx in range(len(points)):
        point = points[idx]
        cls_dict[point] = cluster_result[idx]
    return cls_dict, cluster_class


def modify_skeleton(skeleton, order_pts_dict):
    """
    修改 skeleton
    """
    modify_enable = False
    multi_tree = True if len(order_pts_dict.keys()) > 1 else False
    order_pts = []
    order_length = []
    for key, pts_list in order_pts_dict.items():
        order_pts.extend([order_pt for order_pt in pts_list])
        order_length.extend([len(order_pt) for order_pt in pts_list])
    if multi_tree:
        order_ids = np.argsort(np.array(order_length))
        delete_idx = order_ids[0]
        if len(order_length) > 2:
            modify_enable = True
            chose_pts = order_pts[delete_idx]
            for i, j in chose_pts:
                skeleton[i, j] = 0
    else:
        if len(order_length) > 2:
            modify_enable = True
            order_ids = np.argsort(np.array(order_length))
            save_idx = order_ids[-1]
            delete_idx_by_length = order_ids[0]
            order_angles = [get_triplet_angle(order_pt) for order_pt in order_pts]
            angle_hinges = [abs(180 - abs(current_angle - order_angles[save_idx])) for current_angle in order_angles]
            delete_idx_by_angle = np.argmin(np.array(angle_hinges))
            if order_length[delete_idx_by_length] < IGNORE_LENGTH:
                delete_idx = delete_idx_by_length
            elif order_length[delete_idx_by_length] < order_length[order_ids[1]] * IGNORE_MAX_RATIO:
                delete_idx = delete_idx_by_length
            else:
                delete_idx = delete_idx_by_angle
            chose_pts = order_pts[delete_idx]
            for i, j in chose_pts:
                skeleton[i, j] = 0
    return skeleton, modify_enable


def get_edge_tree_pts(skeleton, coordinates):
    """
    获取端点和交汇点
    """
    height, width = skeleton.shape
    edge_inds = []
    tree_inds = []
    for idx in range(len(coordinates)):
        i, j = coordinates[idx]
        y_start = max(0, i - 1)
        x_start = max(0, j - 1)
        y_end = min(i + 2, height)
        x_end = min(j + 2, width)
        zone = skeleton[y_start: y_end, x_start: x_end]
        zonesum = np.sum(zone)
        if zonesum == SKELETON_EDGE_PIXEL_SUM:
            edge_inds.append(idx)
        if zonesum > SKELETON_TREE_PIXEL_SUM:
            tree_inds.append(idx)
    start_pts = [coordinates[edge_idx] for edge_idx in edge_inds]
    tree_pts = [coordinates[tree_idx] for tree_idx in tree_inds]
    return start_pts, tree_pts

def get_triplet_angle(order_pts):
    """
    三叉夹角
    长度超过15选择15以内的部分
    """
    order_num = len(order_pts)
    y_end, x_end = order_pts[-1]
    if order_num < 15:
        y_start, x_start = order_pts[0]
    else:
        y_start, x_start = order_pts[-15]
    angle = math.atan2(y_end - y_start, x_start - x_end) * 180 / math.pi
    return angle

def process_skeleton(skeleton, coordinates):
    """
    处理骨架
    """
    while True:
        start_pts, tree_pts = get_edge_tree_pts(skeleton, coordinates)
        if len(tree_pts) == 0 or len(start_pts) == 2:
            break
        tree_dict, cluster_class = cluster_by_distance(tree_pts, eps=5)
        order_pts_dict = {key: [] for key in range(cluster_class)}
        for start_pt in start_pts:
            if start_pt not in coordinates:
                continue
            order_pts = [start_pt]
            coordinates.remove(start_pt)
            while len(coordinates):
                distance = np.max(np.abs(np.array(coordinates) - start_pt), axis=1)
                idx = np.argmin(distance)
                dismin = distance[idx]
                if dismin > SKELETON_APART_DIS:
                    break
                start_pt = coordinates[idx]
                order_pts.append(start_pt)
                if start_pt in tree_pts:
                    order_pts_dict[tree_dict[start_pt]].append(order_pts)
                    break
                else:
                    coordinates.remove(start_pt)
        skeleton, modify_enable = modify_skeleton(skeleton, order_pts_dict)
        coordinates = list(zip(*np.where(skeleton != 0)))
        if not modify_enable:
            break
    return skeleton, coordinates, start_pts


def get_skeleton_pts(skeleton, coordinates):
    """
    获取骨架对应的轨迹
    """
    skeleton, coordinates, start_pts = process_skeleton(skeleton, coordinates)
    if len(start_pts) == 0:
        start_pt = coordinates[0]
    else:
        start_pt = start_pts[0]
    final_pts = [start_pt]
    coordinates.remove(start_pt)
    while len(coordinates):
        distance = np.max(np.abs(np.array(coordinates) - start_pt), axis=1)
        idx = np.argmin(distance)
        dismin = distance[idx]
        if dismin < SKELETON_APART_DIS:
            start_pt = coordinates[idx]
            final_pts.append(start_pt)
            coordinates.remove(start_pt)
        else:
            reverse_edge_pt = final_pts[0]
            distance_reverse = np.max(np.abs(np.array(coordinates) - reverse_edge_pt), axis=1)
            idx2 = np.argmin(distance_reverse)
            dismin2 = distance_reverse[idx2]
            if min(dismin, dismin2) > SKELETON_INSERT_DIS:
                distance_body = np.max(np.abs(np.array(final_pts) - coordinates[0]), axis=1)
                idxx = np.argmin(distance_body)
                dismin_body = distance_body[idxx]
                if dismin_body > SKELETON_INSERT_DIS_MAX:
                    break
                else:
                    final_pts.insert(idxx, coordinates[0])
                    coordinates.remove(coordinates[0])
            elif dismin2 < dismin:
                final_pts = final_pts[::-1]
                start_pt = coordinates[idx2]
                final_pts.append(start_pt)
                coordinates.remove(start_pt)
            else:
                start_pt = coordinates[idx]
                final_pts.append(start_pt)
                coordinates.remove(start_pt)
    return final_pts


def get_stroke_width(stroke_mat, pts):
    """
    获取笔划的宽度
    """
    contours, _ = cv2.findContours(stroke_mat, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_list = [cv2.contourArea(con) for con in contours]
    contour_idx = np.argmax(area_list)
    contour = contours[contour_idx]
    width_list = []
    for y, x in pts:
        coordinate = (int(x), int(y))  # 从(y, x)转换为(x, y)
        width = cv2.pointPolygonTest(contour, coordinate, True)
        width = width if width > STROKE_MIN_WIDTH else STROKE_MIN_WIDTH
        width_list.append(width)
    return width_list


def sample_pts(orgin_pts, sample_num=3):
    assert len(orgin_pts) > 0, "至少有一个点"
    if len(orgin_pts) > SAMPLE_THREE_PTS:
        sample_num = 2
    else:
        sample_num = 1
    if sample_num > 1:
        dst_pts = [orgin_pts[i * sample_num] for i in range(len(orgin_pts) // sample_num)]
        dst_pts.append(orgin_pts[-1])
    else:
        dst_pts = orgin_pts
    return dst_pts


def get_dm_data(dst_pts, width_list, size=MASK_SIZE):
    """
    获取最终的轨迹数据，每个点依次为 y x press time
    """
    dst_npy = np.array(dst_pts, dtype=np.float32)
    dst_npy_normal = dst_npy / size
    width_list_npy = np.array(width_list).reshape(-1, 1)
    width_list_npy /= np.max(width_list_npy)
    width_list_npy[width_list_npy < 0.1] = 0.1
    dm_array = np.concatenate((dst_npy_normal, width_list_npy), axis=1)
    dm_array = np.pad(dm_array, ((0, 0), (0, 1)), 'constant')
    return dm_array


def get_stroke(stroke_mat):
    """
    从笔划图像获取笔划
    """
    height, width = stroke_mat.shape
    imagesize = max(height, width)
    bin_mat = np.zeros_like(stroke_mat)
    bin_mat[stroke_mat != 0] = 1
    skeleton = morphology.skeletonize(bin_mat)
    coordinates = list(zip(*np.where(skeleton != 0)))
    if len(coordinates) == 0:
        return None
    elif len(coordinates) < SKELETON_MIN_PIXEL:
        px, py = coordinates[0]
        order_pts = [coordinates[0], (px + 1, py + 1)]
    else:
        order_pts = get_skeleton_pts(skeleton=skeleton, coordinates=coordinates)
    dst_pts = sample_pts(order_pts)
    width_list = get_stroke_width(stroke_mat=stroke_mat, pts=dst_pts)
    dm_array = get_dm_data(dst_pts=dst_pts, width_list=width_list, size=imagesize)
    return dm_array
