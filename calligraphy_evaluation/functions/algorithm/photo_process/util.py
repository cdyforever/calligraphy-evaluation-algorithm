import cv2
import math
import numpy as np
import sklearn.cluster as sc
from scipy.optimize import linear_sum_assignment
from .param import CORNER_MAX_DIS, CORNER_NAMES

def line_area(line):
    x1, y1, x2, y2 = line
    area = max(abs(y2 - y1), abs(x2 - x1))
    return area

def lines_sort_size(lines):
    sorted_lines = sorted(lines, key=lambda x: line_area(x), reverse=True)
    return sorted_lines

def lines_sort_x(lines):
    sorted_lines = sorted(lines, key=lambda x: x[0], reverse=True)
    return sorted_lines

def lines_sort_y(lines):
    sorted_lines = sorted(lines, key=lambda x: x[1], reverse=True)
    return sorted_lines

def lines_top_down_refrain(lines):
    result = []
    for line in lines:
        x1, y1, x2, y2 = line
        line = line if y1 < y2 else [x2, y2, x1, y1]
        result.append(line)        
    return result

def line_length(line):
    """
    返回直线长度
    """
    x1, y1, x2, y2 = line[0]
    dis = np.sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1))
    return dis

def line_angle(line):
    """
    返回直线角度
    """
    x1, y1, x2, y2 = line[0]
    angle = math.atan2(y2 - y1, x2 - x1) * 180 / math.pi
    return angle

def lines_near_v(line_a, line_b):
    """
    直线是否相近
    """
    x1, y1, x2, y2 = line_a
    x3, y3, x4, y4 = line_b
    cx1, cy1 = (x1 + x2) // 2, (y1 + y2) // 2
    cx2, cy2 = (x3 + x4) // 2, (y3 + y4) // 2
    return abs(cx1 - cx2) < 16

def nms_lines(lines):
    """
    对线条进行非极大值抑制，保留有效部分
    """
    keep = []
    sort_ids = np.arange(len(lines))
    while(sort_ids.size):
        i = sort_ids[0]
        keep.append(i)
        if sort_ids.size == 1:
            break
        select_line = lines[i]
        mask_ious = [lines_near_v(select_line, lines[idx]) for idx in sort_ids[1:]]
        idx = np.where(np.array(mask_ious) < 0.5)[0]
        sort_ids = sort_ids[idx + 1]
    save_lines = []
    for idx in keep:
        save_lines.append(lines[idx])
    return save_lines

def user_houghline(src_bin, size=200):
    """
    使用霍夫直线检测
    """
    lines = cv2.HoughLinesP(src_bin, 1, np.pi / 180, 100, minLineLength=200, maxLineGap=10)
    candidate_horizon_lines = []
    candidate_vertical_lines = []
    for line in lines:
        dis = line_length(line)
        if dis < size // 2:
            continue
        angle = line_angle(line)
        if abs(angle) < 10:
            candidate_horizon_lines.append(line[0].tolist())
            candidate_horizon_lines = nms_lines(candidate_horizon_lines)
        if abs(angle) > 80:
            candidate_vertical_lines.append(line[0].tolist())
            candidate_vertical_lines = nms_lines(candidate_vertical_lines)
    return candidate_horizon_lines, candidate_vertical_lines

def lines_contour_inter(lines, contour):
    inter_list = []
    for line in lines:
        x1, y1, x2, y2 = line
        top = min(contour[contour[:, 0] == x1][:, 1])
        bottom = max(contour[contour[:, 0] == x2][:, 1])
        inter_list.append([[x2, bottom], [x1, top]])
    return inter_list

def blocks_argsort_x(blocks):
    blocks_x = [block[0] for block in blocks]
    ids = np.argsort(blocks_x)
    return ids

def match_corners(block_corners, rect_corners, corner_names):
    type_dict = {}
    dis_matrix = np.zeros((4, 4), dtype=np.float32)
    for i in range(len(block_corners)):
        for j in range(len(rect_corners)):
            x1, y1 = block_corners[i]
            x2, y2 = rect_corners[j]
            dis_matrix[i, j] = math.sqrt((x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2))
    max_hinge = max(CORNER_MAX_DIS, np.max(dis_matrix) * 0.22)
    block_ids, rect_ids = linear_sum_assignment(dis_matrix)
    for block_idx, rect_idx, corner_name in zip(block_ids, rect_ids, corner_names):
        dis = dis_matrix[block_idx, rect_idx]
        final_pt = rect_corners[rect_idx] if dis > max_hinge else block_corners[block_idx]
        type_dict[corner_name] = final_pt
    return type_dict

def compute_zone_range(prev_block):
    RBx, RBy = prev_block["RB"]
    RTx, RTy = prev_block["RT"]
    LBx, LBy = prev_block["LB"]
    LTx, LTy = prev_block["LT"]
    top = min(RTy * 2 - LTy, LTy * 2 - RTy)
    bottom = max(RBy * 2 - LBy, LBy * 2 - RBy)
    return top, bottom

def enhance_image(image):
    """
    图片增强
    """
    imfloat = np.float32(image) / 255
    imblur = cv2.blur(imfloat, (101, 101), cv2.BORDER_CONSTANT)
    rim = (imfloat / imblur) * 255
    rim = np.clip(rim, 0, 255)
    rim = np.uint8(rim)
    return rim

def bright_image(image):
    """
    图像对比度提升
    """
    alpha = 1.5
    beta = 50
    adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    return adjusted

def warp_img(endpoint_dict, src_img):
    """
    仿射变换
    """
    zonesize = 224
    src_pts = [endpoint_dict["LT"], endpoint_dict["RT"], endpoint_dict["RB"], endpoint_dict["LB"]]
    dst_pts = [[0, 0], [zonesize, 0], [zonesize, zonesize], [0, zonesize]]
    src_pts_npy = np.array(src_pts, dtype=np.float32)
    dst_pts_npy = np.array(dst_pts, dtype=np.float32)
    transformer = cv2.getPerspectiveTransform(src_pts_npy, dst_pts_npy)
    AffineImg = cv2.warpPerspective(src_img, transformer, (zonesize, zonesize))
    return AffineImg

def warp_qr(src_img, pos):
    """
    对二维码进行仿射变换
    """
    zonesize = 256
    pos = np.squeeze(pos)
    shift_matrix = np.array([[-8, -8], [8, -8], [8, 8], [-8, 8]])
    pos += shift_matrix
    src_pts = pos.tolist()
    dst_pts = [[0, 0], [zonesize, 0], [zonesize, zonesize], [0, zonesize]]
    src_pts_npy = np.array(src_pts, dtype=np.float32)
    dst_pts_npy = np.array(dst_pts, dtype=np.float32)
    transformer = cv2.getPerspectiveTransform(src_pts_npy, dst_pts_npy)
    AffineImg = cv2.warpPerspective(src_img, transformer, (zonesize, zonesize))
    return AffineImg

def clusterByDistance(centers, angles, median_angle, paper_half_width, eps):
    """
    聚类所有中心位置
    """
    points = []
    for center, angle in zip(centers, angles):
        cx, cy = center
        if abs(angle - median_angle) > 12:
            refine_y = cy
        else:
            refine_y = angle * math.pi / 180 * (paper_half_width - cx) + cy
        points.append((paper_half_width, refine_y))
    disnpy = np.array(points)
    model = sc.DBSCAN(eps=eps, min_samples=1)
    cluster_result = model.fit_predict(disnpy)
    cls_dict = {}
    for idx in range(len(cluster_result)):
        class_idx = cluster_result[idx]
        if class_idx in cls_dict.keys():
            cls_dict[class_idx].append(idx)
        else:
            cls_dict[class_idx] = [idx]
    return cls_dict

def rotate_rect_refine(rorate_rect):
    """
    调整旋转矩形
    """
    center, ori_wh, angle = rorate_rect
    if angle > 45:
        ori_w, ori_h = ori_wh
        angle = angle - 90
        dst_rect = (center, (ori_h, ori_w), angle)
    else:
        dst_rect = rorate_rect
    return dst_rect
    
def match_boxes(pos_char_list, line_rects):
    """
    匹配按照模版读取的 pos char 和候选的 boxes
    """
    pos_char_num = []
    for inner_list in pos_char_list:
        valid_num = 0
        for pos, char_id in inner_list:
            if char_id is not None:
                valid_num += 1
        pos_char_num.append(valid_num)
    box_ratio = [item[1][0] / item[1][1] for item in line_rects]
    box_ratio_diff = np.abs(1 - np.array(box_ratio) / pos_char_num[0])
    box_valid_start = np.where(box_ratio_diff < 0.33)[0]
    if len(box_valid_start) != 0:
        return box_valid_start[0]
    else:
        return -1

def analyze_boxes(contour_candidates, box_candidates, pos_char_lists, paper_width):
    """
    对所有过滤的box进行筛选, 跟词典进行匹配
    """
    final_box_dict = {}
    paper_half_width = paper_width // 2
    width_list = []
    height_list = []
    center_list = []
    angle_list = []
    rect_list = []
    for idx in range(len(contour_candidates)):
        rotate_rect = cv2.minAreaRect(contour_candidates[idx])
        rotate_rect = rotate_rect_refine(rotate_rect)
        rect_list.append(rotate_rect)
        width_list.append(rotate_rect[1][0])
        height_list.append(rotate_rect[1][1])
        center_list.append(rotate_rect[0])
        angle_list.append(rotate_rect[2])
    median_height = np.median(height_list)
    median_angle = np.median(angle_list)
    cls_dict = clusterByDistance(center_list, angle_list, median_angle, paper_half_width, eps=median_height // 3)
    MAX_LINES = len(pos_char_lists)
    line_idx = 0
    for value in cls_dict.values():
        if line_idx == MAX_LINES:
            break
        pos_char_list = pos_char_lists[line_idx]
        line_boxes = [box_candidates[idx] for idx in value]
        line_rects = [rect_list[idx] for idx in value]
        sort_ids = np.argsort(np.array(line_boxes)[:, 0])
        line_boxes = [line_boxes[idx] for idx in sort_ids]
        line_rects = [line_rects[idx] for idx in sort_ids]
        box_start_idx = match_boxes(pos_char_list, line_rects)
        if box_start_idx == -1:
            continue
        for idx in range(min(len(pos_char_list), len(line_boxes) - box_start_idx)):
            box_idx = box_start_idx + idx
            final_box_dict[line_boxes[box_idx]] = pos_char_list[idx]
        line_idx += 1
    return final_box_dict, median_height

def contour_to_convex(contour):
    """
    计算轮廓的外接内接矩形的顶点
    """
    rect = cv2.minAreaRect(contour)
    cx, cy = rect[0]
    w, h = rect[1]
    angle = rect[2]
    dstrect = ((cx, cy), (w - 8, h - 8), angle) # 8 为缩进的距离
    outbox = cv2.boxPoints(dstrect)
    outbox = np.int0(outbox)
    xysum = outbox[:, 0] + outbox[:, 1]
    xydif = outbox[:, 0] - outbox[:, 1]
    lt_pt = outbox[np.argmin(xysum)]
    rb_pt = outbox[np.argmax(xysum)]
    lb_pt = outbox[np.argmin(xydif)]
    rt_pt = outbox[np.argmax(xydif)]
    block_corners = [lt_pt, rt_pt, rb_pt, lb_pt]
    type_dict = match_corners(block_corners, block_corners, CORNER_NAMES)
    return type_dict


def get_cell_list(pos_char_list, interval):
    """
    切分 pos char 列表
    """
    cell_list = []
    if interval[1] > 1:
        cell_list = [[item] for item in pos_char_list]
    else:
        cell = []
        for i in range(len(pos_char_list)):
            pos_char = pos_char_list[i]
            if pos_char[1] is None:
                if len(cell) != 0:
                    cell_list.append(cell)
                    cell = []
                else:
                    continue
            else:
                cell.append(pos_char)
        if len(cell) != 0:
            cell_list.append(cell)
    if len(cell_list) == 1:
        cell_list = [pos_char_list]
    return cell_list


def bbox_iou(rect1, rect2):
    """
    iou
    """
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    xmin = max(x1, x2)
    xmax = min(x1 + w1, x2 + w2)
    ymin = max(y1, y2)
    ymax = min(y1 + h1, y2 + h2)
    interx = max(0, xmax - xmin)
    intery = max(0, ymax - ymin)
    interarea = interx * intery
    area2 = w2 * h2
    iou = interarea / area2
    return iou
