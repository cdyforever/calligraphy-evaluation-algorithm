import cv2
import numpy as np
import sklearn.cluster as sc
from .util import match_corners
from .param import CORNER_NAMES, BLOCK_MAX_RATIO, BLOCK_MIN_RATIO, BLOCK_W_H_RATIO
from .crop_blocks import lzz_blocks


class LzzAnalyze:

    def __init__(self):
        pass
        
    def convex_to_endpoint(self, convex, outbox):
        xysum = convex[:, 0] + convex[:, 1]
        xydif = convex[:, 0] - convex[:, 1]
        lt_pt = convex[np.argmin(xysum)]
        rb_pt = convex[np.argmax(xysum)]
        lb_pt = convex[np.argmin(xydif)]
        rt_pt = convex[np.argmax(xydif)]
        block_corners = [lt_pt, rt_pt, rb_pt, lb_pt]
        rect_corners = outbox.tolist()
        type_dict = match_corners(block_corners, rect_corners, CORNER_NAMES)
        return type_dict

    def connect_to_endpoint_dict(self, connect_label, label_idx):
        yy, xx = np.where(connect_label == label_idx)
        points = np.concatenate((xx[:, np.newaxis], yy[:, np.newaxis]), axis=1)
        convex = cv2.convexHull(points, clockwise=True, returnPoints=True)
        rect = cv2.minAreaRect(points)
        outbox = cv2.boxPoints(rect)
        outbox = np.int0(outbox)
        convex = np.squeeze(convex, axis=1)
        endpoint_dict = self.convex_to_endpoint(convex, outbox)
        endpoint_dict["C"] = rect[0]
        return convex, endpoint_dict
    
    def remove_noisy(self, thresh_img):
        """
        移除噪音干扰
        """
        thresh_img = 255 - thresh_img
        _, labels, stats, _ = cv2.connectedComponentsWithStats(thresh_img, connectivity=8)
        noise_ids = []
        for i in range(1, len(stats)):
            if stats[i][4] < 16:
                noise_ids.append(i)
        for idx in noise_ids:
            labels[labels == idx] = 0
        labels[labels != 0] = 255
        labels = labels.astype(np.uint8)
        labels = 255 - labels
        return labels
    
    # 算法需要验证
    def analyze_blocks(self, blocks_candidate, block_size, height, width):
        center_x = width // 2
        center_y = height // 2
        block_refine_list = []
        block_size_list = []
        for idx in range(len(blocks_candidate)):
            block = blocks_candidate[idx]
            block_center = block["C"]
            ratio_y = (block["RB"][1] - block["LB"][1]) / (block["RB"][0] - block["LB"][0])
            ratio_x = (block["RB"][0] - block["RT"][0]) / (block["RB"][1] - block["RT"][1])
            block_y_refine = (center_x - block_center[0]) * ratio_y + block_center[1]
            block_x_refine = (center_y - block_center[1]) * ratio_x + block["RB"][0]
            block_real_size = block["RB"][0] - block["LB"][0]
            block_refine_list.append([block_y_refine, block_x_refine])
            block_size_list.append(block_real_size)
        block_refine = np.array(block_refine_list)
        ids = np.argsort(block_refine[:, 0])
        blocks_candidate = [blocks_candidate[idx] for idx in ids]
        block_refine_list = [block_refine_list[idx] for idx in ids]
        block_final_size = np.median(block_size_list)
        block_refine = np.array(block_refine_list)
        block_ys = np.array(block_refine[:, :1])
        block_xs = np.array(block_refine[:, 1:])
        model = sc.DBSCAN(eps=block_size / 3, min_samples=1)
        cluster_result = model.fit_predict(block_ys)
        row_num = np.max(cluster_result) + 1
        pos_x_y_list = []
        block_final_candidate_list = []
        for i in range(row_num):
            idss = np.where(cluster_result == i)[0].tolist()
            block_refine_clip = block_refine[cluster_result == i]
            blocks_candidate_clip = [blocks_candidate[idx] for idx in idss]
            col_ids = np.argsort( - block_refine_clip[:, 1])
            block_refine_clip = block_refine_clip[col_ids]
            blocks_candidate_clip = [blocks_candidate_clip[idx] for idx in col_ids]
            right_edge = width
            right_col_idx = self.col_num - 1
            for refine_item, blocks_candidate_item in zip(block_refine_clip, blocks_candidate_clip):
                refine_x = refine_item[1]
                col_idx = right_col_idx - round((right_edge - refine_x) / block_final_size)
                right_edge = refine_x
                right_col_idx = col_idx
                pos_x_y_list.append((i, col_idx))
                block_final_candidate_list.append(blocks_candidate_item)
        return pos_x_y_list, block_final_candidate_list
    
    def get_all_blocks(self, thresh_img, row_pos2char_id, with_strokes):
        if with_strokes:
            start_h_idx = 2
        else:
            start_h_idx = 0
        thresh_img = 255 - thresh_img        
        blocks_candidate = []
        block_endpoint_dict = []
        height, width = thresh_img.shape
        block_size = width // self.col_num
        row_num = round(len(row_pos2char_id) / self.col_num)
        row_size = height // (row_num + 2) if with_strokes else height // row_num
        
        thresh_img = self.remove_noisy(thresh_img)
        
        thresh_img = cv2.morphologyEx(thresh_img, cv2.MORPH_OPEN, np.ones((3, 3)))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(thresh_img, connectivity=8)
        connect_blocks = []
        for j in range(1, stats.shape[0]):
            x, y, w, h, area = stats[j]
            if w > block_size * BLOCK_MAX_RATIO or w < BLOCK_MIN_RATIO * block_size:
                continue
            if h > block_size * BLOCK_MAX_RATIO or h < BLOCK_MIN_RATIO * block_size:
                continue
            if w / h > BLOCK_W_H_RATIO or h / w > BLOCK_W_H_RATIO:
                continue
            if area < w * h / 2:
                continue
            convex, endpoint_dict = self.connect_to_endpoint_dict(labels, j)
            blocks_candidate.append(endpoint_dict)
        # 存在为空的可能性，返回空列表
        if len(blocks_candidate) == 0:
            return []
        pos_x_y_list, blocks_candidate = self.analyze_blocks(blocks_candidate, block_size, height, width)
        for endpoint_dict, pos_x_y in zip(blocks_candidate, pos_x_y_list):
            row_idx, col_idx = pos_x_y
            block_real_idx = row_idx * self.col_num + col_idx
            if block_real_idx >= len(row_pos2char_id):
                continue
            pos, char_id = row_pos2char_id[block_real_idx]
            block_endpoint_dict.append((endpoint_dict, pos, char_id))
        return block_endpoint_dict

    def __call__(self, boxes, src_img, bin_img, row_pos2char_id, template_msg, with_strokes=False):
        """
        入口
        """
        region_idx, self.bin_width, self.bin_height, self.row_num, self.col_num = template_msg        
        
        # 如果行数大于有效行数
        print(self.row_num, len(row_pos2char_id))
        if self.row_num > len(row_pos2char_id):
            row_pos2char_id = [item for row in row_pos2char_id for item in row[0]]
            ele_len = len(row_pos2char_id)
            row_pos2char_ids = [row_pos2char_id[: ele_len // 2], row_pos2char_id[ele_len // 2:]]
        else:
            row_pos2char_id = [item for row in row_pos2char_id for item in row[0]]
            row_pos2char_ids = [row_pos2char_id]
        final_imgs_char_dict = {}
        for box, row_pos2char in zip(boxes, row_pos2char_ids):
            x, y, w, h = box
            print("row_pos2char ", row_pos2char)
            patch_img = src_img[y: y + h, x: x + w]
            patch_bin = bin_img[y: y + h, x: x + w]
            block_endpoint_dict = self.get_all_blocks(patch_bin, row_pos2char, with_strokes)
            imgs_char_dict = lzz_blocks(patch_img, block_endpoint_dict)
            final_imgs_char_dict.update(imgs_char_dict)
        return final_imgs_char_dict
    