import numpy as np
import cv2
from munkres import Munkres
from .crop_blocks import crop_blocks
from .util import enhance_image, compute_zone_range, match_corners
from .param import BLOCK_MAX_RATIO, BLOCK_MIN_RATIO, BLOCK_W_H_RATIO, BLOCK_THRESH, CORNER_NAMES


class TextLineAnalyze:

    def __init__(self) -> None:
        self.munkres = Munkres()
        pass

    def __call__(self, patch_img, patch_bin, book_id, pos_char_dict, block_size, user_dilate=False):
        """
        对候选区域进行分析，提取出全部的文字block
        """
        thresh_inv_img = 255 - patch_bin
        imgs_char_dict = self.block_detect(patch_img, thresh_inv_img, book_id, pos_char_dict, block_size, user_dilate)
        return imgs_char_dict
        
    def match(self, standard_x_list, block_size, block_candidate, block_endpoint_dict):
        max_size = max(len(standard_x_list), len(block_candidate))
        block_center_list = [item[0] + item[2] // 2 for item in block_candidate]
        dis_matrix = np.abs(np.array(standard_x_list)[:, np.newaxis] - np.array(block_center_list)[np.newaxis, :])
        dis_matrix[dis_matrix > block_size] = 1e7
        square_matrix = np.full((max_size, max_size), fill_value=1e7, dtype=np.int32)
        square_matrix[: len(standard_x_list), : len(block_center_list)] = dis_matrix
        match_result = self.munkres.compute(square_matrix.copy())
        final_blocks = [None for i in range(len(standard_x_list))]
        for standard_idx, candidate_idx in match_result:
            if standard_idx >= len(standard_x_list):
                continue
            if candidate_idx >= len(block_candidate):
                continue
            if square_matrix[standard_idx, candidate_idx] > 1e5:
                continue
            final_blocks[standard_idx] = block_endpoint_dict[candidate_idx]
        return final_blocks
    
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
        # 找面积最小的矩形
        rect = cv2.minAreaRect(convex)
        outbox = cv2.boxPoints(rect)# 最小外接矩形的四个点坐标,浮点数
        # 标准化坐标到整数
        outbox = np.int0(outbox) #四个点坐标转为整数
        convex = np.squeeze(convex, axis=1)
        endpoint_dict = self.convex_to_endpoint(convex, outbox)
        return convex, endpoint_dict
    
    def block_bin_fill(self, block_bin):
        height, width = block_bin.shape[:2]
        block_bin[height // 4: height * 3 // 4, width // 4: width * 3 // 4] = 255
        return block_bin

    def find_block_forward(self, thresh_img, prev_block):
        RBx, RBy = prev_block["RB"]
        RTx, RTy = prev_block["RT"]
        LBx, LBy = prev_block["LB"]
        LTx, LTy = prev_block["LT"]
        start_x = max(RBx, RTx) + 4
        block_width = max(RBx - LBx, RTx - LTx)
        top, bottom = compute_zone_range(prev_block)
        top = max(0, top)
        bottom = min(bottom, thresh_img.shape[0])
        block_bin = thresh_img[top: bottom, start_x: start_x + block_width].copy()
        self.block_bin_fill(block_bin)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(block_bin, connectivity=8)
        idx = np.argmax(stats[:, 4])
        convex, endpoint_dict = self.connect_to_endpoint_dict(labels, idx)
        for key, value in endpoint_dict.items():
            endpoint_dict[key] = value + np.array([start_x, top])
        return endpoint_dict
    
    def find_block_backward(self, thresh_img, prev_block):
        RBx, RBy = prev_block["RB"]
        RTx, RTy = prev_block["RT"]
        LBx, LBy = prev_block["LB"]
        LTx, LTy = prev_block["LT"]
        block_width = max(RBx - LBx, RTx - LTx)
        start_x = max(min(LBx, LTx) - 4 - block_width, 0)
        top, bottom = compute_zone_range(prev_block)
        top = max(0, top)
        bottom = min(bottom, thresh_img.shape[0])
        block_bin = thresh_img[top: bottom, start_x: start_x + block_width].copy()
        self.block_bin_fill(block_bin)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(block_bin, connectivity=8)
        idx = np.argmax(stats[:, 4])
        convex, endpoint_dict = self.connect_to_endpoint_dict(labels, idx)
        for key, value in endpoint_dict.items():
            endpoint_dict[key] = value + np.array([start_x, top])
        return endpoint_dict
    
    def get_valid_dict(self, pos_char_dict):
        """
        获取char_dict的有效部分(即排除None), 同时返回起始位置
        """
        all_values = [item[1] for item in pos_char_dict]
        values_npy = np.array(all_values)
        start_idx = (values_npy != None).argmax(axis = 0)
        valid_pos_char_dict = pos_char_dict[start_idx:]
        return valid_pos_char_dict
    
    def block_detect(self, src_img, thresh_img, book_id, pos_char_dict, block_size, user_dilate):
        if user_dilate:
            thresh_img = cv2.erode(thresh_img, np.ones((3, 3)))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(thresh_img, connectivity=8)
        height, width = thresh_img.shape
        valid_pos_char_dict = self.get_valid_dict(pos_char_dict)
        valid_size = len(valid_pos_char_dict)
        block_candidate = []
        size_candidate = []
        block_endpoint_dict = []
        for j in range(1, stats.shape[0]):
            x, y, w, h, area = stats[j]
            if h < height / 3:
                continue
            if w / h > BLOCK_W_H_RATIO or h / w > BLOCK_W_H_RATIO:
                continue
            if area < w * h / 3:
                continue
            convex, endpoint_dict = self.connect_to_endpoint_dict(labels, j)
            size_candidate.append(w)
            block_candidate.append((x, y, w, h, area))
            block_endpoint_dict.append(endpoint_dict)
            
        block_size = np.median(size_candidate)
        center_list = [width - (valid_size - i) * block_size + block_size // 2 for i in range(valid_size)]
        final_blocks = self.match(center_list, block_size, block_candidate, block_endpoint_dict)
        # 前向操作
        # for idx in range(len(final_blocks) - 1):
        #     prev_block = final_blocks[idx]
        #     next_block = final_blocks[idx + 1]
        #     if prev_block is not None and next_block is None:
        #         if prev_block["RT"][0] + block_size // 2 > width:
        #             break
        #         new_next_block = self.find_block_forward(thresh_img, prev_block)
        #         final_blocks[idx + 1] = new_next_block
        # # 反向操作
        # for idx in range(len(final_blocks) - 1, 0, -1):
        #     prev_block = final_blocks[idx]
        #     next_block = final_blocks[idx - 1]
        #     if prev_block is not None and next_block is None:
        #         new_next_block = self.find_block_backward(thresh_img, prev_block)
        #         final_blocks[idx - 1] = new_next_block
        block_endpoint_dict = []
        for endpoint_dict, pos_char_dict in zip(final_blocks, valid_pos_char_dict):
            if endpoint_dict is None:
                continue
            pos, char_id = pos_char_dict
            block_endpoint_dict.append((endpoint_dict, pos, char_id))
        imgs_char_dict = crop_blocks(src_img, block_endpoint_dict, book_id)
        return imgs_char_dict
