import cv2
import numpy as np
import sklearn.cluster as sc
from .util import match_corners, enhance_image, user_houghline, bbox_iou
from .param import CORNER_NAMES, BLOCK_MAX_RATIO, BLOCK_MIN_RATIO, BLOCK_W_H_RATIO, STANDARD_X, STANDARD_Y, BLOCK_DIFF
from .crop_blocks import crop_blocks_for_box
from calligraphy_evaluation.functions.algorithm.match_char.match import LimitedCharOCR
from ... import AlgorithmUnknownQRCode
class BoxAnalyze:

    def __init__(self):
        self.recognize_model = LimitedCharOCR()
        
    def _get_standard_blocks(self):
        """
        获取标准的格子位置
        """
        standard_y = [int(item * self.bin_height) for item in STANDARD_Y]
        start_x = int(STANDARD_X[0] * self.bin_width)
        end_x = int(STANDARD_X[1] * self.bin_width)
        x_hinge = (end_x - start_x) / 7
        standard_x = [int(x_hinge * i + start_x) for i in range(8)]
        block_pos_list = []
        for i in range(self.row_num):
            top = standard_y[i * 2] + BLOCK_DIFF
            bottom = standard_y[i * 2 + 1] - BLOCK_DIFF
            col_num = self.col_num if i != 0 else self.col_num - 1
            for j in range(col_num):
                left = standard_x[j] + BLOCK_DIFF
                right = standard_x[j + 1] - BLOCK_DIFF
                block_pos_list.append([left, top, right - left, bottom - top])
        return block_pos_list
        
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

    def warp_img(self, src_img, approx, region_w, region_h):
        src_pts = np.squeeze(approx, axis=1)
        xs = np.sort(src_pts[:, 0].copy())
        ys = np.sort(src_pts[:, 1].copy())
        zonewidth = region_w
        zoneheight = region_h
        pts_sort = sorted(src_pts.tolist(), key=lambda x: x[0] + x[1])
        if len(pts_sort)>3:
            if pts_sort[1][1] > pts_sort[2][1]:
                final_pts = [pts_sort[0], pts_sort[2], pts_sort[3], pts_sort[1]]
            else:
                final_pts = [pts_sort[0], pts_sort[1], pts_sort[3], pts_sort[2]]
        else:
            raise AlgorithmUnknownQRCode("拍摄区域不完整，请参照左上角“使用视频")
        dst_pts = [[0, 0], [zonewidth, 0], [zonewidth, zoneheight], [0, zoneheight]]
        src_pts_npy = np.array(final_pts, dtype=np.float32)
        dst_pts_npy = np.array(dst_pts, dtype=np.float32)
        transformer = cv2.getPerspectiveTransform(src_pts_npy, dst_pts_npy)
        AffineImg = cv2.warpPerspective(src_img, transformer, (zonewidth, zoneheight))
        return AffineImg
    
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
    

    def get_all_blocks(self, thresh_img, block_size, region_idx, qr_rect):
        blocks_candidate = []
        thresh_img = 255 - thresh_img
        height, width = thresh_img.shape
        thresh_img = cv2.morphologyEx(thresh_img, cv2.MORPH_OPEN, np.ones((3, 3)))        
        _, labels, stats, _ = cv2.connectedComponentsWithStats(thresh_img, connectivity=8)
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
            if bbox_iou(qr_rect, (x, y, w, h)) > 0.5:
                print(x, y, w, h)
                continue
            convex, endpoint_dict = self.connect_to_endpoint_dict(labels, j)
            blocks_candidate.append(endpoint_dict)
        pos_x_y_list, blocks_candidate = self.analyze_blocks(blocks_candidate, block_size, height, width)
        block_endpoint_dict = []
        for endpoint_dict, pos_x_y in zip(blocks_candidate, pos_x_y_list):
            pos_y, pos_x = pos_x_y
            block_endpoint_dict.append((endpoint_dict, (region_idx, pos_y, pos_x)))
        return block_endpoint_dict

    def __call__(self, box, src_img, bin_img, qr_rect, template_msg):
        """
        入口
        """
        x, y, w, h = box
        patch_img = src_img[y: y + h, x: x + w]
        patch_bin = bin_img[y: y + h, x: x + w]
        region_idx, self.bin_width, self.bin_height, self.row_num, self.col_num = template_msg
        block_size = int(w / (self.col_num + 0.5))
        block_endpoint_dict = self.get_all_blocks(patch_bin, block_size, region_idx, qr_rect)        
        imgs_char_dict = crop_blocks_for_box(patch_img, block_endpoint_dict, self.recognize_model)
        return imgs_char_dict
    