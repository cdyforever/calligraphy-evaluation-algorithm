import cv2
import numpy as np
from .utils import get_stroke
from .param import MASK_SIZE, MASK_IOU_THRESH, MASK_MIN_AREA

def get_strokes_from_stroke_mat(stroke_mats, scores):
	"""
	通过笔划图像获取笔划轨迹
	修改后的版本，同时过滤
	注意断言长度相同
	"""
	save_masks = []
	save_scores = []
	stroke_arrays = []
	for stroke_mat, score in zip(stroke_mats, scores):
		stroke_array = get_stroke(stroke_mat)
		if stroke_array is not None:
			stroke_arrays.append(stroke_array)
			save_masks.append(stroke_mat)
			save_scores.append(score)
	return stroke_arrays, save_masks, save_scores


def split_mask(input_mask):
	"""
	mask 仅保留有效的部分，同时如果多个mask在同一张图，则分离
	"""
	contours = cv2.findContours(input_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
	area_list = [cv2.contourArea(con) for con in contours]
	idx_list = np.argsort(area_list)
	for idx in idx_list[:-1]:
		contour = contours[idx]
		cv2.fillPoly(input_mask, [contour], 0)
	_, input_mask = cv2.threshold(input_mask, 10, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
	# 第二次
	_, labels, stats, _ = cv2.connectedComponentsWithStats(input_mask, connectivity=8)
	dst_masks = []
	for idx in range(1, len(stats)):
		# 最小 mask 面积不得小于 3
		stat = stats[idx]
		if stat[4] < MASK_MIN_AREA:
			continue
		empty_mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
		empty_mask[labels == idx] = 255
		dst_masks.append(empty_mask)
	return dst_masks

def mask_iou(mask1, mask2):
	"""
	获取两个 mask 的 IOU
	"""
	mask1 = mask1 // 255
	mask2 = mask2 // 255
	mask_inter = np.logical_and(mask1, mask2)
	sum1, sum2, sum_inter = map(np.sum, [mask1, mask2, mask_inter])
	iou = 1.0 * sum_inter / min(sum1, sum2)
	return iou

def mask_process(masks, boxes, scores):
	"""
	根据模型输出结果获取最终的mask, 这里会对mask进行修正, 分离离散的mask, 保留有效的mask
	"""
	final_masks = []
	final_scores = []
	for mask, box, score in zip(masks, boxes, scores):
		mask = mask[0] * 255
		mask = mask.astype(np.uint8)
		box = [int(item) for item in box]
		startx, starty, endx, endy = box

		boxw = endx - startx
		boxh = endy - starty

		# 强制要求box大于1
		if boxw <= 1 or boxh <= 1:
			continue
  
		mask_norm = cv2.resize(mask, (boxw, boxh), interpolation=cv2.INTER_CUBIC)
		maskmap = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
		h, w = maskmap[starty: endy, startx: endx].shape
		maskmap[starty: endy, startx: endx] = mask_norm.copy()[:h, :w]


		dst_masks = split_mask(maskmap)
		final_masks.extend(dst_masks)
		scores = [score for i in range(len(dst_masks))]
		final_scores.extend(scores)
	return final_masks, final_scores

def mask_add(mask_a, mask_b):
	"""
	mask 融合
	"""
	final_mask = cv2.bitwise_or(mask_a, mask_b)
	return final_mask

def process_masks(boxes, masks, scores):
	"""
	处理所有获取的 mask 这里采用 iou 进行抑制
	"""
	masks, scores = mask_process(masks, boxes, scores)
	# for mask, score in zip(masks, scores):
	# 	print(score)
	# 	cv2.imshow("s", mask)
	# 	cv2.waitKey(0)
	sort_ids = np.argsort(-np.array(scores))
	keep = []
	while(sort_ids.size):
		i = sort_ids[0]
		keep.append(i)
		if sort_ids.size == 1:
			break
		select_mask = masks[i]
		# other_ids = sort_ids[1:]
		mask_ious = [mask_iou(select_mask, masks[idx]) for idx in sort_ids[1:]]
		# idx = np.where(np.array(mask_ious) < MASK_IOU_THRESH)[0]
		idt = np.where(np.array(mask_ious) > MASK_IOU_THRESH)[0]
		while len(idt) > 0:
			chose_idx = sort_ids[idt[0] + 1]
			if scores[chose_idx] > 0.5:
				select_mask = mask_add(select_mask, masks[chose_idx])
			sort_ids = np.concatenate((sort_ids[:idt[0] + 1], sort_ids[idt[0] + 2:]))
			mask_ious = [mask_iou(select_mask, masks[idx]) for idx in sort_ids[1:]]
			idt = np.where(np.array(mask_ious) > MASK_IOU_THRESH)[0]
		masks[i] = select_mask
		sort_ids = sort_ids[1:]
	final_masks = [masks[id] for id in keep]
	final_scores = [scores[id] for id in keep]
	stroke_arrays, final_masks, final_scores = get_strokes_from_stroke_mat(final_masks, final_scores)
	return stroke_arrays, final_masks, final_scores

def process_mask_to_stroke(mask):
	"""
	处理笔划的mask
	"""
	dst_masks = split_mask(mask)
	valid_masks = [dst_masks[0]]
	valid_scores = [0.999]
	stroke_arrays, valid_masks, valid_scores = get_strokes_from_stroke_mat(valid_masks, valid_scores)
	return stroke_arrays, valid_masks, valid_scores
