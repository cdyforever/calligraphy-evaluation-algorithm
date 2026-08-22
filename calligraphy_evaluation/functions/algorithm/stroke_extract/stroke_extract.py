import cv2
import numpy
from PIL import Image
import colorsys
import onnxruntime
import numpy as np
from calligraphy_evaluation.functions.algorithm.stroke_extract.process_masks import process_masks, process_mask_to_stroke
from calligraphy_evaluation.functions.algorithm.stroke_extract.stroke_rank import StrokeRank
from calligraphy_evaluation.functions.algorithm.stroke_extract.extra_process import redo_src_img, process_src_img
from calligraphy_evaluation.functions.algorithm.stroke_extract.param import MODEL_FILE, MODEL_SCORE_THRESH, VALID_CHAR_THRESH, CATEGORY_IDX
from calligraphy_evaluation.functions.algorithm.match_char.ocr_model import CharModel
from calligraphy_evaluation.functions.algorithm.match_char.std_chars import STD_CHARS


class StrokeExtract(object):

	"""
	使用模型提取笔划
	"""
	def __init__(self, model_dir):
		self.onnx_path = "{}/{}".format(model_dir, MODEL_FILE)
		self.charmodel = CharModel(model_dir)
		self.char_list = STD_CHARS
		self.score_thresh = MODEL_SCORE_THRESH
		self.stroke_rank = StrokeRank()
		self.onnx_session = onnxruntime.InferenceSession(self.onnx_path)

	def verify_char(self, img: numpy.ndarray, std_wd):
		char_id = std_wd.name
		std_label_index = self.char_list.index(char_id)
		_, cos_distance = self.charmodel.infer(img)
		similiarity = cos_distance[std_label_index]
		if similiarity > VALID_CHAR_THRESH:
			return True
		else:
			return False

	def score_refrain(self, scores):
		valid_ids = np.where(scores > self.score_thresh)[0]
		return valid_ids

	def __call__(self, img: numpy.ndarray, std_wd):
		img = np.array(Image.fromarray(img).convert('L'))
		img = 255 - img
		valid_char = self.verify_char(img, std_wd)
		img = cv2.merge([img, img, img])
		img2 = img.astype(dtype=np.float32)
		img2 = np.transpose(img2, (2, 0, 1))
		boxes, masks, _, scores = \
			self.onnx_session.run(["onnx::Concat_2245", "value.7", "value.3", "value"], input_feed={"x.1": img2})
		valid_ids = self.score_refrain(scores)
		if len(valid_ids) < 1:
			return None
		boxes = boxes[valid_ids]
		masks = masks[valid_ids]
		scores = scores[valid_ids]
		strokes, masks = process_masks(boxes, masks, scores)
		user_wd = self.stroke_rank(user_strokes=strokes, user_masks=masks, std_wd=std_wd, valid_char=valid_char)
		return user_wd


class StrokeExtractWithPrior(object):

	"""
	使用模型提取笔划
	"""
	def __init__(self, model_dir):
		self.onnx_path = "{}/{}".format(model_dir, 'stroke_extract_prior.onnx')
		self.charmodel = CharModel(model_dir)
		self.char_list = STD_CHARS
		self.score_thresh = 0.1
		self.stroke_rank = StrokeRank()
		self.onnx_session = onnxruntime.InferenceSession(self.onnx_path)
  
	def _get_std_color_mat(self, std_wd):
		seg_colors = self.random_colors(24)
		orders = std_wd.strokes_name
		std_mat = std_wd.mat
		std_stacked_mat = std_wd.stacked_mat
		x, y, w, h = cv2.boundingRect(std_mat)
		std_color_img = np.ones((h, w, 3), dtype=np.float32)
		for name, mat in zip(orders, std_stacked_mat[:, y: y + h, x: x + w]):
			color_idx = CATEGORY_IDX[name] - 1 if name in CATEGORY_IDX.keys() else 0
			color = seg_colors[color_idx]
			std_color_img[mat >= 127] = color
		std_color_img = std_color_img * 255
		return std_color_img

	def verify_faker(self, img: numpy.ndarray, std_wd):
		std_pixels = np.sum(std_wd.mat) // 255
		valid_pixels = np.sum(255 - img) // 255
		if valid_pixels < std_pixels // 2:
			return True
		else:
			return False

	def verify_char(self, img: numpy.ndarray, std_wd):
		char_id = std_wd.name
		std_label_index = self.char_list.index(char_id)
		_, cos_distance = self.charmodel.infer(255 - img)
		similiarity = cos_distance[std_label_index]
		if similiarity > VALID_CHAR_THRESH:
			return True
		else:
			return False

	def score_refrain(self, scores):
		valid_ids = np.where(scores > self.score_thresh)[0]
		return valid_ids

	def __call__(self, img: numpy.ndarray, std_wd):
		""" img: 白底黑字，二值化图像
		"""
		char_id = std_wd.name
		std_strokes_len = len(std_wd.strokes_name)
		ifFaker = self.verify_faker(img, std_wd)
		valid_char = self.verify_char(img, std_wd)
		# 如果判定为有问题样本则直接返回空图片
		if not valid_char and ifFaker:
			return None

		# 如果是单个笔划的情况，应该这么处理，防止出现
		if "_" in char_id and std_strokes_len == 1:
			strokes, masks, scores = process_mask_to_stroke(255 - img)
			user_wd = self.stroke_rank(user_strokes=strokes, user_masks=masks, user_scores=scores,std_wd=std_wd)
		else:
			x, y, w, h = cv2.boundingRect(255 - img)
			img_np = img[y: y + h, x: x + w, np.newaxis]
			img_np = np.concatenate([img_np, img_np, img_np], axis=2).astype(np.float32)
			std_color_mat = self._get_std_color_mat(std_wd)
			std_img_np = cv2.resize(std_color_mat, (w, h))
			img_np = (std_img_np + img_np) / 2
			resize_ratio = min(112 / min(w, h), 144 / max(w, h))
			dst_w, dst_h = int(w * resize_ratio), int(h * resize_ratio)
			img_np = cv2.resize(img_np, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
			img_np = np.transpose(img_np, (2, 0, 1))
			boxes, masks, _, scores = \
				self.onnx_session.run(["boxes.35", "value.7", "value.3", "value"], input_feed={"image": img_np[[2, 1, 0]]})
			valid_ids = self.score_refrain(scores)
			if len(valid_ids) < 1:
				return None
			boxes = boxes[valid_ids]
			masks = masks[valid_ids]
			scores = scores[valid_ids]
			boxes = self.restore_size(boxes, rect=(x, y, w, h))
			strokes, masks, scores = process_masks(boxes, masks, scores)
			user_wd = self.stroke_rank(user_strokes=strokes, user_masks=masks, user_scores=scores, std_wd=std_wd)
		return user_wd

	def second_extract(self, user_mat, user_src, img_median, std_wd):
		"""
		重新评测会调用当前的接口
		"""
		dst_imgs = process_src_img(user_mat, user_src, img_median)
		for dst_img in dst_imgs:
			x, y, w, h = cv2.boundingRect(255 - dst_img)
			if w < 12 and h < 12:
				return None, dst_img
			img_np = dst_img[y: y + h, x: x + w, np.newaxis]
			img_np = np.concatenate([img_np, img_np, img_np], axis=2).astype(np.float32)
			std_color_mat = self._get_std_color_mat(std_wd)
			std_img_np = cv2.resize(std_color_mat, (w, h))
			img_np = (std_img_np + img_np) / 2
			resize_ratio = min(112 / min(w, h), 144 / max(w, h))
			dst_w, dst_h = int(w * resize_ratio), int(h * resize_ratio)
			img_np = cv2.resize(img_np, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
			img_np = np.transpose(img_np, (2, 0, 1))
			boxes, masks, _, scores = \
				self.onnx_session.run(["boxes.35", "value.7", "value.3", "value"], input_feed={"image": img_np[[2, 1, 0]]})
			valid_ids = self.score_refrain(scores)
			if len(valid_ids) < 1:
				return None, dst_img
			boxes = boxes[valid_ids]
			masks = masks[valid_ids]
			scores = scores[valid_ids]
			boxes = self.restore_size(boxes, rect=(x, y, w, h))
			strokes, masks, scores = process_masks(boxes, masks, scores)
			user_wd = self.stroke_rank(user_strokes=strokes, user_masks=masks, user_scores=scores, std_wd=std_wd)
			if len(std_wd.strokes) == len(user_wd.strokes):
				break
		return user_wd, dst_img


	def redo(self, src_img: numpy.ndarray, std_wd):
		"""
		重新评测会调用当前的接口
		"""
		dst_img = redo_src_img(src_img=src_img)
		x, y, w, h = cv2.boundingRect(255 - dst_img)
		img_np = dst_img[y: y + h, x: x + w, np.newaxis]
		img_np = np.concatenate([img_np, img_np, img_np], axis=2).astype(np.float32)
		std_color_mat = self._get_std_color_mat(std_wd)
		std_img_np = cv2.resize(std_color_mat, (w, h))
		img_np = (std_img_np + img_np) / 2
		resize_ratio = min(112 / min(w, h), 144 / max(w, h))
		dst_w, dst_h = int(w * resize_ratio), int(h * resize_ratio)
		img_np = cv2.resize(img_np, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
		img_np = np.transpose(img_np, (2, 0, 1))
		boxes, masks, _, scores = \
			self.onnx_session.run(["boxes.35", "value.7", "value.3", "value"], input_feed={"image": img_np[[2, 1, 0]]})
		valid_ids = self.score_refrain(scores)
		if len(valid_ids) < 1:
			return None, dst_img, None
		boxes = boxes[valid_ids]
		masks = masks[valid_ids]
		scores = scores[valid_ids]
		boxes = self.restore_size(boxes, rect=(x, y, w, h))
		strokes, masks, scores = process_masks(boxes, masks, scores)
		user_wd, invalid_type = self.stroke_rank.redo(user_strokes=strokes, user_masks=masks, std_wd=std_wd)
		return user_wd, dst_img, invalid_type


	def restore_size(self, boxes, rect):
		x, y, w, h = rect
		bw = np.max(boxes[:, 2])
		by = np.max(boxes[:, 3])
		X1 = boxes[:, 0] / bw * w + x
		Y1 = boxes[:, 1] / by * h + y
		X2 = (boxes[:, 2] - boxes[:, 0]) / bw * w + X1
		Y2 = (boxes[:, 3] - boxes[:, 1]) / by * h + Y1
		boxes = np.concatenate([X1[:, np.newaxis], Y1[:, np.newaxis], X2[:, np.newaxis], Y2[:, np.newaxis]], axis=1)
		return boxes

	def random_colors(self, N, bright=True):
		"""
        Generate random colors.
        To get visually distinct colors, generate them in HSV space then
        convert to RGB.
        """
		brightness = 1.0 if bright else 0.7
		hsv = [(i / N, 1, brightness) for i in range(N)]
		colors = list(map(lambda c: colorsys.hsv_to_rgb(*c), hsv))
		return colors


