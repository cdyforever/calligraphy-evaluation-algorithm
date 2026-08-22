# -*- coding: utf-8 -*-
import cv2
import onnxruntime
import numpy as np
from calligraphy_evaluation.config import MODEL_DIR
from .std_chars import STD_CHARS

__all__ = ["PaddleOCR"]


class PaddleOCR(object):

    def __init__(self, model_dir):
        """
        模型下载地址：http://123.57.53.249/ppocr_qp.onnx（最新版）
        """
        self.input_h = 48
        self.input_w = 320
        self.vocal = STD_CHARS
        self.batch_size = 6
        self.onnx_path = "{}/ppocr_qp.onnx".format(model_dir)
        self.onnx_session = onnxruntime.InferenceSession(self.onnx_path)

    def preprocess(self, input_img):
        """ 输入图像进行pad """
        src_h, src_w = input_img.shape[:2]
        dst_height = self.input_h
        dst_width = self.input_w
        dst = cv2.cvtColor(input_img, cv2.COLOR_GRAY2BGR)
        dst = cv2.resize(dst, (dst_height, dst_height))
        dst = dst.astype('float32')
        dst = dst.transpose((2, 0, 1)) / 255
        dst -= 0.5
        dst /= 0.5
        padding_im = np.zeros((3, self.input_h, self.input_w), dtype=np.float32)
        padding_im[:, :, : dst_height] = dst
        input_tensor = np.expand_dims(padding_im, axis=0)
        return input_tensor
    
    def infer(self, input_img):
        """ 模型接口，获取图像的特征向量 """
        input_tensor = self.preprocess(input_img)
        # 因为只有一张图片，所以是[0][0]
        model_outs = self.onnx_session.run(["softmax_2.tmp_0"], input_feed={"x": input_tensor})[0][0]
        result_ids = []
        for out in model_outs:
            idx = np.argmax(out)
            if idx != 0 and idx != 6624:
                result_ids.append(idx)
        if len(result_ids) == 0:
            return ""
        predict_idx = max(result_ids, key=result_ids.count)
        predict_char = self.vocal[predict_idx - 1]
        return predict_char
