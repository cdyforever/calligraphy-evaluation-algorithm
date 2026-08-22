# -*- coding: utf-8 -*-
"""
    笔划特征模型，输入笔划，获取 512 维度的特征向量
    接口类型：StrokeMatchModel
    作者：陈国栋
    日期：04/22/2022
"""
import cv2
import onnxruntime
import numpy as np


__all__ = ["StrokeMatchModel"]


class StrokeMatchModel(object):

    def __init__(self, model_dir):
        """
        笔画匹配模型初始化
        7月29日更新，重新训练了笔划匹配模型，增强了复杂笔划类型的数据
        模型下载地址：http://123.57.53.249/stroke_match.onnx（最新版）
        """
        self.onnx_session = None
        self.size = (128, 128)  # 模型入口大小
        self.onnx_path = "{}/stroke_match.onnx".format(model_dir)
        self.onnx_session = onnxruntime.InferenceSession(self.onnx_path)

    def _pad(self, input_img):
        """
        输入图像进行pad
        """
        h, w = input_img.shape
        final_size = max(h, w)
        pad_left = (final_size - w) // 2
        pad_top = (final_size - h) // 2
        dst_img = np.zeros((final_size, final_size), dtype=np.uint8) * 255
        dst_img[pad_top: pad_top + h, pad_left: pad_left + w] = input_img
        dst = cv2.resize(dst_img, self.size, interpolation=cv2.INTER_AREA)
        return dst

    def infer(self, input_imgs):
        """
        模型接口，获取图像的特征向量
        """
        batch_size = len(input_imgs)
        batch_inputs = np.zeros((batch_size, 1, self.size[0], self.size[1]), dtype=np.float32)
        for idx in range(batch_size):
            batch_inputs[idx, 0, :, :] = input_imgs[idx] / 255.
        features = self.onnx_session.run(["output"], input_feed={"input": batch_inputs})[0]
        return features
