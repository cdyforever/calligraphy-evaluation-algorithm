# -*- coding: utf-8 -*-
"""
    汉字特征模型，输入汉字图像（模板图像或者手写汉字图像），获取 256 维度的特征向量
    接口类型：CharModel
    作者：陈国栋
    日期：07/29/2022
"""
import cv2
import onnxruntime
import numpy as np

__all__ = ["CharModel"]


class CharModel(object):

    def __init__(self, model_dir):
        """
        汉字特征模型初始化
        7月29日更新，重新训练了汉字特征模型，模型集成了全部标准字的特征向量，模型的输入为mat类型数据，输出为跟全部标准字的余弦相似度
        模型下载地址：http://123.57.53.249/charmodel.onnx（最新版）
        """
        self.onnx_session = None
        self.size = (128, 128)
        self.onnx_path = "{}/charmodel.onnx".format(model_dir)
        self.onnx_session = onnxruntime.InferenceSession(self.onnx_path)

    def _pad(self, input_img):
        """ 输入图像进行pad """
        h, w = input_img.shape
        final_size = max(h, w)
        pad_left = (final_size - w) // 2
        pad_top = (final_size - h) // 2
        dst_img = np.zeros((final_size, final_size), dtype=np.uint8) * 255
        dst_img[pad_top: pad_top + h, pad_left: pad_left + w] = input_img
        dst = cv2.resize(dst_img, self.size, interpolation=cv2.INTER_AREA)
        return dst

    def infer(self, input_img):
        """ 模型接口，获取图像的特征向量 """
        img = self._pad(input_img)
        img = img.astype(dtype=np.float32)
        img /= 255.
        img = img[np.newaxis, :]
        img = np.expand_dims(img, axis=0)
        feature_out, euclidean_out = self.onnx_session.run(["feature_vector", "euclidean_metric"], input_feed={"input.1": img})
        feature = feature_out[0]
        cos_distance = euclidean_out[0]
        return feature, cos_distance
