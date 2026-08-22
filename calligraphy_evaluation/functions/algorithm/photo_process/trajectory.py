# -*- coding: utf-8 -*-
import cv2
import onnxruntime
import numpy as np
from calligraphy_evaluation.config import MODEL_DIR

__all__ = ["Trajectory"]

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

class Trajectory(object):

    def __init__(self, model_dir=MODEL_DIR):
        """
        模型下载地址：http://123.57.53.249/ppocr_qp.onnx（最新版）
        """
        self.onnx_path = "{}/trajectory.onnx".format(model_dir)
        self.onnx_session = onnxruntime.InferenceSession(self.onnx_path)

    def preprocess(self, image, target_size=112, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        resized_image = cv2.resize(image, (target_size, target_size))
        resized_image = resized_image / 255.0
        resized_image = resized_image.transpose(2, 0, 1)
        mean = np.array(mean).reshape(-1, 1, 1)  # 调整形状为 (C, 1, 1)
        std = np.array(std).reshape(-1, 1, 1)    # 调整形状为 (C, 1, 1)
        input_tensor = (resized_image - mean) / std
        input_tensor = np.expand_dims(input_tensor, axis=0).astype(np.float32)
        input_tensor = input_tensor / 255.
        return input_tensor
    
    def infer(self, input_img):
        input_tensor = self.preprocess(input_img)
        # cv2.imshow("t", input_img)
        # cv2.waitKey(0)
        maske_out = self.onnx_session.run(["output"],input_feed={"input": input_tensor})[0]
        maske_out = sigmoid(maske_out)
        result_map = 255 - (maske_out[0, 0] * 255).astype(np.uint8)
        # cv2.imshow("ta", result_map)
        # cv2.waitKey(0)
        result_map = cv2.resize(result_map, (224, 224), cv2.INTER_LINEAR)
        return result_map
