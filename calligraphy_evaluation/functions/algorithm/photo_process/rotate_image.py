# -*- coding: utf-8 -*-
import cv2
import onnxruntime
import numpy as np
from calligraphy_evaluation.config import MODEL_DIR


class Orient(object):

    def __init__(self, model_dir=MODEL_DIR):
        self.size = 224
        self.onnx_path = "{}/orient.onnx".format(model_dir)
        self.onnx_session = onnxruntime.InferenceSession(self.onnx_path)

    def preprocess(self, input_img, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
        input_img = input_img[:, :, ::-1]
        h, w = input_img.shape[:2]
        ratio = 256 / (min(h, w) * 1.0)
        newh = int(h * ratio)
        neww = int(w * ratio)
        dst_img = cv2.resize(input_img, (neww, newh), interpolation=cv2.INTER_LINEAR)
        starth = (newh - self.size) // 2
        startw = (neww - self.size) // 2
        final_img = dst_img[starth: starth + 224, startw: startw + 224, :]
        final_img = final_img.astype(np.float32) / 255.0
        input_tensor = (final_img - mean) / std
        input_tensor = input_tensor.transpose(2, 0, 1)
        input_tensor = np.expand_dims(input_tensor, axis=0).astype(np.float32)
        return input_tensor

    def infer(self, input_img):
        input_tensor = self.preprocess(input_img)
        feature_out = self.onnx_session.run(["softmax_1.tmp_0"], input_feed={"x": input_tensor})
        return feature_out

orientModel = Orient()


def rotate_image(src_img, src_bin, src_height, src_width):
    idx = np.argmax(orientModel.infer(src_img))
    print("rotate idx is ", idx)
    if idx == 0:
        return src_img, src_bin, src_height, src_width
    elif idx == 1:
        rotated_90_src = cv2.rotate(src_img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rotated_90_bin = cv2.rotate(src_bin, cv2.ROTATE_90_COUNTERCLOCKWISE)
        dst_height = src_width
        dst_width = src_height
        return rotated_90_src, rotated_90_bin, dst_height, dst_width
    elif idx == 3:
        rotated_90_src = cv2.rotate(src_img, cv2.ROTATE_90_CLOCKWISE)
        rotated_90_bin = cv2.rotate(src_bin, cv2.ROTATE_90_CLOCKWISE)
        dst_height = src_width
        dst_width = src_height
        return rotated_90_src, rotated_90_bin, dst_height, dst_width
    else:
        return src_img, src_bin, src_height, src_width
    