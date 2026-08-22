# -*- coding: utf-8 -*-
""" 二维码检测识别

    接口类型: Qrcode
    作者：陈国栋
    创建日期: 05/15/2023
    修改日期: 05/15/2023
"""
import cv2
import numpy as np
from .util import enhance_image, warp_qr
from calligraphy_evaluation.config import MODEL_DIR


class QRDetector:

    def __init__(self):
        self.detector = cv2.QRCodeDetector()
        self.we_detector = cv2.wechat_qrcode.WeChatQRCode(
        "{}/detect.prototxt".format(MODEL_DIR), 
        "{}/detect.caffemodel".format(MODEL_DIR), 
        "{}/sr.prototxt".format(MODEL_DIR), 
        "{}/sr.caffemodel".format(MODEL_DIR))
    
    def ocr_qrcode(self, patch, patch_bin, x_shift, y_shift):
        """
        综合使用opencv和pyzbar进行二维码识别
        """
        qrdict = {"parsed": None, "points": None, "pos": None}
        patch_gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        _, patch_bin_v2 = cv2.threshold(patch_gray, 20, 255, cv2.THRESH_OTSU)
        patch_resize = cv2.resize(patch, (0, 0), fx=3, fy=3, interpolation=cv2.INTER_LINEAR)
        cv_decode_0, pos_0 = self.we_detector.detectAndDecode(patch_resize)
        if len(cv_decode_0):
            cv_decode = cv_decode_0[0]
            pos = pos_0[0]
            x, y = np.amin(pos.astype(np.int32), axis=0)
            w, h = np.amax(pos.astype(np.int32), axis=0) - np.array([x, y])
            x = x // 3
            y = y // 3
            w = w // 3
            h = h // 3
            qrdict["points"] = (x + x_shift, y + y_shift, w, h)
            qrdict["parsed"] = cv_decode
            qrdict["pos"] = pos
        else:
            cv_decode_1, pos_1, _ = self.detector.detectAndDecode(patch_bin)
            cv_decode_2, pos_2, _ = self.detector.detectAndDecode(patch)
            cv_decode_3, pos_3, _ = self.detector.detectAndDecode(patch_bin_v2)
            pos = pos_1 if pos_1 is not None else pos_2
            pos = pos if pos is not None else pos_3
            cv_decode = cv_decode_1 if cv_decode_1 != "" else cv_decode_2
            cv_decode = cv_decode if cv_decode != "" else cv_decode_3
            # 存在二维码无法检测的情况，使用图像增加提升检测精度
            if pos is not None and (pos > 0).all():
                box = cv2.boundingRect(pos)
                x, y, w, h = box
                if x > 0 and y > 0 and w > 32 and h > 32:
                    warp_zonemat = warp_qr(patch_bin, pos)
                    warp_zonemat_v2 = warp_qr(patch_bin_v2, pos)
                    ori_zonemat = patch_bin[y: y + h, x: x + w]
                    ori_zonemat_v2 = patch_bin_v2[y: y + h, x: x + w]
                    zbarresult_origin = self.we_detector.detectAndDecode(ori_zonemat)[0]
                    zbarresult_origin_v2 = self.we_detector.detectAndDecode(ori_zonemat_v2)[0]
                     
                    zbarresult = zbarresult_origin if len(zbarresult_origin) else zbarresult_origin_v2
                    
                    # 阈值经常测试发现使用固定阈值更精确，后续可能有更好的方案
                    # zbar的二维码识别精度有待提升，可能与库版本有一定关系
                    zbarresult_warp = self.we_detector.detectAndDecode(warp_zonemat)[0]
                    zbarresult_warp_v2 = self.we_detector.detectAndDecode(warp_zonemat_v2)[0]
                    
                    # 二选一，但是仍然存在无法识别的情况
                    zbarresult = zbarresult if len(zbarresult) else zbarresult_warp
                    zbarresult = zbarresult if len(zbarresult) else zbarresult_warp_v2
                                        
                    qrdict["points"] = (x + x_shift, y + y_shift, w, h)
                    qrdict["pos"] = pos[0]
                    # 更信赖zbar库的结果，但是保留opencv库的结果
                    if len(zbarresult) > 0:
                        qrdict["parsed"] = zbarresult[0]
                    elif len(cv_decode) > 0:
                        qrdict["parsed"] = cv_decode        
        return qrdict

    def enhance_qrzone(self, zonemat):
        """
        增强图片，非刚需
        """
        zonemat = cv2.cvtColor(zonemat, cv2.COLOR_BGR2GRAY)
        _, zonemat = cv2.threshold(zonemat, 10, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernelclose = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        zonemat = cv2.morphologyEx(zonemat, cv2.MORPH_ERODE, kernelclose)
        return zonemat
    
    def draw(self, cvmat, pts):
        """
        绘制检测到的二维码位置，非刚需
        """
        for pt in pts:
            x, y = pt
            cv2.circle(cvmat, (x, y), 2, (0, 0, 255), 2)
        return cvmat

    def get_qrcode(self, patch, patch_bin, x_shift, y_shift):
        """
        获取二维码信息，返回为字典类型
            type: 返回二维码位置，左或者右
            name: 返回二维码对应的文字
            pos: 返回二维码的位置
        """
        qrdict = self.ocr_qrcode(patch, patch_bin, x_shift, y_shift)
        return qrdict

    # TODO: 去掉常量！
    def get_qr_rect(self, image):
        """
        粗略获取二维码的位置
        选取右上角区域,其中水平偏移3/4宽度。
        """
        height, width = image.shape[:2]
        y_shift = 0
        x_shift = width * 3 // 4
        patch_height = height // 2
        patch_width = width // 4
        patch_image = image[y_shift: y_shift + patch_height, x_shift: x_shift + patch_width]
        found, pos = self.detector.detect(patch_image)
        if pos is not None:
            qr_rect = list(cv2.boundingRect(pos))
            qr_rect[0] += x_shift
        else:
            qr_rect = None
        return qr_rect
