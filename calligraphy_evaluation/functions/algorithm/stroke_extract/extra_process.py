import cv2
import numpy as np
from calligraphy_evaluation.functions.algorithm.photo_process.util import enhance_image
from calligraphy_evaluation.functions.algorithm.photo_process.trajectory import Trajectory
from calligraphy_evaluation.functions.algorithm.photo_process.crop_blocks import \
        _refrain_middle_edge_line, judge_color, _bin_valid_num, _remove_noisy, \
        BG_RED, BG_GREEN, PENCIL_PEN, BLACK_PEN
from calligraphy_evaluation.functions.algorithm.photo_process.param import \
        RED_GAIN_MIN_VALUE, RED_GAIN_G, RED_GAIN_B, GRAY_UPPER_LIMIT, PENCIL_GRAY


model = Trajectory()

def _process_pencil(block_gray, enhanced_gray, block_img):
    """
    铅笔处理
    """
    thresh_value, _ = cv2.threshold(enhanced_gray, 10, 255, cv2.THRESH_OTSU + cv2.THRESH_BINARY)
    _, block_bin = cv2.threshold(enhanced_gray, thresh_value + 5, 255, cv2.THRESH_BINARY)
    blue, green, red = cv2.split(block_img)
    bg_color, value, valuemax, greentype = judge_color(red, green, blue)
    if valuemax - value > 15:
        value_use = int(value + valuemax) // 2
    else:
        value_use = int(value + valuemax * 2) // 3
    red_zone = (abs(red - green)) * (red > green) * (red > RED_GAIN_MIN_VALUE)
    green_zone = (abs(green - red)) * (green > red) * (green > RED_GAIN_MIN_VALUE)
    a = _bin_valid_num(block_bin)
    if bg_color == BG_RED:
        block_bin[red_zone > value_use] = 255
    elif bg_color == BG_GREEN:
        block_bin[green_zone > value_use] = 255
    block_bin = _refrain_middle_edge_line(block_bin)
    b = _bin_valid_num(block_bin)
    if b / a < 0.35:  # 如果填涂率很低
       block_bin[:, :] = 255
    return block_bin

def _process_pen(block_gray, enhanced_gray, block_img):
    """
    中性笔处理 
    """
    block_bin = cv2.adaptiveThreshold(
                block_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 55, 10)
    blue, green, red = cv2.split(block_img)
    bg_color, value, valuemax, greentype = judge_color(red, green, blue)
    red_zone = (abs(red - green)) * (red > green) * (red > RED_GAIN_MIN_VALUE)
    green_zone = (abs(green - red) + abs(green - blue)) * (green > red) * (green > RED_GAIN_MIN_VALUE)
    area_r = np.sum((red_zone > RED_GAIN_B).astype(np.uint8))
    area_g = np.sum((green_zone > RED_GAIN_B).astype(np.uint8))
    if area_r > 2 or area_g > 2:
        a = _bin_valid_num(block_bin)
        if bg_color == BG_RED:
            block_bin[red_zone > RED_GAIN_G] = 255
            red_hance = red.astype(np.int32) + red_zone.astype(np.int32) * 3
            block_bin[red_hance > GRAY_UPPER_LIMIT] = 255
        elif bg_color == BG_GREEN:
            block_bin[green_zone > RED_GAIN_G] = 255
            green_hance = green.astype(np.int32) + green_zone.astype(np.int32) * 3
            block_bin[green_hance > GRAY_UPPER_LIMIT] = 255
        block_bin = _refrain_middle_edge_line(block_bin)
        b = _bin_valid_num(block_bin)
    else:
        a = _bin_valid_num(block_bin)
        block_bin[enhanced_gray > GRAY_UPPER_LIMIT] = 255
        block_bin = _refrain_middle_edge_line(block_bin)
        b = _bin_valid_num(block_bin)
    if b / a < 0.35:  # 如果填涂率很低
       block_bin[:, :] = 255
    return block_bin

def redo_src_img(src_img):
    """
    重新操作
    """
    block_gray = cv2.cvtColor(src_img, cv2.COLOR_BGR2GRAY)
    enhanced_img = enhance_image(src_img)
    enhanced_gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
    """
    统计黑色区域，判断书写
    """
    black_zone = enhanced_gray[enhanced_gray < GRAY_UPPER_LIMIT]
    black_zone_median = np.median(black_zone)
    print("black_zone_median ", black_zone_median)
    """
    分别处理
    """
    if black_zone_median > PENCIL_GRAY:
        block_bin = _process_pencil(block_gray, enhanced_gray, src_img)
    else:
        block_bin = _process_pen(block_gray, enhanced_gray, src_img)
    block_bin = _remove_noisy(block_bin)
    if black_zone_median > 180:
        kernel = np.ones((3, 3), dtype=np.uint8)
        block_bin = cv2.morphologyEx(block_bin, cv2.MORPH_OPEN, kernel, iterations=1)
    return block_bin


def process_pencil(user_src):
    block_gray = cv2.cvtColor(user_src, cv2.COLOR_BGR2GRAY)
    enhanced_img = enhance_image(user_src)
    enhanced_gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
    block_bin = _process_pencil(block_gray, enhanced_gray, user_src)
    return block_bin


def process_src_img(user_mat, user_src, img_median):
    """
    重新操作
    """
    print("black_zone_median ", img_median)
    if img_median < 160:
        kernel = np.ones((3, 3), np.uint8)
        dst_img = cv2.morphologyEx(user_mat, cv2.MORPH_CLOSE, kernel)
        dst_img_2 = cv2.dilate(user_mat, kernel)
        dst_imgs = [dst_img, dst_img_2]
    else:
        kernel = np.ones((3, 3), np.uint8)
        dst_bin = process_pencil(user_src=user_src)
        dst_img_3 = model.infer(user_src)
        dst_img = cv2.morphologyEx(dst_bin, cv2.MORPH_OPEN, kernel)
        dst_img_2 = cv2.erode(user_mat, kernel)
        dst_imgs = [dst_img_3, dst_img_2, dst_img]
    return dst_imgs
