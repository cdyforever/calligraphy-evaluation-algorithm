import cv2
import numpy as np
from .util import warp_img, enhance_image
from .param import IMAGE_SIZE, NOISE_MAX_AREA, RED_GAIN, RED_THRESH, RED_GAIN_MIN_VALUE, \
                    GRAY_UPPER_LIMIT, MIN_VALID_PIXEL, RED_GAIN_G, RED_GAIN_M, RED_GAIN_B, \
                    HALF_SIZE, MIDDLE_LINE_MAX_WIDTH, MIDDLE_LINE_POS_BIAS, EDGE_LINE_POS_BIAS, EDGE_WHITE_BIAS, PENCIL_GRAY, VALID_UPPER

"""
颜色分类
"""
BG_RED = 0
BG_GREEN = 1
BG_GRAY = 2

"""
铅笔OR中性笔
"""
PENCIL_PEN = 0
BLACK_PEN = 1
BLUE_PEN = 2

def crop_blocks(src_img, block_endpoint_dict, book_id):
    """
    裁剪得到最终的文字图像列表
    """
    block_list = []
    pos_list = []
    char_list = []
    imgs_char_dict = {}
    for block in block_endpoint_dict:
        char_id = block[2]
        pos_msg = block[1]
        block_msg = block[0]
        if char_id is not None:
            block_img = warp_img(block_msg, src_img)
            block_list.append(block_img)
            pos_list.append(pos_msg)
            char_list.append(char_id)
    if len(block_list) == 0:
        return imgs_char_dict
    if "control" in book_id:
        dst_imgs, dst_bins, dst_medians = _block_analyze(block_list, blue_refrain=True)
    elif "pinyin" in book_id:
        dst_imgs, dst_bins, dst_medians = _block_analyze(block_list, triple_refrain=True)
    else:
        dst_imgs, dst_bins, dst_medians = _block_analyze(block_list)
    for img, img_bin, img_median, pos, char_id in zip(dst_imgs, dst_bins, dst_medians, pos_list, char_list):
        if block_filter(img_bin):
            continue
        imgs_char_dict[pos] = (img, img_bin, img_median, char_id)
    return imgs_char_dict


def crop_blocks_for_box(src_img, block_endpoint_dict, model):
    """
    裁剪得到最终的文字图像列表
    """
    block_list = []
    pos_list = []
    imgs_char_dict = {}
    for block in block_endpoint_dict:
        pos_msg = block[1]
        block_msg = block[0]
        if block_msg is not None:
            block_img = warp_img(block_msg, src_img)
            block_list.append(block_img)
            pos_list.append(pos_msg)
    if len(block_list) == 0:
        return {}
    dst_imgs, dst_bins, dst_medians = _block_analyze(block_list)
    for img, img_bin, img_median, pos in zip(dst_imgs, dst_bins, dst_medians, pos_list):
        if block_filter(img_bin):
            continue
        img_inv = 255 - img_bin
        char_id = model(img_inv, top=1)[0]
        imgs_char_dict[pos] = (img, img_bin, img_median, char_id)
    return imgs_char_dict


def lzz_blocks(src_img, block_endpoint_dict):
    """
    裁剪得到最终的文字图像列表
    """
    block_list = []
    pos_list = []
    char_list = []
    imgs_char_dict = {}
    for block in block_endpoint_dict:
        char_id = block[2]
        pos_msg = block[1]
        block_msg = block[0]
        if char_id is not None:
            block_img = warp_img(block_msg, src_img)
            block_list.append(block_img)
            pos_list.append(pos_msg)
            char_list.append(char_id)
    if len(block_list) == 0:
        return {}
    dst_imgs, dst_bins, dst_medians = _block_analyze(block_list)
    for img, img_bin, img_median, pos, char_id in zip(dst_imgs, dst_bins, dst_medians, pos_list, char_list):
        if block_filter(img_bin):
            continue
        imgs_char_dict[pos] = (img, img_bin, img_median, char_id)
    return imgs_char_dict


def _refrain_middle_edge_line(block_bin):
    """
    移除中线和边线（目前移除方案需要进一步优化）
    """
    block_bin_inv = 255 - block_bin
    _, labels, stats, _ = cv2.connectedComponentsWithStats(block_bin_inv, connectivity=8)
    middle_ids = []
    edge_ids = []
    for i in range(1, len(stats)):
        x, y, w, h = stats[i][:4]
        cx = x + w // 2
        cy = y + h // 2
        if w <= MIDDLE_LINE_MAX_WIDTH or h <= MIDDLE_LINE_MAX_WIDTH:
            if abs(HALF_SIZE - cx) <= MIDDLE_LINE_POS_BIAS or abs(HALF_SIZE - cy) <= MIDDLE_LINE_POS_BIAS:
                middle_ids.append(i)
            if x + w < EDGE_LINE_POS_BIAS or x > IMAGE_SIZE - EDGE_LINE_POS_BIAS:
                edge_ids.append(i)
            if y + h < EDGE_LINE_POS_BIAS or y > IMAGE_SIZE - EDGE_LINE_POS_BIAS:
                edge_ids.append(i)
    for idx in middle_ids:
        labels[labels == idx] = 0
    for idx in edge_ids:
        labels[labels == idx] = 0
    labels[labels != 0] = 255
    labels = labels.astype(np.uint8)
    block_bin = 255 - labels
    # 进一步移除边线
    block_bin[:EDGE_WHITE_BIAS, :] = 255
    block_bin[-EDGE_WHITE_BIAS:, :] = 255
    block_bin[:, :EDGE_WHITE_BIAS] = 255
    block_bin[:, -EDGE_WHITE_BIAS:] = 255
    return block_bin


def _refrain_triple_line(block_bin):
    """
    移除1/3线
    """
    block_bin_inv = 255 - block_bin
    TRIPLE_SIZE = IMAGE_SIZE // 3
    _, labels, stats, _ = cv2.connectedComponentsWithStats(block_bin_inv, connectivity=8)
    triple_ids = []
    for i in range(1, len(stats)):
        x, y, w, h = stats[i][:4]
        cx = x + w // 2
        cy = y + h // 2
        if w <= MIDDLE_LINE_MAX_WIDTH or h <= MIDDLE_LINE_MAX_WIDTH:
            if abs(TRIPLE_SIZE - cy) <= MIDDLE_LINE_POS_BIAS or abs(TRIPLE_SIZE * 2 - cy) <= MIDDLE_LINE_POS_BIAS:
                triple_ids.append(i)
    for idx in triple_ids:
        labels[labels == idx] = 0
    labels[labels != 0] = 255
    labels = labels.astype(np.uint8)
    block_bin = 255 - labels
    return block_bin


def _bin_valid_num(block_bin):
    """
    统计一个bin内的有效的部分
    """
    block_bin_inv = 255 - block_bin
    valid_num = np.sum(block_bin_inv) // 255
    return valid_num


def judge_color(r, g, b):
    """
    颜色判断
    """
    rg = r.astype(np.float32) - g.astype(np.float32)
    gr = g.astype(np.float32) - r.astype(np.float32)
    gb = g.astype(np.float32) - b.astype(np.float32)
    redzone = rg[rg > 10]
    rednum = len(redzone)
    greenzone1 = gr[gr > 10]
    greennum1 = len(greenzone1)
    greenzone2 = gb[gb > 10]
    greennum2 = len(greenzone2)
    if greennum1 > greennum2:
        greennum = greennum1
        greenzone = greenzone1
        greentype = 1
    else:
        greennum = greennum2
        greenzone = greenzone2
        greentype = 2
    if rednum > greennum and rednum > 32:
        bg_color = BG_RED
        value = np.median(redzone)
        valuemax = np.max(redzone)
    elif greennum > rednum and greennum > 32:
        bg_color = BG_GREEN
        value = np.median(greenzone)
        valuemax = np.max(greenzone)
    else:
        bg_color = BG_GRAY
        value = 0
        valuemax = 0
    value = int(value)
    return bg_color, value, valuemax, greentype

"""
*******************************铅笔处理需要反复修改*****************************************
"""
def _process_pencil(block_gray, enhanced_gray, block_img, enhanced_img):
    """
    铅笔处理
    """
    thresh_value, block_bin = cv2.threshold(enhanced_gray, 80, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 增加灰度值的判断
    # OTSU 计算出来的阈值大于 245 则清空
    if thresh_value > VALID_UPPER + 10:
        block_bin[:, :] = 255
        return block_bin
    
    blue, green, red = cv2.split(enhanced_img)
    bg_color, value, valuemax, greentype = judge_color(red, green, blue)
    value_use = int(value + valuemax) // 2
    red_zone = (abs(red - green)) * (red > green) * (red > RED_GAIN_MIN_VALUE)
    area_r = np.sum((red_zone > RED_GAIN_B).astype(np.uint8))
    if greentype == 1:
        green_zone = (abs(green - red)) * (green > red) * (green > RED_GAIN_MIN_VALUE)
        area_g = np.sum((green_zone > RED_GAIN_B).astype(np.uint8))
    else:
        green_zone = (abs(green - blue)) * (green > blue) * (green > RED_GAIN_MIN_VALUE)
        area_g = np.sum((green_zone > RED_GAIN_B).astype(np.uint8))
    if area_r > 2 or area_g > 2:
        a = _bin_valid_num(block_bin)
        if bg_color == BG_RED:
            block_tmp = block_bin.copy()
            block_tmp[red_zone > value] = 255
            c = _bin_valid_num(block_tmp)
            if c / a < 0.35:
                block_bin[:, :] = 255
            else:
                block_bin[red_zone > value_use] = 255
                # #增强红色区域  add by zxd 11/12/2024
                red_hance = red.astype(np.int32)
                block_bin[red_hance > GRAY_UPPER_LIMIT] = 255
        elif bg_color == BG_GREEN:
            block_tmp = block_bin.copy()
            block_tmp[green_zone > value] = 255
            c = _bin_valid_num(block_tmp)
            if c / a < 0.35:
                block_bin[:, :] = 255
            else:
                block_bin[green_zone > value_use] = 255
                # #增强绿色区域 add by zxd 11/12/2024
                green_hance = green.astype(np.int32)
                block_bin[green_hance > GRAY_UPPER_LIMIT] = 255
        block_bin = _refrain_middle_edge_line(block_bin)
        b = _bin_valid_num(block_bin)
    else:
        a = _bin_valid_num(block_bin)
        block_bin = _refrain_middle_edge_line(block_bin)
        b = _bin_valid_num(block_bin)
    if b / a < 0.35:  # 如果填涂率很低
       block_bin[:, :] = 255
    return block_bin

def _process_pen(block_gray, enhanced_gray, block_img, enhanced_img):
    """
    中性笔处理
    注意中性笔处理的方式
    """
    _, block_bin = cv2.threshold(enhanced_gray, 80, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blue, green, red = cv2.split(block_img)
    bg_color, value, valuemax, greentype = judge_color(red, green, blue)
    value_use = int(value + valuemax) // 2
    red_zone = (abs(red - green)) * (red > green) * (red > RED_GAIN_MIN_VALUE)
    area_r = np.sum((red_zone > RED_GAIN_B).astype(np.uint8))
    if greentype == 1:
        green_zone = (abs(green - red)) * (green > red) * (green > RED_GAIN_MIN_VALUE)
        area_g = np.sum((green_zone > RED_GAIN_B).astype(np.uint8))
    else:
        green_zone = (abs(green - blue)) * (green > blue) * (green > RED_GAIN_MIN_VALUE)
        area_g = np.sum((green_zone > RED_GAIN_B).astype(np.uint8))
    if area_r > 2 or area_g > 2:
        a = _bin_valid_num(block_bin)
        if bg_color == BG_RED:
            block_tmp = block_bin.copy()
            block_tmp[red_zone > value] = 255
            c = _bin_valid_num(block_tmp)
            if c / a < 0.5:
                block_bin[:, :] = 255
            else:
                block_bin[red_zone > value_use] = 255
                red_hance = red.astype(np.int32) + red_zone.astype(np.int32) * 3
                block_bin[red_hance > GRAY_UPPER_LIMIT] = 255
        elif bg_color == BG_GREEN:
            block_tmp = block_bin.copy()
            block_tmp[green_zone > value] = 255
            c = _bin_valid_num(block_tmp)
            if c / a < 0.5:
                block_bin[:, :] = 255
            else:
                block_bin[green_zone > value_use] = 255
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

def _process_blue(block_gray, enhanced_gray, block_img, enhanced_img):
    """
    蓝色
    """
    _, block_bin = cv2.threshold(enhanced_gray, 80, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    blue, green, red = cv2.split(block_img)
    bg_color, value, valuemax, greentype = judge_color(red, green, blue)
    value_use = int(value + valuemax) // 2
    red_zone = (abs(red - green)) * (red > green) * (red > blue) *(red > RED_GAIN_MIN_VALUE)
    area_r = np.sum((red_zone > RED_GAIN_B).astype(np.uint8))
    if greentype == 1:
        green_zone = (abs(green - red)) * (green > red) * (green > blue) * (green > RED_GAIN_MIN_VALUE)
        area_g = np.sum((green_zone > RED_GAIN_B).astype(np.uint8))
    else:
        green_zone = (abs(green - blue)) * (green > blue) * (green > RED_GAIN_MIN_VALUE)
        area_g = np.sum((green_zone > RED_GAIN_B).astype(np.uint8))
    if area_r > 2 or area_g > 2:
        a = _bin_valid_num(block_bin)
        if bg_color == BG_RED:
            block_tmp = block_bin.copy()
            block_tmp[red_zone > value] = 255
            c = _bin_valid_num(block_tmp)
            if c / a < 0.5:
                block_bin[:, :] = 255
            else:
                block_bin[red_zone > value_use] = 255
                red_hance = red.astype(np.int32) + red_zone.astype(np.int32) * 3
                block_bin[red_hance > GRAY_UPPER_LIMIT] = 255
        elif bg_color == BG_GREEN:
            block_tmp = block_bin.copy()
            block_tmp[green_zone > value] = 255
            c = _bin_valid_num(block_tmp)
            if c / a < 0.5:
                block_bin[:, :] = 255
            else:
                block_bin[green_zone > value_use] = 255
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

def _block_process(block_img, blue_refrain=False):
    """
    单独对一个block进行处理
    """
    block_gray = cv2.cvtColor(block_img, cv2.COLOR_BGR2GRAY)
    enhanced_img = enhance_image(block_img)
    enhanced_gray = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2GRAY)
    """
    统计黑色区域，判断书写
    """
    b, g, r = cv2.split(enhanced_img)
    non_color = cv2.max(g, r)
    blue_map = b.astype(np.float32) - non_color.astype(np.float32)
    blue_zone = blue_map[blue_map > 15]
    black_zone = non_color[non_color < GRAY_UPPER_LIMIT]
    # 要求必须大于一定数值，排除噪声干扰
    if len(black_zone) > 64:
        black_zone_median = np.median(black_zone)
    else:
        black_zone_median = 255
    writing_type = None
    if black_zone_median > VALID_UPPER:
        block_bin = enhanced_gray.copy()
        block_bin[:, :] = 255
    elif len(blue_zone) > 32 and np.median(blue_zone) > 20:
        writing_type = BLUE_PEN
        block_bin = _process_blue(block_gray, enhanced_gray, block_img, enhanced_img)
    elif black_zone_median > PENCIL_GRAY:
        writing_type = PENCIL_PEN
        block_bin = _process_pencil(block_gray, enhanced_gray, block_img, enhanced_img)
    else:
        writing_type = BLACK_PEN
        block_bin = _process_pen(block_gray, enhanced_gray, block_img, enhanced_img)
    thresh_img = _remove_noisy(block_bin)
    return thresh_img, black_zone_median


def _block_analyze(block_list, blue_refrain=False, triple_refrain=False):
    """
    按顺序进行处理
    """
    block_length = len(block_list)
    dst_bins = []
    dst_imgs = []
    dst_medians = []
    for i in range(block_length):
        block_img = block_list[i]
        block_bin, black_zone_median = _block_process(block_img, blue_refrain)
        if triple_refrain:
            block_bin = _refrain_triple_line(block_bin)
        dst_bins.append(block_bin)
        dst_imgs.append(block_img)
        dst_medians.append(black_zone_median)
    return dst_imgs, dst_bins, dst_medians


def _remove_noisy(thresh_img):
    thresh_img = 255 - thresh_img
    _, labels, stats, _ = cv2.connectedComponentsWithStats(thresh_img, connectivity=8)
    noise_ids = []
    for i in range(1, len(stats)):
        if stats[i][4] < NOISE_MAX_AREA:
            noise_ids.append(i)
    for idx in noise_ids:
        labels[labels == idx] = 0
    labels[labels != 0] = 255
    labels = labels.astype(np.uint8)
    labels = 255 - labels
    return labels


def block_filter(block_bin):
    block_bin_inv = 255 - block_bin
    pixel_num = np.sum(block_bin_inv) // 255
    if pixel_num < MIN_VALID_PIXEL:
        return True
    else:
        return False
    