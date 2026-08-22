import cv2
import numpy as np
from enum import Enum, unique
from ... import AlgorithmUnknownQRCode
from ...preprocess.parser import ParseWriting
from .qr_detector import QRDetector
from .textline_analyze import TextLineAnalyze
from .box_analyze import BoxAnalyze
from .lzz_analyze import LzzAnalyze
from .util import analyze_boxes, get_cell_list, bbox_iou
from .rotate_image import rotate_image
from .param import MIN_SIZE_RATIO, H_W_RATIO_MIN, H_W_RATIO_MAX, WHOLE_SIZE_RAITO, LZZ_WIDTH_RATIO,LITTLE_SIZE_RATIO


@unique
class LayoutType(Enum):
    compact = 1  # 紧凑型，带char_id格子
    compact_no_label = 2  # 紧凑型，支持自由练习
    dissected = 3  # 切断型，一行中间有断开
    lzz = 4 # 练字纸
    lzz_600 = 5 # 练字纸包含笔顺

# TODO book id to layout type


class ParseCopybookPhoto(ParseWriting):

    def __init__(self):
        super().__init__()
        self.layout_func_map = {
            LayoutType.compact: self._parse_compact_layout,
            LayoutType.compact_no_label: self._parse_compact_layout_no_label,
            LayoutType.dissected: self._parse_dissected_layout,
            LayoutType.lzz: self._parse_lzz,
            LayoutType.lzz_600: self._parse_lzz
        }
        self.qrdetector = QRDetector()
        self.textline_analyzer = TextLineAnalyze()
        self.box_analyzer = BoxAnalyze()
        self.lzz_analyzer = LzzAnalyze()

    async def __call__(self, img_np: np.ndarray, page_id: str = None, srow: int = None, nrow: int = None):
        self.img_np = img_np
        self.height, self.width = self.img_np.shape[:2]
        self.img_gray_np, self.img_bin_np = self.enhance(img_np)
        self.page_id, self.srow, self.nrow, qr_rect, region_idx = self.parse_meta_info(page_id, srow, nrow)
        if self.page_id is None:
            return None, 0, 0, 0, []
        copybook_page = await self.get_copybook_page(self.page_id, load_writing_templates=False)
        layout_type, book_id = self.get_layout_type(copybook_page)
        final_box_dict, block_size, template_msg = self.parse_layout(layout_type, copybook_page, qr_rect, region_idx)
        imgs_dict = self.cut_block_to_patches(layout_type, book_id, final_box_dict, block_size, template_msg)
        patches = [{'page_id': page_id, 'pos': pos, 'char_id': char_id, 'img_np': img_bin, 'img_src': img, 'img_median': img_median, 'write_type': copybook_page.query_write_type_by_position(pos)}
                for pos, (img, img_bin, img_median, char_id) in imgs_dict.items()]
        return self.page_id, region_idx, self.srow, self.nrow, patches

    @staticmethod
    def enhance(img_np):
        height, width = img_np.shape[:2]
        paper_center = (width // 2, height // 2)
        img_gray_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2GRAY)
        img_bin_np = cv2.adaptiveThreshold(
            img_gray_np, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 55, 10)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(img_bin_np, connectivity=8)
        for idx in range(len(stats)):
            x, y, w, h, area = stats[idx]
            if paper_center[0] > x and paper_center[0] < x + w:
                continue
            if x == 0 or x + w == width or y == 0 or y + h == height:
                img_bin_np[labels == idx] = 0
        return img_gray_np, img_bin_np

    def parse_meta_info(self, page_id, srow, nrow, region_idx=0):
        """ 检测图片中的元信息，包括：二维码、锚点等
        """
        region_idx = 0
        if page_id and srow and nrow:
            qr_rect = self.qrdetector.get_qr_rect(self.img_np)
        else:
            qr_code, qr_rect = self._get_qr_code()
            if qr_code is None:
                qrdict = self.qrdetector.ocr_qrcode(self.img_np,self.img_bin_np,0,0)##对原图识别二维码
                if qrdict.get('parsed') !=None:
                    raise AlgorithmUnknownQRCode("拍摄区域不完整，可参照左上角“使用视频”")
                else:
                    raise AlgorithmUnknownQRCode("未识别到右上角的二维码，请参照左上角“使用视频”")
            page_id, srow, nrow, region_idx = self._parse_qr_code_text(qr_code)

        return page_id, srow, nrow, qr_rect, region_idx

    def get_layout_type(self, copybook_page):
        """ 获取当前照片页的布局类型
            获取方式包括：
            1. 按业务包含的book_id
            2. 按copybook_page信息
        """
        book_id = copybook_page.data["book_id"]
        if "lzz" in book_id:
            layout_type = LayoutType.lzz
        elif "600" in book_id:
            layout_type = LayoutType.lzz_600
        elif "lcp" in book_id:
            layout_type = LayoutType.compact_no_label
        elif "listen" in book_id or "pinyin" in book_id or "control" in book_id:
            layout_type = LayoutType.dissected
        else:
            layout_type = LayoutType.compact
        return layout_type, book_id

    def parse_layout(self, layout_type: LayoutType, copybook_page, anchor_rect, region_idx=0) -> list:
        """ 按布局类型，检测连续box组成的block区域，以及其中box对应pos、char_id
            输入：
                layout_type: 布局形式
                copybook_page:
                anchor_rect: 锚点位置，当前版本使用qr_rect
            返回：
                blocks: 全部书写区域
                    rect: block的矩形区域
                    pos2char: block中包含的每个pos映射到char_id
        """
        _, _ , region_w, region_h = copybook_page.data["regions"][region_idx]
        row_num, col_num = copybook_page.data["regions_size"][region_idx]
        interval = copybook_page.data["interval"]
        font_matrix = copybook_page.font_matrices[region_idx]
        pos2char_id_by_row = []
        for row in range(self.srow, self.srow + self.nrow):
            font_row = font_matrix[row]
            if font_row.any():
                pos_char_list = []
                if layout_type == LayoutType.dissected:
                    start_col = (font_row != None).argmax(axis = 0)
                else:
                    start_col = 0
                for col in range(start_col, col_num):
                    char_id = font_row[col]
                    pos_char_list.append(((region_idx, row, col), char_id))
                cell_list = get_cell_list(pos_char_list, interval)
                pos2char_id_by_row.append(cell_list)
        func = self.layout_func_map[layout_type]
        final_box_dict, block_size = func(pos2char_id_by_row, anchor_rect)
        template_msg = (region_idx, region_w, region_h, self.nrow, col_num)
        return final_box_dict, block_size, template_msg

    def cut_block_to_patches(self, layout_type, book_id, final_box_dict, block_size, template_msg) -> list:
        """ 将block切分为patch，即写字格补丁
            注：返回所有能包含的patch，不再按char_id做过滤；无效区域过滤应在parse_layout完成
        """
        imgs_dict = {}
        if layout_type == LayoutType.compact or layout_type == LayoutType.dissected:
            for box, pos_char_dict in final_box_dict.items():
                x, y, w, h = box
                patch_img = self.img_np[y: y + h, x: x + w]
                patch_bin = self.img_bin_np[y: y + h, x: x + w]
                if layout_type == LayoutType.dissected:
                    imgs_dict.update(self.textline_analyzer(patch_img, patch_bin, book_id, pos_char_dict, block_size, True))
                else:
                    imgs_dict.update(self.textline_analyzer(patch_img, patch_bin, book_id, pos_char_dict, block_size))
        elif layout_type == LayoutType.compact_no_label:
            if final_box_dict is not None:
                imgs_dict = self.box_analyzer(final_box_dict, self.img_np, self.img_bin_np, block_size, template_msg)
        elif layout_type == LayoutType.lzz:
            imgs_dict = self.lzz_analyzer(final_box_dict, self.img_np, self.img_bin_np, block_size, template_msg)
        elif layout_type == LayoutType.lzz_600:
            imgs_dict = self.lzz_analyzer(final_box_dict, self.img_np, self.img_bin_np, block_size, template_msg, with_strokes=True)
        return imgs_dict

    def _parse_compact_layout(self, row_pos2char_id, anchor_rect):
        """
        大开本
        """
        dilate_bin = cv2.dilate(self.img_bin_np, np.ones((3, 3)))
        # cv2.imwrite("dilate_bin.jpg", dilate_bin)
        contours = cv2.findContours(dilate_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        contour_candidates = []
        box_candidates = []
        for contour in contours:
            box = cv2.boundingRect(contour)
            if self._continuous_conditions(box, anchor_rect):
                box_candidates.append(box)
                contour_candidates.append(contour)
        if len(box_candidates) == 0:
            raise AlgorithmUnknownQRCode("拍摄区域不完整，请参照左上角“使用视频”")
        sort_ids = np.argsort(np.array(box_candidates)[:, 1])
        box_candidates = [box_candidates[idx] for idx in sort_ids]
        contour_candidates = [contour_candidates[idx] for idx in sort_ids]
        final_box_dict = {}
        valid_num = min(len(row_pos2char_id), len(box_candidates))
        for idx in range(valid_num):
            final_box_dict[box_candidates[idx]] = row_pos2char_id[idx][0]
        return final_box_dict, None

    def _parse_compact_layout_no_label(self, row_pos2char_id, anchor_rect):
        """
        小开本
        """
        qx, qy, qw, qh = anchor_rect
        box_candidate = None
        _, _, stats, _ = cv2.connectedComponentsWithStats(self.img_bin_np, connectivity=8)
        for j in range(1, stats.shape[0]):
            x, y, w, h, _ = stats[j]
            box = (x, y, w, h)
            if self._whole_conditions(box, anchor_rect):
                box_candidate = box
                anchor_rect = (qx - x, qy - y, qw, qh)
                break
        print(box_candidate)
        return box_candidate, anchor_rect

    def _parse_dissected_layout(self, row_pos2char_id, anchor_rect):
        """
        不连续情况下的layout
        """
        contours = cv2.findContours(self.img_bin_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        contour_candidates = []
        box_candidates = []
        for contour in contours:
            box = cv2.boundingRect(contour)
            if self._grid_conditions(box, anchor_rect):
                contour_candidates.append(contour)
                box_candidates.append(box)
        if len(box_candidates) == 0:
            raise AlgorithmUnknownQRCode("拍摄区域不完整，请参照左上角“使用视频”")
        sort_ids = np.argsort(np.array(box_candidates)[:, 1])
        box_candidates = [box_candidates[idx] for idx in sort_ids]
        contour_candidates = [contour_candidates[idx] for idx in sort_ids]
        final_box_dict, block_size = analyze_boxes(contour_candidates, box_candidates, row_pos2char_id, self.width)
        return final_box_dict, block_size
    
    def _parse_lzz(self, row_pos2char_id, anchor_rect):
        """
        LZZ
        """
        _, labels, stats, centroids = cv2.connectedComponentsWithStats(self.img_bin_np, connectivity=8)
        box_candidates = []
        for j in range(1, stats.shape[0]):
            x, y, w, h, _ = stats[j]
            box = (x, y, w, h)
            if self._continuous_conditions(box, anchor_rect, True):
                box_candidates.append(box)
        # 二次处理，主要溶解边缘部分
        img_bin_new = self.img_bin_np.copy()
        for box in box_candidates:
            x, y, w, h = box
            clip = img_bin_new[y: y + h, x: x + w // 9]
            img_bin_new[y: y + h, x: x + w // 9] = cv2.erode(clip, np.ones((1, 5)))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(img_bin_new, connectivity=8)
        box_candidates = []
        for j in range(1, stats.shape[0]):
            x, y, w, h, _ = stats[j]
            box = (x, y, w, h)
            if self._continuous_conditions(box, anchor_rect, True):
                x, y, w, h = box
                qrx, qry, qrw, qrh = anchor_rect
                # 增加二维码位置判断，必须位于下方
                if y < qry - qrh:
                    continue
                new_box = (max(x - 3, 0), y, w + 3, h)
                box_candidates.append(new_box)
        if len(box_candidates) == 0:
            raise AlgorithmUnknownQRCode("拍摄区域不完整，请参照左上角“使用视频”")
        else:
            sort_ids = np.argsort(np.array(box_candidates)[:, 1])
            box_candidates = [box_candidates[idx] for idx in sort_ids]
        return box_candidates, row_pos2char_id

    @staticmethod
    def _parse_qr_code_text(qr_code: str):
        region_idx = 0
        if qr_code:
            page_id, srow_nrow = qr_code.split("#")
            try:
                srow, nrow = map(int, srow_nrow.split("_"))
            except:
                region_idx, srow, nrow = map(int, srow_nrow.split("_"))
        else:
            page_id, srow, nrow = None, None, None
        return page_id, srow, nrow, region_idx

    def _get_qr_code(self):
        qr_zones = self._find_qr_zones()
        qr_msg = self._get_qr_msg(qr_zones)
        if qr_msg:
            qr_code = qr_msg["parsed"]
            qr_rect = qr_msg["points"]
            # 不在增加二维码必须在上半区域的判断
            # if qr_rect is not None and qr_rect[1] > self.height / 2:
            #     return None, None
            return qr_code, qr_rect
        else:
            # 尝试旋转再检测识别
            self.img_np, self.img_bin_np, self.height, self.width = rotate_image(self.img_np, self.img_bin_np, self.height, self.width)
            qr_zones = self._find_qr_zones()
            qr_msg = self._get_qr_msg(qr_zones)
            if qr_msg:
                qr_code = qr_msg["parsed"]
                qr_rect = qr_msg["points"]
                # 不在增加二维码必须在上半区域的判断
                # if qr_rect is not None and qr_rect[1] > self.height / 2:
                #     return None, None
                return qr_code, qr_rect
            return None, None

    def _get_qr_msg(self, qr_zones):
        """ 获取最终的QR，只保留上面的那个 """
        qr_msgs = []
        for zone in qr_zones:
            x, y, w, h = zone
            patch = self.img_np[y: y + h, x: x + w]
            patch_bin = 255 - self.img_bin_np[y: y + h, x: x + w]
            if patch.size != 0:  ##排除为空的情况
                qr_msg = self.qrdetector.get_qrcode(patch, patch_bin, x, y)  # (x, y)???
                if qr_msg.get("parsed") is not None:
                    if qr_msg["parsed"].find("#") != -1:
                        qr_msgs.append(qr_msg)
        qr_msgs = sorted(qr_msgs, key=lambda x: x["points"][1])
        qr_msg = None if len(qr_msgs) == 0 else qr_msgs[0]
        # 如果找到二维码，也未必意味着正确，存在翻转的情况
        if qr_msg is not None:
            qr_pts = qr_msg["pos"]
            qr_xy_sum = np.sum(qr_pts, axis=1)
            if np.argmin(qr_xy_sum) != 0 or np.argmax(qr_xy_sum) != 2:
                qr_msg = None
        return qr_msg
    
    def _find_qr_zones(self):
        """
        寻找二维码的候选区域
        """
        height, width = self.img_bin_np.shape
        if width > height:
            zone_width = height
            block_size = height // 20
        else:
            zone_width = width * 2 // 3
            block_size = height // 40
        roi_zone = self.img_bin_np[:, -zone_width:]
        v_num = height // block_size
        h_num = zone_width // block_size
        fillratiolist = []
        for i in range(1, v_num - 1):
            for j in range(1, h_num - 1):
                block_zone = roi_zone[(i - 1) * block_size: (i + 2) * block_size, 
                                      (j - 1) * block_size: (j + 2) * block_size]
                num = np.sum(block_zone) // 255
                area = block_size * block_size
                fillratio = num / area
                if fillratio < 1:
                    continue
                fillratiolist.append([i, j, fillratio])
        if len(fillratiolist) == 0:
            return []
        fillratiolist = sorted(fillratiolist, key=lambda x: x[2], reverse=True)
        qr_candidate_yx = [fillratiolist[0][:2]]
        for idx in range(1, len(fillratiolist)):
            qr_candidate_yx_npy = np.array(qr_candidate_yx)
            dis = np.max(np.abs(qr_candidate_yx_npy - fillratiolist[idx][:2]), axis=1)
            # 排除近邻区域
            if np.min(dis) < 2:
                continue
            qr_candidate_yx.append(fillratiolist[idx][:2])
        print("qr candidate num ", len(qr_candidate_yx))
        qr_candidate_list = []
        for i, j in qr_candidate_yx:
            candidate_zone = [(j - 2) * block_size + width - zone_width, (max(i - 2, 0)) * block_size,
                              block_size * 5, block_size * 5]
            qr_candidate_list.append(candidate_zone)
        return qr_candidate_list
    
    def _grid_conditions(self, box, anchor_rect=None):
        """
        分离的格子，需要满足的条件
        """
        x, y, w, h = box
        if w / self.width < MIN_SIZE_RATIO or h / self.width < LITTLE_SIZE_RATIO:
            return False
        if h * 1.0 / w < H_W_RATIO_MIN:
            return False
        if y < 1 or self.height - y - h < 1:
            return False
        if x < 4 or self.width - x - w < 4:
            return False
        if anchor_rect:
            qrx, qry, qrw, qrh = anchor_rect
            median_v = y + h // 2
            if median_v < qry:
                return False
            if bbox_iou(anchor_rect, box) > 0.5:
                return False
        return True
    
    def _continuous_conditions(self, box, qr_rect, is_lzz=False):
        """
        如果为连续的长格，则需要满足的条件
        """
        x, y, w, h = box
        qrx, qry, qrw, qrh = qr_rect
        median_v = y + h // 2
        right_edge = x + w
        if median_v < qry:
            return False
        if right_edge < qrx:
            return False
        # 练字纸
        if is_lzz:
            if w > qrw * 14 or w < qrw * 5:
                return False
            if h < qrh or h > qrh * 11:
                return False
        # 大开本
        else:
            if w < qrw * 5:
                return False
            if h < qrh:
                return False
            if h * 1.0 / w > H_W_RATIO_MAX:
                return False
            if self.width - x - w < 4:
                return False
        # print(x, y, w, h)
        if h * 1.0 / w < H_W_RATIO_MIN:
            return False
        return True
    
    def _whole_conditions(self, box, qr_rect):
        """
        对于整体box满足的条件
        """
        x, y, w, h = box
        iou_value = bbox_iou(box, qr_rect)
        if iou_value < 0.8:
            return False
        if w / self.width < 1 / 4 or h / self.height < WHOLE_SIZE_RAITO:
            return False
        if y < 1:
            return False
        return True
    