

from openpyxl import Workbook
from openpyxl.drawing.image import Image, _import_image
from openpyxl.utils.units import pixels_to_points, BASE_COL_WIDTH
from openpyxl.styles import Alignment

import io
import math


IMAGE_SIZE = 64
TEXT_SIZE = 64
BASE_CHAR = 65


class ExcelWorkBook(object):

    def __init__(self):
        self.wb = Workbook()

    def save(self, file_name):
        self.wb.save(file_name)

    def create_sheet(self, title, index=0):
        return self.wb.create_sheet(title=title, index=index)

    @staticmethod
    def add_header(sheet, headers, row: int = 1):
        """
        添加表头
        :param sheet: 工作区
        :param headers: 表头名称列表
        :param row: 表头所在的行号
        :return:
        """
        col_names = [chr(BASE_CHAR + i) for i in range(len(headers))]
        for idx, header in enumerate(headers):
            cell_line_number = col_names[idx] + str(row)
            sheet[cell_line_number] = header

    @staticmethod
    def add_img(sheet, img, row, col):
        """
        插入图片
        :param sheet: 工作区
        :param img: PIL.Image对象
        :param row: 单元格行
        :param col: 单元格列
        :return:
        """
        W, H = img.size
        img = RImage(img)
        ratio = int(round(W / H))

        h = pixels_to_points(IMAGE_SIZE)
        w = math.ceil(IMAGE_SIZE / BASE_COL_WIDTH) * ratio
        sheet.column_dimensions[col].width = w
        sheet.row_dimensions[row].height = h
        img.width, img.height = IMAGE_SIZE * ratio, IMAGE_SIZE
        sheet.add_image(img, col + str(row))

    @staticmethod
    def add_text(sheet, text, row, col, alignment=False):
        """
        插入文本数据
        :param sheet: 工作区
        :param text: 待插入文本
        :param row: 单元格行
        :param col: 单元格列
        :param alignment:
        :return:
        """
        sheet[col + str(row)] = str(text) if text is not None else ''
        sheet.column_dimensions[col].width = math.ceil(TEXT_SIZE / BASE_COL_WIDTH)
        if alignment:
            sheet[col + str(row)].alignment = Alignment(wrapText=True)


class RImage(Image):

    def _data(self):
        """
        为了适用于内存中的图片对象
        """
        img = _import_image(self.ref)

        fp = io.BytesIO()
        img.save(fp, format="png")
        fp.seek(0)

        return fp.read()
