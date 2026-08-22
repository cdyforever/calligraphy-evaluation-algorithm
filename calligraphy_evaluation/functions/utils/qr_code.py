# -*- coding: utf-8 -*-
import qrcode
from io import BytesIO
from PIL import Image


class GenerateQRCodeError(Exception):

    def __str__(self):
        return "二维码生成失败"


def gen_qrcode(string, path=None, logo_path=None):
    """
    params
    string: 二维码包含字符串内容
    path: 二维码保存路径, 默认不传返回byte类型数据
    logo_path: 二维码中心logo
    """
    try:
        qr = qrcode.QRCode(
            # 25*25     二维码的版本号，每一个版本号对应一个尺寸，这里尺寸不是图片的大小而的是二维码长宽被分成的份数
            version=None,
            # 纠错容量，指二维码不完整时可以正常识别出原信息的概率（ERROR_CORRECT_H的纠错率最高）
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            # 生成图片的像素
            box_size=8,
            # 二维码边框宽度
            border=1,
        )
        # string为想要打开的链接
        qr.add_data(string)
        # 用make()方法生成图片
        qr.make(fit=True)
        # 得到二维码对象，并可以通过修改fill_color、back_color参数来调整小格子颜色和背景色
        img = qr.make_image(fill_color='black', back_color='white')
        # 将图片转换为RGBA格式
        img = img.convert("RGBA")

        if logo_path:
            # 添加logo，打开logo照片
            icon = Image.open(logo_path)
            # 获取图片的宽高
            img_w, img_h = img.size
            # 参数设置logo的大小
            factor = 6
            size_w = int(img_w / factor)
            size_h = int(img_h / factor)
            icon_w, icon_h = icon.size
            if icon_w > size_w:
                icon_w = size_w
            if icon_h > size_h:
                icon_h = size_h
            # 重新设置logo的尺寸
            icon = icon.resize((icon_w, icon_h), Image.ANTIALIAS)
            # 得到画图的x，y坐标，居中显示
            w = int((img_w - icon_w) / 2)
            h = int((img_h - icon_h) / 2)
            # 黏贴logo照
            img.paste(icon, (w, h), mask=None)
        if path:
            img.save(path)
        else:
            img_bytes = BytesIO()
            img.save(img_bytes, format='png')
            img_bytes = img_bytes.getvalue()
            return img_bytes
    except Exception as e:
        raise GenerateQRCodeError(str(e))


if __name__ == "__main__":
    # 二维码的链接
    info = "39JtMC000#1_2"
    # 生成的图片保存文件
    pic_path = "test.png"
    # 调用函数
    img_bytes = gen_qrcode(info)
    # print(img_bytes)
    Image.open(BytesIO(img_bytes)).show()



