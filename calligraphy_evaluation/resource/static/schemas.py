# -*- coding: utf-8 -*-
# @Time : 2022/7/18 11:11
# @Author : jinqiu
# @Site :
# @File : schemas.py
# @Software: PyCharm

from cProfile import label
from marshmallow import fields

from calligraphy_evaluation.resource import BaseSchema, List, Dict


class StandardCharInfoSerializer(BaseSchema):
    """
    标准字库表数据序列化
    """
    char_id = fields.String(allow_none=False, label='字体')
    strokes = List(allow_none=True, label='标准笔画轨迹（列表）')
    h = fields.Int(allow_none=True, label='方格高度')
    w = fields.Int(allow_none=True, label='方格宽度')
    order = List(allow_none=True, label='笔顺')
    num = fields.Int(allow_none=True, label='笔画数量')
    radical = fields.String(allow_none=True, label='偏旁部首')
    structure = fields.Int(allow_none=True, label='结构类型')
    part = List(allow_none=True, label='部件组成')
    part_name = List(allow_none=True, label='部件名')
    corner = List(allow_none=True, label='拐点')
    curv_len = List(allow_none=True, label='笔划长度')
    angle = List(allow_none=True, label='笔画角度')
    len_ratio = List(allow_none=True, label='笔画角度')
    radian = List(allow_none=True, label='笔段弧度')
    radical_data = List(allow_none=True, label='偏旁数据')
    pic_url = fields.String(allow_none=True, label='汉字例字地址')
    video_url = fields.String(allow_none=True, label='汉字视频地址')
    video_front_cover_url = fields.String(allow_none=True, label='汉字视频封面地址')
    # page_pic_url = List(allow_none=True, label='单个汉字字帖图片（拼音、书写建议图片、笔顺图片）')
    page_pic_order_url = fields.String(allow_none=True, label='单个汉字字帖笔顺图片')
    page_pic_pinyin_url = fields.String(allow_none=True, label='单个汉字字帖拼音图片')
    page_pic_advice_url = fields.String(allow_none=True, label='单个汉字字帖书写建议图片')
    version = fields.String(allow_none=True, label='版本号')


class StdCharInfoSerializer(BaseSchema):
    """
    标准字库表数据序列化
    """
    char_id = fields.String(allow_none=False, label='字体')
    strokes = List(allow_none=True, label='标准笔画轨迹（列表）')
    order = List(allow_none=True, label='笔顺')
    num = fields.Int(allow_none=True, label='笔画数量')
    radical = fields.String(allow_none=True, label='偏旁部首')
    structure = fields.Int(allow_none=True, label='结构类型')
    part = List(allow_none=True, label='部件组成')
    part_name = List(allow_none=True, label='部件名')
    stroke_corner = List(allow_none=True, label='拐点')
    stroke_len = List(allow_none=True, label='笔画长度')
    stroke_focus = List(allow_none=True, label='笔画重心')
    stroke_relation = List(allow_none=True, label="笔画关系")
    seg_curvature = List(allow_none=True, label="笔段弯曲度")
    seg_ratios = List(allow_none=True, label='笔段比例')
    seg_radians = List(allow_none=True, label='笔段弧度')
    component_rect = List(allow_none=True, label='部件方框')
    component_focus = List(allow_none=True, label='部件重心')
    component_centroid = List(allow_none=True, label='部件中心')
    char_rect = List(allow_none=True, label='汉字方框')
    char_focus = List(allow_none=True, label='汉字重心')
    char_centroid = List(allow_none=True, label='汉字中心')
    radical_data = List(allow_none=True, label='偏旁数据')
    pic_url = fields.String(allow_none=True, label='汉字例字地址')
    video_url = fields.String(allow_none=True, label='汉字视频地址')
    video_front_cover_url = fields.String(allow_none=True, label='汉字视频封面地址')
    page_pic_order_url = fields.String(allow_none=True, label='单个汉字字帖笔顺图片')
    page_pic_pinyin_url = fields.String(allow_none=True, label='单个汉字字帖拼音图片')
    page_pic_advice_url = fields.String(allow_none=True, label='单个汉字字帖书写建议图片')
    version = fields.String(allow_none=True, label='版本号')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')
    status = fields.Int(allow_none=True, label='资源录入状态 0-未全部录入 1-已录入')


class ControlStdCharInfoSerializer(BaseSchema):
    """
    标准字库表数据序列化
    """
    char_id = fields.String(allow_none=False, label='控笔训练字体')
    strokes = List(allow_none=True, label='标准笔画轨迹（列表）')
    pic_url = fields.String(allow_none=True, label='汉字例字地址')
    video_url = fields.String(allow_none=True, label='汉字视频地址')
    video_front_cover_url = fields.String(allow_none=True, label='汉字视频封面地址')
    version = fields.String(allow_none=True, label='版本号')
    comments = fields.String(allow_none=True, label='备注')


class PageInfoSerializer(BaseSchema):
    """
    模板信息表表数据序列化
    """
    page_id = fields.String(allow_none=False, label='模板ID')
    page_type = fields.Int(allow_none=True, label='字贴ID')
    row_labels = List(allow_none=True, label='模板结构信息（汉字,第n行,共m行,第x列,共y列,单字区域索引）')
    video_roi_index = List(allow_none=True, label='视频点击区索引列表')
    book_id = fields.String(allow_none=True, label='书本类型（笔画本、部件本）')
    group_index = fields.Int(allow_none=True, label='汉字课（第几课）')
    image_url = fields.String(allow_none=True, label='模板图片URL地址')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')
    lesson_roi = Dict(allow_none=True, label='课程区域')


class PenInfoSerializer(BaseSchema):
    """
    点阵笔信息表数据序列化
    """
    pen_mac = fields.String(allow_none=False, label='笔MAC')
    bind_password = fields.String(allow_none=True, label='绑定密码')
    guid = fields.String(allow_none=True, label='点阵笔信息表')


class PageTempInfoSerializer(BaseSchema):
    """
    字帖信息表数据序列化
    """
    page_type = fields.Int(allow_none=True, label='字帖格式id')
    size = List(allow_none=True, label='方格行列数')
    box_size = List(allow_none=True, label='米字格大小')
    box_roi = List(allow_none=True, label='书写区域(xywh)')
    box_line_quality = fields.Float(allow_none=True, label='字帖线宽')
    box_interval_h = fields.Float(allow_none=True, label='米字格y方向间距')
    box_interval_w = fields.Float(allow_none=True, label='米字格x方向间距')
    video_roi = List(allow_none=True, label='视频点击区域(xywh)')
    invalid_roi = List(allow_none=True, label='无效区域(例字区域：行索引，列索引，模块索引)')
    write_roi = Dict(allow_none=True, label='书写区域(生字/生词/句子/古诗/名言/强化)')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')


class LessonInfoSerializer(BaseSchema):
    """
    单课分组表数据序列化
    """
    group_index = fields.Int(allow_none=False, label='汉字课（第几课）')
    book_id = fields.String(allow_none=False, label='书本类型（笔画本、部件本）')
    char_group_name = fields.String(allow_none=True, label='汉字组名称')
    book_name = fields.String(allow_none=True, label='图书名称')
    comments = fields.String(allow_none=True, label='备注')
    permission_id = fields.String(allow_none=True, label='权限id')


class MetaMobileDatasetSerializer(BaseSchema):
    """
    移动端静态资源表
    """
    version = fields.String(allow_none=False, label='版本号')
    updata_time = fields.DateTime(allow_none=True, label='更新时间')
    source_url = fields.String(allow_none=True, label='静态资源地址')
    source_size = fields.String(allow_none=True, label='静态资源地址')
    md5_code = fields.String(allow_none=True, label='MD%校验码')


class AncientCharSerializer(BaseSchema):
    """
    汉字溯源静态资源数据表
    """
    char_id = fields.String(allow_none=False, label='字体')
    pic_url = List(allow_none=True, label='汉字溯源例字图片地址列表')
    other_char_ids = List(allow_none=True, label='汉字题目例子ids（列表）')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')


class MetadataSerializer(BaseSchema):
    """
    资源元数据表
    """
    resource_id = fields.Int(allow_none=False, label='资源id')
    version = fields.String(allow_none=True, label='版本号')
    url = fields.String(allow_none=True, label='资源下载地址')
    description = fields.String(allow_none=True, label='描述')
    update_type = fields.Int(allow_none=True, label='更新类型(静态资源默认强制更新) 0：强制更新 1：一般更新')
    version_status = fields.Int(allow_none=True, label='发布状态（0-未上架；1-已上架）')
    allow_lowest_version = fields.String(allow_none=True, label='允许最低版本（低于这个要强制更新）')
    resource_type = fields.Int(allow_none=True, label='资源类型（0-静态资源；1-APP程序）')
    comments = fields.String(allow_none=True, label='备注')
    update_time = fields.String(allow_none=True, label='更新时间')
    create_time = fields.String(allow_none=True, label='创建时间')


class VoiceInfoSerializer(BaseSchema):
    """
    语音信息表数据序列化
    """
    voice_label = fields.String(allow_none=False, label='语音标签')
    voice_type = fields.Int(allow_none=True, label='声音类型, 默认为0-ruoxi')
    voice_url = fields.String(allow_none=True, label='下载地址')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')


class ClassQRCodeInfoSerializer(BaseSchema):
    """
    班级二维码表数据序列化
    """
    class_id = fields.String(allow_none=False, label='班级id')
    school_id = fields.String(allow_none=False, label='学校id')
    image_url = fields.String(allow_none=True, label='下载地址')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')


class CardInfoSerializer(BaseSchema):
    """
    卡片表数据序列化
    """
    card_id = fields.String(allow_none=False, label='卡片id')
    code = fields.String(allow_none=True, label='激活码')
    status = fields.Int(allow_none=True, label='0-未使用 1-已使用')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')
    activate_time = fields.String(allow_none=True, label='激活时间')
    guid = fields.String(allow_none=True, label='用户guid')
    package_id = fields.Int(allow_none=True, label='套餐id')


class PackageInfoSerializer(BaseSchema):
    """
    套餐数据序列化
    """
    package_id = fields.Int(allow_none=False, label='套餐id')
    book_ids = List(allow_none=True, label='图书id列表')
    value = fields.Float(allow_none=True, label='价值')
    available = fields.Int(allow_none=True, label='0-不可用 1-可用')
    comments = fields.String(allow_none=True, label='备注')
    create_time = fields.String(allow_none=True, label='创建时间')
