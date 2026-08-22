# -*- coding: utf-8 -*-
# @Time : 2022/7/18 11:10
# @Author : jinqiu
# @Site : 
# @File : models.py
# @Software: PyCharm

from calligraphy_evaluation.resource.static import mysqldb
from peewee import Model, CharField, IntegerField, TextField, FloatField, CompositeKey, DateTimeField, AutoField, \
    SmallIntegerField, DecimalField


class BaseModel(Model):
    create_time = DateTimeField(verbose_name='创建时间')
    comments = CharField(max_length=200, verbose_name='注释', null=True)

    class Meta:
        database = mysqldb


class StandardCharInfo(BaseModel):
    """
    标准字库表
    """
    char_id = CharField(max_length=10, primary_key=True, unique=True, verbose_name='字体')
    strokes = TextField(verbose_name='标准笔画轨迹（列表）')
    h = IntegerField(verbose_name='方格高度')
    w = IntegerField(verbose_name='方格宽度')
    order = CharField(max_length=200, verbose_name='笔顺')
    num = IntegerField(verbose_name='笔画数量')
    radical = CharField(max_length=4, verbose_name='偏旁部首')
    structure = IntegerField(verbose_name='结构类型')
    part = CharField(max_length=200, verbose_name='部件组成')
    part_name = CharField(max_length=200, verbose_name='部件名')
    corner = CharField(max_length=1024, verbose_name='拐点')
    curv_len = CharField(max_length=1024, verbose_name='笔划长度')
    angle = CharField(max_length=1024, verbose_name='笔画角度')
    len_ratio = CharField(max_length=1024, verbose_name='笔段比例')
    radian = CharField(max_length=1024, verbose_name='笔段弧度')
    radical_data = CharField(max_length=1024, verbose_name='偏旁数据')
    pic_url = CharField(max_length=200, null=True, verbose_name='汉字例字地址')
    video_url = CharField(max_length=1024, null=True, verbose_name='汉字视频地址')
    video_front_cover_url = CharField(max_length=1024, null=True, verbose_name='汉字视频封面地址')
    # page_pic_url = CharField(max_length=1024, null=True, verbose_name='单个汉字字帖图片（拼音、书写建议图片、笔顺图片）')
    page_pic_order_url = CharField(max_length=1024, null=True, verbose_name='单个汉字字帖笔顺图片')
    page_pic_pinyin_url = CharField(max_length=1024, null=True, verbose_name='单个汉字字帖拼音图片')
    page_pic_advice_url = CharField(max_length=1024, null=True, verbose_name='单个汉字字帖书写建议图片')
    version = CharField(max_length=200, verbose_name='版本号')


class StdCharInfo(BaseModel):
    """
    标准字库表(新)
    """
    char_id = CharField(max_length=10, primary_key=True, unique=True, verbose_name='字体')
    strokes = TextField(verbose_name='标准笔画轨迹（列表）')
    order = CharField(max_length=512, verbose_name='笔顺')
    num = IntegerField(verbose_name='笔画数量')
    radical = CharField(max_length=20, verbose_name='偏旁部首')
    structure = IntegerField(verbose_name='结构类型')
    part = CharField(max_length=512, verbose_name='部件组成')
    part_name = CharField(max_length=512, verbose_name='部件名')
    radical_data = TextField(verbose_name='偏旁数据')
    stroke_corner = TextField(verbose_name="拐点")
    stroke_len = TextField(verbose_name="笔画长度")
    stroke_focus = TextField(verbose_name="笔画重心")
    stroke_relation = TextField(verbose_name="笔画关系")
    seg_curvature = TextField(verbose_name="笔段弯曲度")
    seg_ratios = TextField(verbose_name="笔段比例")
    seg_radians = TextField(verbose_name="笔段弧度")
    component_rect = TextField(verbose_name="部件方框")
    component_focus = TextField(verbose_name="部件重心")
    component_centroid = TextField(verbose_name="部件中心")
    char_rect = TextField(verbose_name="汉字方框")
    char_focus = TextField(verbose_name="汉字重心")
    char_centroid = TextField(verbose_name="汉字中心")
    pic_url = CharField(max_length=512, null=True, verbose_name='汉字例字地址')
    video_url = CharField(max_length=512, null=True, verbose_name='汉字视频地址')
    video_front_cover_url = CharField(max_length=512, null=True, verbose_name='汉字视频封面地址')
    page_pic_order_url = CharField(max_length=512, null=True, verbose_name='单个汉字字帖笔顺图片')
    page_pic_pinyin_url = CharField(max_length=512, null=True, verbose_name='单个汉字字帖拼音图片')
    page_pic_advice_url = CharField(max_length=512, null=True, verbose_name='单个汉字字帖书写建议图片')
    version = CharField(max_length=200, verbose_name='版本号')
    status = IntegerField(verbose_name='资源录入状态 0-未全部录入 1-已录入')


class ControlStdCharInfo(BaseModel):
    """
    控笔训练标准库表
    """
    char_id = CharField(max_length=10, primary_key=True, unique=True, verbose_name='控笔训练字体')
    strokes = TextField(verbose_name='标准笔画轨迹（列表）')
    pic_url = CharField(max_length=512, null=True, verbose_name='汉字例字地址')
    video_url = CharField(max_length=512, null=True, verbose_name='汉字视频地址')
    video_front_cover_url = CharField(max_length=512, null=True, verbose_name='汉字视频封面地址')
    version = CharField(max_length=200, verbose_name='版本号')


class PenInfo(BaseModel):
    """
    点阵笔信息表
    """
    pen_mac = CharField(max_length=32, primary_key=True, unique=True, verbose_name='笔MAC')
    bind_password = CharField(max_length=6, null=True, verbose_name='绑定密码')
    guid = CharField(max_length=32, null=True, verbose_name='点阵笔信息表')


class PageTempInfo(BaseModel):
    """
    字帖信息表
    """
    page_type = AutoField(primary_key=True, unique=True, verbose_name='字帖格式id')
    size = CharField(max_length=200, null=True, verbose_name='方格行列数')
    box_size = CharField(max_length=200, verbose_name='米字格大小')
    box_roi = CharField(max_length=200, verbose_name='书写区域(xywh)')
    box_line_quality = FloatField(verbose_name='字帖线宽')
    box_interval_h = FloatField(verbose_name='米字格y方向间距')
    box_interval_w = FloatField(verbose_name='米字格x方向间距')
    video_roi = CharField(null=True, verbose_name='视频点击区域(xywh)')
    invalid_roi = TextField(verbose_name='无效区域(例字区域：行索引，列索引，模块索引)')
    write_roi = TextField(verbose_name='书写区域(生字/生词/句子/古诗/名言/强化)')


class PageInfo(BaseModel):
    """
    模板信息表库
    """
    page_id = CharField(max_length=32, primary_key=True, unique=True, verbose_name='模板ID')
    page_type = IntegerField(null=True, verbose_name='字贴ID')
    row_labels = TextField(verbose_name='模板结构信息（汉字,第n行,共m行,第x列,共y列,单字区域索引）')
    video_roi_index = TextField(verbose_name='视频点击区索引列表')
    book_id = CharField(max_length=200, null=True, verbose_name='书本类型（笔画本、部件本）')
    group_index = IntegerField(verbose_name='汉字课（第几课）')
    image_url = CharField(max_length=200, null=True, verbose_name='模板图片URL地址')
    lesson_roi = TextField(verbose_name='课程区域')


class LessonInfo(BaseModel):
    """
    单课分组表
    """
    group_index = IntegerField(verbose_name='汉字课（第几课）')
    book_id = CharField(max_length=200, verbose_name='书本类型（笔画本、部件本）')
    char_group_name = CharField(max_length=32, verbose_name='汉字组名称')
    book_name = CharField(max_length=32, verbose_name='书本名称')
    permission_id = CharField(max_length=512, verbose_name='权限id')

    class Meta:
        primary_key = CompositeKey('group_index', 'book_id')


class MetaMobile(BaseModel):
    """
    移动端静态资源表
    """
    version = CharField(max_length=32, primary_key=True, unique=True, verbose_name='版本号')
    updata_time = DateTimeField(verbose_name='更新时间')
    source_url = CharField(max_length=200, verbose_name='静态资源地址')
    source_size = CharField(max_length=200, verbose_name='静态资源地址')
    md5_code = CharField(max_length=200, verbose_name='MD%校验码')


class AncientChar(BaseModel):
    """
    汉字溯源静态资源数据表
    """
    char_id = CharField(max_length=10, primary_key=True, unique=True, verbose_name='字体')
    pic_url = TextField(verbose_name='汉字溯源例字图片地址列表')
    other_char_ids = CharField(max_length=200, verbose_name='汉字题目例子ids（列表）')


class Metadata(BaseModel):
    """
    资源元数据表
    """
    resource_id = IntegerField(primary_key=True, unique=True, verbose_name='资源id')
    version = CharField(max_length=32, verbose_name='版本号(格式为主版本+子版本+修订版本，例如：1.3.6)')
    url = CharField(max_length=512, verbose_name='资源下载地址')
    description = CharField(max_length=200, null=True, verbose_name='描述')
    update_type = SmallIntegerField(default=0, verbose_name='更新类型(静态资源默认强制更新) 0：强制更新 1：一般更新')
    version_status = SmallIntegerField(default=0, verbose_name='发布状态（0-未上架；1-已上架）')
    allow_lowest_version = CharField(max_length=32, null=True, verbose_name='允许最低版本（低于这个要强制更新）')
    resource_type = SmallIntegerField(default=0, verbose_name='资源类型（0-静态资源；1-APP程序）')
    update_time = DateTimeField(verbose_name='更新时间')


class VoiceInfo(BaseModel):
    """
    语音资源
    """
    voice_label = CharField(max_length=32, primary_key=True, unique=True, verbose_name='语音标签')
    voice_url = CharField(max_length=512, verbose_name='下载地址')
    voice_type = SmallIntegerField(default=0, verbose_name='声音类型, 默认为0-ruoxi')


class ClassQRCodeInfo(BaseModel):
    """
    班级二维码资源
    """
    class_id = CharField(max_length=32, primary_key=True, unique=True, verbose_name='班级id')
    school_id = CharField(max_length=32, verbose_name='学校id')
    image_url = CharField(max_length=512, verbose_name='图片下载地址')


class CardInfo(BaseModel):
    """
    卡片资源
    """
    card_id = CharField(max_length=32, primary_key=True, unique=True, verbose_name='卡号')
    code = CharField(max_length=32, unique=True, verbose_name='激活码')
    status = SmallIntegerField(default=0, verbose_name='0-未使用 1-已使用')
    activate_time = DateTimeField(verbose_name='激活时间')
    guid = CharField(max_length=32, verbose_name='用户guid')
    package_id = IntegerField(verbose_name='套餐id')


class PackageInfo(BaseModel):
    """
    套餐资源
    """
    package_id = IntegerField(primary_key=True, unique=True, verbose_name='套餐id')
    book_ids = CharField(max_length=512, verbose_name='图书id列表')
    value = DecimalField(max_digits=8, decimal_places=2, verbose_name='价值')
    available = SmallIntegerField(default=0, verbose_name='0-不可用 1-可用')
