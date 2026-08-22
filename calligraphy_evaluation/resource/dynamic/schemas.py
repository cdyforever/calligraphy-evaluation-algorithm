# -*- coding: utf-8 -*-
# @Time : 2022/7/19 15:37
# @Author : jinqiu
# @Site :
# @File : schemas.py.py
# @Software: PyCharm

from marshmallow import fields, post_load

from calligraphy_evaluation.resource import BaseSchema, ObjectId, Time, List
from calligraphy_evaluation.resource.dynamic.record import UserCharRecord


class UserCharRecordSerializer(BaseSchema):
    """
    用户书写记录序列化
    """
    _id = ObjectId(label='自增ID')
    guid = fields.String(allow_none=False, label='用户ID')
    page_id = fields.String(allow_none=True, label='字帖ID')
    char_id = fields.String(allow_none=True, label='汉字类型')
    write_type = fields.Int(allow_none=True, label='书写类型')
    char_pos = List(allow_none=True, label='汉字位置（格子位置）第n个板块第n行第n列')
    time = Time(allow_none=True, label='书写上传时间（当前系统时间服务器）')
    stroke_arr = List(allow_none=True, label='书写轨迹（轨迹，时间戳列表）')
    num_star = fields.Int(allow_none=True, label='星星数量')
    score = fields.Dict(allow_none=True, label='整体、部件、笔画分数（字典）')
    labels = fields.Dict(allow_none=True, label='评测标签')
    metric = fields.Dict(allow_none=True, label='评测数值')
    meta = fields.Dict(allow_none=True, label='元信息')
    text = fields.Dict(allow_none=True, label='评估问题（字典）')
    invalid_label = fields.Int(allow_none=True, label='书写无效标签')
    order_label = fields.Bool(allow_none=True, label='笔顺正确性标签')
    image_url = fields.String(allow_none=True, label='汉字书写图片地址')

    @post_load
    def make_user_char_record(self, data, **kwargs):
        return UserCharRecord(**data)
