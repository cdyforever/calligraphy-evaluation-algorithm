# -*- coding: utf-8 -*-
# @Time : 2022/7/19 16:50
# @Author : jinqiu
# @Site :
# @File : record.py
# @Software: PyCharm


class UserCharRecord(object):
    """
    用户书写记录
    """

    def __init__(self, guid: str = None,  # 用户ID
                 page_id: str = None,  # 字帖ID
                 char_id: str = None,  # 汉字类型
                 write_type: str = None,  # 书写类型
                 char_pos: list = None,  # 汉字位置（格子位置）第n行第n列
                 time: str = None,  # 书写上传时间（当前系统时间服务器）
                 stroke_arr: list = None,  # 书写轨迹（轨迹，时间戳列表）
                 invalid_label: int = None,  # 书写无效标签
                 order_label: bool = None,  # 笔顺标签
                 num_star: int = None,  # 星星数量
                 score: dict = None,  # 整体、部件、笔画分数（字典）
                 labels: dict = None,  # 评测标签
                 metric: dict = None,  # 评测数值
                 meta: dict = None,  # 汉字元信息
                 text: dict = None,  # 评估问题（字典）
                 image_url: str = None,  # 汉字书写图片地址
                 _id: str = None):  # 书写记录序列号
        self.guid = guid
        self.record_id = _id
        self.page_id = page_id
        self.char_id = char_id
        self.write_type = write_type
        self.char_pos = char_pos
        self.time = time
        self.num_star = num_star
        self.score = score
        self.labels = labels
        self.metric = metric
        self.meta = meta
        self.text = text
        self.stroke_arr = stroke_arr
        self.invalid_label = invalid_label
        self.order_label = order_label
        self.image_url = image_url

    def keys(self):
        return ('guid', 'record_id', 'page_id', 'char_id', 'write_type', 'char_pos', 'time', 'num_star', 'score',
                'labels', 'metric', 'meta', 'text', 'stroke_arr', 'invalid_label', 'order_label', 'image_url')

    def __getitem__(self, item: str):
        return getattr(self, item)

    def to_dict(self):
        return dict(self)
