# -*- coding: utf-8 -*-
# @Time : 2022/7/18 15:56
# @Author : jinqiu
# @Site :
# @File : databases.py
# @Software: PyCharm

from bson.objectid import ObjectId
import numpy as np
import datetime

from calligraphy_evaluation.resource import BaseDatabases
from calligraphy_evaluation.resource.dynamic import mongodb
from calligraphy_evaluation.resource.dynamic.schemas import UserCharRecordSerializer
from calligraphy_evaluation.resource.dynamic.record import UserCharRecord


def get_current_timestamp():
    """ 生成当前时间戳，用于插入/查询数据库 """
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


class RequestDatabaseError(Exception):

    def __init__(self, table):
        self.table = table

    def __str__(self):
        return "查询%s异常" % self.table


class DynamicResourceDatabases(BaseDatabases):
    def __init__(self):
        self._db = mongodb


class UserCharRecordDatabases(DynamicResourceDatabases):
    """
    用户书写记录库
    """

    def __init__(self):
        super(UserCharRecordDatabases, self).__init__()
        self.user_char_record_collection = self._db["UserChar_v2"]

    @staticmethod
    def _add_timestamp_in_msg(message):
        stroke_arrays = []
        for stroke in message['stroke_arr']:
            stroke = np.array(stroke)
            h, w = stroke.shape
            if w == 3:
                stroke = np.pad(stroke, ((0, 0), (0, 1)), 'constant')
            stroke_arrays.append(stroke.tolist())
        message['stroke_arr'] = stroke_arrays
        return message

    def _add_timestamp_in_msgs(self, messages):
        for msg in messages:
            self._add_timestamp_in_msg(msg)
        return messages

    async def get(self, record_id: str):
        try:
            message = await self.user_char_record_collection.find_one({'_id': ObjectId(record_id)})
        except Exception as e:
            raise RequestDatabaseError(table='UserCharRecord')
        else:
            if message:
                message = UserCharRecordSerializer().load(message)
                message = dict(message)
                # 兼容不带时间戳的旧版SDK数据，将其统一成新版4维点数据
                return self._add_timestamp_in_msg(message)
            else:
                return None

    async def get_many(self, record_id: str = None, guid: str = None, page_id: str = None, char_id: str = None,
                       book_id: str = None, char_pos: str = None, time_start: str = None, time_end: str = None,
                       filter_fields: list = None, write_type: int = None):
        """
        用户书写记录多条件查询：用户guid、书写字类型、书写时间
        :param record_id: 书写记录id
        :param guid: 用户guid
        :param page_id: 字帖ID
        :param char_id: 书写字类型
        :param book_id: 书本id
        :param char_pos: 汉字书写位置
        :param time_start: 书写时间段起始上界
        :param time_end: 书写时间段起始下界
        :param filter_fields: 指定过滤字段
        :param write_type: 书写类型 1-自由 2-生字 3-词语 4-句子...
        :return:
        """
        # 条件
        condition = {}

        if record_id is not None:
            if isinstance(record_id, list):
                record_id = [ObjectId(_id) for _id in record_id]
                condition.update({'_id': {'$in': record_id}})
            else:
                condition.update({'_id': ObjectId(record_id)})

        if guid is not None:
            if isinstance(guid, list):
                condition.update({'guid': {'$in': guid}})
            else:
                condition.update({'guid': guid})

        if page_id is not None:
            if isinstance(page_id, list):
                condition.update({'page_id': {'$in': page_id}})
            else:
                condition.update({'page_id': page_id})

        if char_pos is not None:
            condition.update({'char_pos': char_pos})

        if write_type is not None:
            condition.update({'write_type': write_type})

        if char_id is not None:
            if isinstance(char_id, list):
                condition.update({'char_id': {'$in': char_id}})
            else:
                condition.update({'char_id': char_id})

        if book_id is not None:
            if isinstance(book_id, list):
                condition.update({'book_id': {'$in': book_id}})
            else:
                condition.update({'book_id': book_id})

        if time_start is not None and time_end is not None:
            condition.update({'time': {"$gte": time_start, "$lte": time_end}})
        elif time_start is not None:
            condition.update({'time': {"$gte": time_start}})
        elif time_end is not None:
            condition.update({'time': {"$lte": time_end}})

        messages = []
        try:
            if not filter_fields:
                cursor = self.user_char_record_collection.find(condition).sort([('time', -1)])
            else:
                fields_condition = {fields: 0 for fields in filter_fields}
                cursor = self.user_char_record_collection.find(condition, fields_condition).sort([('time', -1)])
        except Exception as e:
            raise RequestDatabaseError(table='UserCharRecord')
        else:
            if cursor:
                async for message in cursor:
                    messages.append(message)
                messages = UserCharRecordSerializer(many=True).load(messages)
                messages = [dict(message) for message in messages]
                if filter_fields:
                    return messages
                # 兼容不带时间戳的旧版SDK数据，将其统一成新版4维点数据
                return self._add_timestamp_in_msgs(messages)
            else:
                return None

    async def insert(self, guid: str,
                     page_id: str = None,
                     char_id: str = None,
                     write_type: str = None,
                     char_pos: list = None,
                     stroke_arr: list = None,
                     invalid_label: str = None,
                     order_label: str = None,
                     num_star: int = None,
                     score: dict = None,
                     text: dict = None,
                     time: str = None,
                     labels: dict = None,  # 评测标签
                     metric: dict = None,  # 评测数值
                     meta: dict = None,
                     image_url: str = None,
                     ):

        user_char_record = UserCharRecord(guid=guid, page_id=page_id, char_id=char_id, write_type=write_type,
                                          char_pos=char_pos, time=time, stroke_arr=stroke_arr, num_star=num_star,
                                          score=score, labels=labels, metric=metric, meta=meta, text=text,
                                          invalid_label=invalid_label, order_label=order_label, image_url=image_url)
        data = UserCharRecordSerializer().dump(user_char_record)
        user_writing = await self.get_many(guid=guid, page_id=data.get('page_id'), char_id=data.get('char_id'),
                                           char_pos=data.get('char_pos'))
        if user_writing:
            data['record_id'] = user_writing[0].get('record_id')
            return await self.update(**data)
        else:
            try:
                res = await self.user_char_record_collection.insert_one(data)
            except Exception as e:
                raise RequestDatabaseError(table='UserCharRecord')
            else:
                return {'id': str(res.inserted_id), 'guid': guid}

    async def update(self, record_id: str,
                     guid: str = None,
                     page_id: str = None,
                     char_id: str = None,
                     write_type: str = None,
                     char_pos: list = None,
                     stroke_arr: list = None,
                     invalid_label: str = None,
                     order_label: str = None,
                     num_star: int = None,
                     score: dict = None,
                     text: dict = None,
                     time: str = None,
                     labels: dict = None,  # 评测标签
                     metric: dict = None,  # 评测数值
                     meta: dict = None,  # 汉字元信息
                     image_url: str = None):
        user_char_record = UserCharRecord(guid=guid, page_id=page_id, char_id=char_id, write_type=write_type,
                                          char_pos=char_pos, time=time, stroke_arr=stroke_arr, num_star=num_star,
                                          score=score, labels=labels, metric=metric, meta=meta, text=text,
                                          invalid_label=invalid_label, order_label=order_label, image_url=image_url)
        user_char_record = self.filter_not(user_char_record.to_dict(), condition=None)
        try:
            res = await self.user_char_record_collection.update_one(
                {'_id': ObjectId(record_id)},
                {'$set': user_char_record}, upsert=False)
        except Exception as e:
            raise RequestDatabaseError(table='UserCharRecord')
        else:
            return {'id': res.upserted_id if res.upserted_id else record_id}

    async def delete(self, record_id):
        try:
            res = self.user_char_record_collection.delete_many({'_id': ObjectId(record_id)})
        except Exception as e:
            raise RequestDatabaseError(table='UserCharRecord')
        else:
            return res
