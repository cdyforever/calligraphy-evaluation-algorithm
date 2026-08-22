# -*- coding: utf-8 -*-
# @Time : 2022/7/18 11:15
# @Author : jinqiu
# @Site : 
# @File : databases.py
# @Software: PyCharm

import json
import math

from peewee import DoesNotExist, chunked
from peewee_async import Manager, atomic

from calligraphy_evaluation.resource import BaseDatabases
from calligraphy_evaluation.resource.static import mysqldb
from calligraphy_evaluation.resource.static.models import StandardCharInfo, PageInfo, \
    PenInfo, PageTempInfo, LessonInfo, AncientChar, MetaMobile, StdCharInfo, Metadata, ControlStdCharInfo
from calligraphy_evaluation.resource.static.schemas import StandardCharInfoSerializer, PageInfoSerializer, \
    PenInfoSerializer, PageTempInfoSerializer, LessonInfoSerializer, AncientCharSerializer, \
    MetaMobileDatasetSerializer, StdCharInfoSerializer, MetadataSerializer, ControlStdCharInfoSerializer


class RequestDatabaseError(Exception):

    def __init__(self, table):
        self.table = table

    def __str__(self):
        return "查询%s异常" % self.table


class StaticResourceDataBases(BaseDatabases):
    def __init__(self):
        self._db = Manager(mysqldb)


class StandardCharInfoDataBases(StaticResourceDataBases):
    """ 标准字库 """

    def __init__(self):
        super(StandardCharInfoDataBases, self).__init__()

    async def get(self, char_id: str):
        try:
            query = StandardCharInfo.select().where(StandardCharInfo.char_id == char_id)
            standard_char_info = await self._db.execute(query.dicts())
            if len(standard_char_info):
                return json.loads(StandardCharInfoSerializer().dumps(standard_char_info[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='StandardCharInfo')

    async def get_many(self, version: str = None, fields: list = None):
        """
        批量查询标准字库
        :param version: 版本
        :fields: 查询字段
        :return: 以list形式返回批量查询结果
        """
        messages = []
        try:
            if fields is None:
                query = StandardCharInfo.select()
            else:
                # 查询指定字段
                query = StandardCharInfo.select(*fields)

            if version is not None:
                query = query.where(StandardCharInfo.version == version)
            standard_char_info = await self._db.execute(query)
            for message in standard_char_info:
                messages.append(StandardCharInfoSerializer().dump(message))
            return messages if messages else None
        except DoesNotExist:
            raise RequestDatabaseError(table='StandardCharInfo')

    async def update(self, char_id: str, strokes: list = None, h: int = None, w: int = None, order: list = None,
                     num: int = None, radical: str = None, structure: int = None, part: list = None,
                     part_name: list = None, corner: list = None, curv_len: list = None, angle: list = None,
                     len_ratio: list = None, radian: list = None, radical_data: list = None, pic_url: str = None,
                     version: str = None, video_url: str = None, video_front_cover_url: str = None,
                     page_pic_order_url: str = None, page_pic_pinyin_url: str = None, page_pic_advice_url: str = None):
        standard_char_info = {'char_id': char_id, 'strokes': strokes, 'h': h, 'w': w, 'order': order,
                              'num': num, 'radical': radical, 'structure': structure, 'part': part,
                              'part_name': part_name, 'corner': corner, 'curv_len': curv_len, 'angle': angle,
                              'len_ratio': len_ratio, 'radian': radian, 'radical_data': radical_data,
                              'video_url': video_url, 'pic_url': pic_url,
                              'video_front_cover_url': video_front_cover_url,
                              'page_pic_order_url': page_pic_order_url, 'page_pic_pinyin_url': page_pic_pinyin_url,
                              'page_pic_advice_url': page_pic_advice_url, 'version': version}
        try:
            standard_char_info = StandardCharInfoSerializer().load(standard_char_info)  # 序列化
            standard_char_info = self.filter_not(standard_char_info, condition=None)  # 去除空值
            query = StandardCharInfo.update(standard_char_info).where(StandardCharInfo.char_id == char_id)
            await self._db.execute(query)

            return {'char_id': char_id}
        except DoesNotExist:
            raise RequestDatabaseError(table='StandardCharInfo')

    async def insert(self, char_id: str, strokes: list, h: int, w: int, order: list, num: int, radical: str,
                     structure: int, part: list, part_name: list, corner: list, curv_len: list, angle: list,
                     len_ratio: list, radian: list, radical_data: list, pic_url: str = None, version: str = None,
                     video_url: str = None, video_front_cover_url: str = None, page_pic_order_url: str = None,
                     page_pic_pinyin_url: str = None, page_pic_advice_url: str = None):
        new_standard_char_info = {'char_id': char_id, 'strokes': strokes, 'h': h, 'w': w, 'order': order,
                                  'num': num, 'radical': radical, 'structure': structure, 'part': part,
                                  'part_name': part_name, 'corner': corner, 'curv_len': curv_len, 'angle': angle,
                                  'len_ratio': len_ratio, 'radian': radian, 'radical_data': radical_data,
                                  'video_url': video_url, 'pic_url': pic_url,
                                  'video_front_cover_url': video_front_cover_url,
                                  'page_pic_order_url': page_pic_order_url, 'page_pic_pinyin_url': page_pic_pinyin_url,
                                  'page_pic_advice_url': page_pic_advice_url, 'version': version}
        standard_char_info = await self.get(char_id=char_id)
        if standard_char_info:  # 如果存在
            return await self.update(**new_standard_char_info)
        else:  # 如果不存在
            try:
                standard_char_info = StandardCharInfoSerializer().load(new_standard_char_info)  # 序列化
                insert = StandardCharInfo.insert(**standard_char_info)
                await self._db.execute(insert)
                return {'char_id': char_id}
            except DoesNotExist:
                raise RequestDatabaseError(table='StandardCharInfo')


class StdCharInfoDataBases(StaticResourceDataBases):
    """ 标准字库 """

    def __init__(self):
        super(StdCharInfoDataBases, self).__init__()

    async def get(self, char_id: str, version: str):
        try:
            query = StdCharInfo.select().where(StdCharInfo.char_id == char_id, StdCharInfo.version == version)
            std_char_info = await self._db.execute(query.dicts())
            if len(std_char_info):
                return json.loads(StdCharInfoSerializer().dumps(std_char_info[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='StdCharInfo')

    async def get_many(self, version: str = None, fields: list = None):
        """
        批量查询标准字库
        :param version: 版本
        :fields: 查询字段
        :return: 以list形式返回批量查询结果
        """
        messages = []
        try:
            if fields is None:
                query = StdCharInfo.select()
            else:
                # 查询指定字段
                query = StdCharInfo.select(*fields)

            if version is not None:
                query = query.where(StdCharInfo.version == version)
            std_char_info = await self._db.execute(query)
            for message in std_char_info:
                messages.append(StdCharInfoSerializer().dump(message))
            return messages if messages else None
        except DoesNotExist:
            raise RequestDatabaseError(table='StdCharInfo')

    async def update(self, char_id: str, strokes: list = None, order: list = None,
                     num: int = None, radical: str = None, structure: int = None, part: list = None,
                     part_name: list = None, stroke_corner: list = None, stroke_len: list = None,
                     stroke_focus: list = None, stroke_relation: list = None, seg_curvature: list = None,
                     seg_ratios: list = None, seg_radians: list = None,
                     component_rect: list = None, component_focus: list = None, component_centroid: list = None,
                     char_rect: list = None, char_focus: list = None, char_centroid: list = None,
                     radical_data: list = None, pic_url: str = None, version: str = None, video_url: str = None,
                     video_front_cover_url: str = None, page_pic_order_url: str = None, page_pic_pinyin_url: str = None,
                     page_pic_advice_url: str = None, comments: str = None):
        std_char_info = {
            'char_id': char_id, 'strokes': strokes, 'order': order, 'num': num, 'radical': radical,
            'structure': structure, 'part': part, 'part_name': part_name, 'radical_data': radical_data,
            "stroke_corner": stroke_corner, "stroke_len": stroke_len, "stroke_focus": stroke_focus,
            "stroke_relation": stroke_relation, "seg_curvature": seg_curvature, "seg_ratios": seg_ratios,
            "seg_radians": seg_radians, "component_rect": component_rect,
            "component_focus": component_focus, "component_centroid": component_centroid,
            "char_rect": char_rect, "char_focus": char_focus, "char_centroid": char_centroid,
            'video_url': video_url, 'pic_url': pic_url, 'video_front_cover_url': video_front_cover_url,
            'page_pic_order_url': page_pic_order_url, 'page_pic_pinyin_url': page_pic_pinyin_url,
            'page_pic_advice_url': page_pic_advice_url, 'version': version, 'comments': comments
        }
        try:
            std_char_info = StdCharInfoSerializer().load(std_char_info)  # 序列化
            std_char_info = self.filter_not(std_char_info, condition=None)  # 去除空值
            query = StdCharInfo.update(std_char_info).where(StdCharInfo.char_id == char_id)
            await self._db.execute(query)
            return {'char_id': char_id}
        except DoesNotExist:
            raise RequestDatabaseError(table='StdCharInfo')

    async def insert(self, char_id: str, strokes: list, order: list, num: int, radical: str,
                     structure: int, part: list, part_name: list, stroke_corner: list = None, stroke_len: list = None,
                     stroke_focus: list = None, stroke_relation : list = None, seg_curvature : list = None,
                     seg_ratios: list = None, seg_radians: list = None, component_rect: list = None,
                     component_focus: list = None, component_centroid: list = None,
                     char_rect: list = None, char_focus: list = None, char_centroid: list = None,
                     radical_data: list = None, pic_url: str = None, version: str = None, video_url: str = None,
                     video_front_cover_url: str = None, page_pic_order_url: str = None, page_pic_pinyin_url: str = None,
                     page_pic_advice_url: str = None, comments: str = None):
        new_std_char_info = {
            'char_id': char_id, 'strokes': strokes, 'order': order, 'num': num, 'radical': radical,
            'structure': structure, 'part': part, 'part_name': part_name, 'radical_data': radical_data,
            "stroke_corner": stroke_corner, "stroke_len": stroke_len,
            "stroke_focus": stroke_focus, "stroke_relation": stroke_relation, "seg_curvature": seg_curvature,
            "seg_ratios": seg_ratios, "seg_radians": seg_radians, "component_rect": component_rect,
            "component_focus": component_focus, "component_centroid": component_centroid,
            "char_rect": char_rect, "char_focus": char_focus, "char_centroid": char_centroid,
            'video_url': video_url, 'pic_url': pic_url, 'video_front_cover_url': video_front_cover_url,
            'page_pic_order_url': page_pic_order_url, 'page_pic_pinyin_url': page_pic_pinyin_url,
            'page_pic_advice_url': page_pic_advice_url, 'version': version, 'comments': comments
        }
        std_char_info = await self.get(char_id=char_id, version=version)
        if std_char_info:  # 如果存在
            return await self.update(**new_std_char_info)
        else:  # 如果不存在
            try:
                stand_char_info = StdCharInfoSerializer().load(new_std_char_info)  # 序列化
                insert = StdCharInfo.insert(**stand_char_info)
                await self._db.execute(insert)
                return {'char_id': char_id}
            except DoesNotExist:
                raise RequestDatabaseError(table='StdCharInfo')


class ControlStdCharInfoDataBases(StaticResourceDataBases):
    """ 控笔训练标准库 """

    def __init__(self):
        super(ControlStdCharInfoDataBases, self).__init__()

    async def get(self, char_id: str, version: str):
        try:
            query = ControlStdCharInfo.select().where(ControlStdCharInfo.char_id == char_id,
                                                      ControlStdCharInfo.version == version)
            control_std_char_info = await self._db.execute(query.dicts())
            if len(control_std_char_info):
                return json.loads(ControlStdCharInfoSerializer().dumps(control_std_char_info[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='ControlStdCharInfo')

    async def get_many(self, version: str = None, fields: list = None):
        """
        批量查询标准字库
        :param version: 版本
        :param fields: 查询字段
        :return: 以list形式返回批量查询结果
        """
        messages = []
        try:
            if fields is None:
                query = ControlStdCharInfo.select()
            else:
                # 查询指定字段
                query = ControlStdCharInfo.select(*fields)
            if version is not None:
                query = query.where(ControlStdCharInfo.version == version)
            std_char_info = await self._db.execute(query)
            for message in std_char_info:
                messages.append(ControlStdCharInfoSerializer().dump(message))
            return messages if messages else None
        except DoesNotExist:
            raise RequestDatabaseError(table='ControlStdCharInfo')

    async def update(self, char_id: str, strokes: list = None,  pic_url: str = None, version: str = None,
                     video_url: str = None, video_front_cover_url: str = None, comments: str = None):
        control_std_char_info = {
            'char_id': char_id, 'strokes': strokes, 'video_url': video_url, 'pic_url': pic_url,
            'video_front_cover_url': video_front_cover_url, 'version': version, 'comments': comments
        }
        try:
            control_std_char_info = ControlStdCharInfoSerializer().load(control_std_char_info)  # 序列化
            control_std_char_info = self.filter_not(control_std_char_info, condition=None)  # 去除空值
            query = ControlStdCharInfo.update(control_std_char_info).where(ControlStdCharInfo.char_id == char_id)
            await self._db.execute(query)
            return {'char_id': char_id}
        except DoesNotExist:
            raise RequestDatabaseError(table='ControlStdCharInfo')

    async def insert(self, char_id: str, strokes: list, pic_url: str = None, version: str = None, video_url: str = None,
                     video_front_cover_url: str = None, comments: str = None):
        new_control_std_char_info = {
            'char_id': char_id, 'strokes': strokes, 'video_url': video_url, 'pic_url': pic_url,
            'video_front_cover_url': video_front_cover_url, 'version': version, 'comments': comments
        }
        control_std_char_info = await self.get(char_id=char_id, version=version)
        if control_std_char_info:  # 如果存在
            return await self.update(**new_control_std_char_info)
        else:  # 如果不存在
            try:
                control_stand_char_info = ControlStdCharInfoSerializer().load(new_control_std_char_info)  # 序列化
                insert = ControlStdCharInfo.insert(**control_stand_char_info)
                await self._db.execute(insert)
                return {'char_id': char_id}
            except DoesNotExist:
                raise RequestDatabaseError(table='ControlStdCharInfo')


class PageInfoDataBases(StaticResourceDataBases):
    """字帖页信息表库 """

    def __init__(self):
        super(PageInfoDataBases, self).__init__()

    async def get(self, page_id: str):
        try:
            query = PageInfo.select().where(PageInfo.page_id == page_id)
            page_info = await self._db.execute(query.dicts())
            if len(page_info):
                page_info = json.loads(PageInfoSerializer().dumps(page_info[0]))  # 序列化
                book_id = page_info.get('book_id')
                group_index = page_info.get('group_index')
                all_char_id = []
                if all([book_id, group_index]):
                    pages, _, _ = await self.get_many(book_id, group_index)
                    for page in pages:
                        row_labels = page.get('row_labels', [])
                        char_ids = [row[0] for row in row_labels]
                        if char_ids:
                            all_char_id.extend(char_ids)
                page_info['lesson_char_ids'] = list(set(all_char_id))
                return page_info
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='PageInfo')

    async def get_many(self, book_id=None, group_index: int = None, cur_page: int = None, page_size: int = None,
                       ):
        messages = []
        try:
            query = PageInfo.select()
            if book_id:
                if isinstance(book_id, list):
                    query = query.where(PageInfo.book_id.in_(book_id))
                else:
                    query = query.where(PageInfo.book_id == book_id)
            if group_index:
                query = query.where(PageInfo.group_index == group_index)
            total_count = query.count()  # 总记录数
            total_page = None
            if all([page_size, cur_page, total_count]):
                total_page = math.ceil(total_count / page_size)  # 最大页数
                query = query.order_by(-PageInfo.create_time).paginate(cur_page, page_size)  # 按创建时间倒序排列
            page_info = await self._db.execute(query)
            for page in page_info:
                page = PageInfoSerializer().dump(page)
                page['lesson_index'] = page.pop('group_index')
                messages.append(page)
            return messages, total_count, total_page
        except DoesNotExist:
            raise RequestDatabaseError(table='PageInfo')

    async def update(self, page_id: str, page_type: str = None, row_labels: list = None, video_roi_index: str = None,
                     group_index: int = None, book_id: str = None, image_url: str = None, comments: str = None):
        page_info = {'page_id': page_id, 'page_type': page_type, 'row_labels': row_labels, 'book_id': book_id,
                     'image_url': image_url, 'group_index': group_index, 'video_roi_index': video_roi_index,
                     'comments': comments}
        try:
            page_info = PageInfoSerializer().load(page_info)  # 序列化
            page_info = self.filter_not(page_info, condition=None)  # 去除空值
            query = PageInfo.update(page_info).where(PageInfo.page_id == page_id)
            await self._db.execute(query)
            return {'page_id': page_id}
        except DoesNotExist:
            raise RequestDatabaseError(table='PageInfo')

    async def insert(self, page_id: str, row_labels: list = None, video_roi_index: str = None, page_type: str = None,
                     image_url: str = None, book_id: str = None, group_index: int = None, comments: str = None):
        new_page_info = {'page_id': page_id, 'page_type': page_type, 'row_labels': row_labels, 'book_id': book_id,
                         'video_roi_index': video_roi_index,  'group_index': group_index, 'image_url': image_url,
                         'comments': comments}
        page_info = await self.get(page_id)
        if page_info:
            return await self.update(**new_page_info)
        else:
            try:
                new_page_info = PageInfoSerializer().load(new_page_info)  # 序列化
                insert = PageInfo.insert(**new_page_info)
                await self._db.execute(insert)
                return {'page_id': page_id}
            except DoesNotExist:
                raise RequestDatabaseError(table='PageInfo')


class PenInfoDataBases(StaticResourceDataBases):
    """ 点阵笔信息库 """

    def __init__(self):
        super(PenInfoDataBases, self).__init__()

    async def get(self, pen_mac: str):
        try:
            query = PenInfo.select().where(PenInfo.pen_mac == pen_mac)
            pen_info = await self._db.execute(query.dicts())
            if pen_info:
                return json.loads(PenInfoSerializer().dumps(pen_info[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='PenInfo')

    async def update(self, pen_mac: str, bind_password: str = None, guid: str = None):
        pen_info = {'pen_mac': pen_mac, 'bind_password': bind_password, 'guid': guid}
        try:
            pen_info = PenInfoSerializer().load(pen_info)  # 序列化
            pen_info = self.filter_not(pen_info, condition=None)  # 去除空值
            query = PenInfo.update(pen_info).where(PenInfo.pen_mac == pen_mac)
            await self._db.execute(query)
            return {'pen_mac': pen_mac}
        except DoesNotExist:
            raise RequestDatabaseError(table='PenInfo')

    async def insert(self, pen_mac: str, bind_password: str = None, guid: str = None):
        new_pen_info = {'pen_mac': pen_mac, 'bind_password': bind_password, 'guid': guid}

        pen_info = await self.get(pen_mac=pen_mac)
        if pen_info:
            return await self.update(**new_pen_info)
        try:
            new_pen_info = PenInfoSerializer().load(new_pen_info)  # 序列化
            insert = PenInfo.insert(**new_pen_info)
            await self._db.execute(insert)
            return {'pen_mac': pen_mac}
        except DoesNotExist:
            raise RequestDatabaseError(table='PenInfo')


class PageTempInfoDataBases(StaticResourceDataBases):
    """ 字帖信息库 """

    def __init__(self):
        super(PageTempInfoDataBases, self).__init__()

    async def get(self, page_type: str):
        try:
            query = PageTempInfo.select().where(PageTempInfo.page_type == page_type)
            page_temp_info = await self._db.execute(query.dicts())
            if page_temp_info:
                return json.loads(PageTempInfoSerializer().dumps(page_temp_info[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='PageTempInfo')

    async def get_many(self):
        """ 批量查询字帖信息库 """
        messages = []
        try:
            query = PageTempInfo.select()
            page_info = await self._db.execute(query)
            for message in page_info:
                messages.append(PageTempInfoSerializer().dump(message))
            return messages if messages else None
        except DoesNotExist:
            raise RequestDatabaseError(table='PageTempInfo')


class LessonInfoDataBases(StaticResourceDataBases):
    def __init__(self):
        super(LessonInfoDataBases, self).__init__()

    async def get(self, group_index: int, book_id: str):
        try:
            query = LessonInfo.select().where((LessonInfo.group_index == group_index) & (LessonInfo.book_id == book_id))
            char_group = await self._db.execute(query.dicts())
            if char_group:
                return json.loads(LessonInfoSerializer().dumps(char_group[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='LessonInfo')

    async def get_many(self, book_id: str = None):
        messages = []
        try:
            if book_id is not None:
                query = LessonInfo.select().where(LessonInfo.book_id == book_id)
            else:
                query = LessonInfo.select()
            char_group = await self._db.execute(query)
            for message in char_group:
                messages.append(LessonInfoSerializer().dump(message))
            return messages if messages else None
        except DoesNotExist:
            raise RequestDatabaseError(table='LessonInfo')

    async def update(self, group_index: int, book_id: str, char_group_name: str, book_name: str, page_id: list = None,
                     char_id: list = None, comments: str = None):
        char_group = {'group_index': group_index, 'book_id': book_id, 'char_group_name': char_group_name,
                      'book_name': book_name, "page_id": page_id, "char_id": char_id, 'comments': comments}
        try:
            char_group = LessonInfoSerializer().load(char_group)  # 序列化
            char_group = self.filter_not(char_group, condition=None)  # 去除空值
            query = LessonInfo.update(char_group).where(LessonInfo.group_index == group_index,
                                                        LessonInfo.book_id == book_id)
            await self._db.execute(query)
            return {'group_index': group_index, 'book_id': book_id}
        except DoesNotExist:
            raise RequestDatabaseError(table='LessonInfo')

    async def insert(self, group_index: int, book_id: str, char_group_name: str, book_name: str, page_id: list = None,
                     char_id: list = None, comments: str = None):
        new_char_group = {'group_index': group_index, 'book_id': book_id, 'char_group_name': char_group_name,
                          'book_name': book_name, "page_id": page_id, "char_id": char_id, 'comments': comments}
        char_group = await self.get(group_index=group_index, book_id=book_id)
        if char_group:
            return await self.update(**new_char_group)
        else:
            try:
                new_char_group = LessonInfoSerializer().load(new_char_group)  # 序列化
                insert = LessonInfo.insert(**new_char_group)
                await self._db.execute(insert)
                return {'group_index': group_index, 'book_id': book_id}
            except DoesNotExist:
                raise RequestDatabaseError(table='LessonInfo')

    async def insert_many(self, rows):
        try:
            # 开启事务
            async with atomic(mysqldb):
                # 100: 每次插入100行数据
                for batch in chunked(rows, 100):
                    insert_many = LessonInfo.insert_many(batch)
                    await self._db.execute(insert_many)
            return True
        except DoesNotExist:
            raise RequestDatabaseError(table='LessonInfo')


class AncientCharDataBases(StaticResourceDataBases):
    """ 汉字溯源静态资源数据表 """

    def __init__(self):
        super(AncientCharDataBases, self).__init__()

    async def get(self, char_id: str):
        try:
            query = AncientChar.select().where(AncientChar.char_id == char_id)
            ancient_char = await self._db.execute(query.dicts())
            if ancient_char:
                return json.loads(AncientCharSerializer().dumps(ancient_char[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='AncientChar')

    async def get_many(self):
        messages = []
        try:
            query = AncientChar.select()
            ancient_char = await self._db.execute(query)
            for message in ancient_char:
                messages.append(AncientCharSerializer().dump(message))
            return messages if messages else None
        except DoesNotExist:
            raise RequestDatabaseError(table='AncientChar')

    async def update(self, char_id: str, pic_url: str = None, other_char_ids: str = None):
        ancient_char = {'char_id': char_id, 'pic_url': pic_url, 'other_char_ids': other_char_ids}
        try:
            ancient_char = AncientCharSerializer().load(ancient_char)  # 序列化
            ancient_char = self.filter_not(ancient_char, condition=None)  # 去除空值
            query = AncientChar.update(ancient_char).where(AncientChar.char_id == char_id)
            await self._db.execute(query)
            return {'char_id': char_id}
        except DoesNotExist:
            raise RequestDatabaseError(table='AncientChar')

    async def insert(self, char_id: str, pic_url: str = None, other_char_ids: str = None):
        new_ancient_char = {'char_id': char_id, 'pic_url': pic_url, 'other_char_ids': other_char_ids}
        ancient_char = await self.get(char_id=char_id)
        if ancient_char:
            return await self.update(**new_ancient_char)
        else:
            try:
                new_ancient_char = AncientCharSerializer().load(new_ancient_char)  # 序列化
                insert = AncientChar.insert(**new_ancient_char)
                await self._db.execute(insert)
                return {'char_id': char_id}
            except DoesNotExist:
                raise RequestDatabaseError(table='AncientChar')


class MetadataDatabase(StaticResourceDataBases):
    """资源元数据表"""

    def __init__(self):
        super(MetadataDatabase, self).__init__()

    async def get(self, resource_id: int):
        try:
            query = Metadata.select().where(Metadata.resource_id == resource_id)
            metadata = await self._db.execute(query.dicts())
            if metadata:
                return json.loads(MetadataSerializer().dumps(metadata[0]))  # 序列化
            else:
                return None
        except DoesNotExist:
            raise RequestDatabaseError(table='Metadata')

    async def get_many(self, resource_type: int = None):
        messages = []
        try:
            if resource_type is not None:
                query = Metadata.select().where(Metadata.resource_type == resource_type)
            else:
                query = Metadata.select()
            metadata = await self._db.execute(query)
            for message in metadata:
                messages.append(MetadataSerializer().dump(message))
            return messages if messages else None
        except DoesNotExist:
            raise RequestDatabaseError(table='Metadata')

    async def update(self, resource_id: int, version: str, url: str, resource_type: int = 0, update_type: int = 0,
                     description: str = None, allow_lowest_version: str = None, version_status: int = 0,
                     comments: str = None):
        metadata = {
            "resource_id": resource_id, "version": version, "url": url, "description": description,
            "allow_lowest_version": allow_lowest_version, "update_type": update_type, "version_status": version_status,
            "resource_type": resource_type, "comments": comments
        }
        try:
            metadata = MetadataSerializer().load(metadata)  # 序列化
            metadata = self.filter_not(metadata, condition=None)  # 去除空值
            query = Metadata.update(metadata).where(Metadata.resource_id == resource_id)
            await self._db.execute(query)
            return {'resource_id': resource_id}
        except DoesNotExist:
            raise RequestDatabaseError(table='Metadata')

    async def insert(self, resource_id: int, version: str, url: str, resource_type: int = 0,
                     update_type: int = 0, description: str = None, allow_lowest_version: str = None,
                     version_status: int = 0, condition: dict = None, comments: str = None):
        new_metadata = {
            "resource_id": resource_id, "version": version, "url": url, "description": description,
            "allow_lowest_version": allow_lowest_version, "update_type": update_type, "version_status": version_status,
            "resource_type": resource_type, "comments": comments
        }
        # 开启事务更新版本及元数据
        async with atomic(mysqldb):
            metadata = await self.get(resource_id=resource_id)
            if condition is not None:
                # 静态资源类型更新处理
                await self.update_many(condition)
            if metadata:
                return await self.update(**new_metadata)
            else:
                try:
                    new_metadata = MetadataSerializer().load(new_metadata)  # 序列化
                    insert = Metadata.insert(**new_metadata)
                    await self._db.execute(insert)
                    return {'resource_id': resource_id}
                except DoesNotExist:
                    raise RequestDatabaseError(table='Metadata')

    async def update_many(self, condition):
        try:
            # 静态资源版本及下载地址更新
            async with atomic(mysqldb):
                resource_type = condition['resource_type']
                update = Metadata.update(condition).where(Metadata.resource_type == resource_type)
                await self._db.execute(update)
                return {'resource_type': resource_type}
        except DoesNotExist:
            raise RequestDatabaseError(table='Metadata')
