# -*- coding: utf-8 -*-
# @Time : 2022/7/18 11:49
# @Author : jinqiu
# @Site : 
# @File : __init__.py
# @Software: PyCharm

from calligraphy_evaluation.config import MONGO_CONFIG
from motor.motor_asyncio import AsyncIOMotorClient


class AsyncIOMotorClientDatabase(AsyncIOMotorClient):
    """
    异步mongo单例模式
    """
    _instance = None

    @classmethod
    def get_db_instance(cls):
        if not cls._instance:
            cls._instance = cls(MONGO_CONFIG['url'])
        return cls._instance


# 数据库实例
clinet = AsyncIOMotorClientDatabase().get_db_instance()
mongodb = clinet[MONGO_CONFIG['database']]
