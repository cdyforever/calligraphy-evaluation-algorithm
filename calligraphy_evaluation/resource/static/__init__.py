# -*- coding: utf-8 -*-
# @Time : 2022/7/18 11:13
# @Author : jinqiu
# @Site : 
# @File : __init__.py.py
# @Software: PyCharm

from calligraphy_evaluation.config import MYSQL_CONFIG
from playhouse.shortcuts import ReconnectMixin
from peewee_async import PooledMySQLDatabase as AsyncPooledMySQLDatabase


class ReconnectAsyncPooledMySQLDatabase(ReconnectMixin, AsyncPooledMySQLDatabase):
    """
    异步mysql线程池单例模式，同时保证异步线程池的断线重连
    """
    _instance = None

    @classmethod
    def get_db_instance(cls):
        if not cls._instance:
            cls._instance = cls(**MYSQL_CONFIG)
        return cls._instance


# 数据库实例
mysqldb = ReconnectAsyncPooledMySQLDatabase.get_db_instance()
