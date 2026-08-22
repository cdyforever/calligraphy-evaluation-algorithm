""" 全局配置
"""
import os

# databases config
STD_CHAR_VERSION = '2022_10_09_test'


MYSQL_CONFIG = {
    'host': '39.106.27.253',
    # 'host': '123.57.53.249',
    'port': 9903,
    'user': 'qpfont',
    'password': '123456',
    'database': 'tornado_api',
    'max_connections': 100,  # 最大线程池连接个数
}

MONGO_USER = 'admin'
MONGO_PASSWORD = 'qpznxztest'
MONGO_PORT = 9909
SERVER_IP = '39.106.27.253'
MONGO_CONFIG = {
    'url': 'mongodb://{}:{}@{}:{}/Analyze?authSource=admin'.format(MONGO_USER, MONGO_PASSWORD, SERVER_IP, MONGO_PORT),
    'database': 'tornado_api'
}


# model files dir
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
