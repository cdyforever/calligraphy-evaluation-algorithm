''' 数据库导入工具，主要包括以下功能：
    1.export_standard_char_info：导入标准字表
    2.export_page_info：导入模板信息表
    3.export_calligraphy_info：导入字帖信息表
    4.export_char_group：导入单课分组表
    5.export_char_history：汉字溯源静态资源数据表

    作者：金秋
    创建日期：2022/08/23
'''

# from ast import main
import os
import tqdm
import json
import asyncio

from calligraphy_evaluation.resource.static.models import StandardCharInfo, PageInfo, \
    PenInfo, PageTempInfo, AncientChar, LessonInfo
from calligraphy_evaluation.resource.static.databases import StandardCharInfoDataBases, \
    PageInfoDataBases, PageTempInfoDataBases, LessonInfoDataBases, AncientCharDataBases


class ExportSQLTool(object):

    def __init__(self):
        pass

    @staticmethod
    async def export_databases(databases_model: object, databases: object, databases_file: str):
        """ 数据入库模板 """
        # 创建表
        try:
            databases_model.create_table()
            print_prompt(msg=f'{databases_model.__class__.__name__}表创建成功。。。')
        except:
            print_prompt(msg=f'{databases_model.__class__.__name__}表已经存在。。。')

        print_log(f"===========>导入{databases_file}")
        if not os.path.exists(databases_file):
            print_err(msg=f'{databases_file}不存在。。。')
            return

        infos = load_json(json_file=databases_file)
        infos = infos["RECORDS"] if "RECORDS" in infos.keys() else infos
        # 插入数据
        db = databases()
        for info in tqdm.tqdm(infos):
            await db.insert(**info)

    async def export_standard_char_info(
            self, standard_char_info_file: str = 'StandardCharInfo.json'):
        """导入标准字库到SQL中

        Args:
            standard_char_info_file (str, optional): 标准字库文件名. Defaults to 'StandardCharInfo.json'.
        """
        await self.export_databases(databases_model=StandardCharInfo,
                                    databases=StandardCharInfoDataBases,
                                    databases_file=standard_char_info_file)

    async def export_page_info(self, page_info_file: str = 'PageInfo.json'):
        """导入模板信息表库到SQL中

        Args:
            page_info_file (str, optional): 模板信息表库文件名. Defaults to 'PageInfo.json'.
        """
        await self.export_databases(databases_model=PageInfo,
                                    databases=PageInfoDataBases,
                                    databases_file=page_info_file)

    async def export_page_temp_info(
            self, calligraphy_info_file: str = 'PageTempInfo.json'):
        """导入字帖信息表库到SQL中

        Args:
            calligraphy_info_file (str, optional): 点阵笔信息表文件名. Defaults to 'CalligraphyInfo.json'.
        """
        await self.export_databases(databases_model=PageTempInfo,
                                    databases=PageTempInfoDataBases,
                                    databases_file=calligraphy_info_file)

    async def export_lesson_info(self, char_group_file: str = 'LessonInfo.json'):
        """导入单课分组表库到SQL中

        Args:
            char_group_file (str, optional): 单课分组表文件名. Defaults to 'CharGroup.json'.
        """
        await self.export_databases(databases_model=LessonInfo,
                                    databases=LessonInfoDataBases,
                                    databases_file=char_group_file)

    async def export_ancient_char(self,
                                  char_history_file: str = 'AncientChar.json'):
        """导入汉字溯源静态资源数据表库到SQL中

        Args:
            char_history_file (str, optional): 汉字溯源静态资源数据表文件名. Defaults to 'CharHistory.json'.
        """
        await self.export_databases(databases_model=AncientChar,
                                    databases=AncientCharDataBases,
                                    databases_file=char_history_file)


def load_json(json_file: str):
    """解析json文件


    Args:
        json_file (str): json文件名

    Returns:
        _type_: _description_
    """

    with open(json_file, 'r', encoding='utf-8') as fp:
        json_data = json.load(fp)

    return json_data


def save_json(json_data: dict, save_name: str):
    """保存json文件


    Args:
        json_data (dict): json数据
        save_name (str): 保存文件名
    """
    with open(save_name, "w", encoding="utf-8")  as fp:
        fp.write(json.dumps(json_data, ensure_ascii=False, indent=4))


def print_prompt(msg: str):
    """打印重要提示信息

    Args:
        msg (str): _description_
    """
    print(f'\033[33m{msg}\033[0m')


def print_err(msg: str):
    """打印错误信息
    Args:
        msg (str): _description_
    """
    print(f'\033[35m{msg}\033[0m')


def print_log(msg: str):
    """打印日志信息

    Args:
        msg (str): _description_
    """
    print(f'\033[34m{msg}\033[0m')


def find_files(dirs: str, suffix: str = None, format: str = None):
    """ 查找文件夹下所有符合suffix后缀和包含format文件名的文件
    """
    files = os.listdir(dirs)

    if suffix is not None:
        files = [i for i in files if os.path.splitext(i)[1] == type]

    if format is not None:
        files = [i for i in files if format in i]

    return [os.path.join(dirs, i) for i in files]


if __name__ == "__main__":
    sql = ExportSQLTool()

    tasks = [
        asyncio.ensure_future(sql.export_standard_char_info('./resource_json/all_std_writing.json')),  # 导入标准字库
        asyncio.ensure_future(sql.export_lesson_info('./resource_json/all_lesson.json')),  # 导入单课分组表
        asyncio.ensure_future(sql.export_page_info('./resource_json/all_page.json')),  # 模板信息表
        asyncio.ensure_future(sql.export_page_temp_info('./data/CalligraphyInfo.json')),  # 导入字帖信息表
        asyncio.ensure_future(sql.export_ancient_char('./data/CharHistory.json')),  # 导入汉字溯源静态资源数据表
    ]

    loop = asyncio.get_event_loop()
    loop.run_until_complete(asyncio.wait(tasks))
