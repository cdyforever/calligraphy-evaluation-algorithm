from calligraphy_evaluation.config import STD_CHAR_VERSION
from calligraphy_evaluation.resource.static.databases import StdCharInfoDataBases, ControlStdCharInfoDataBases, \
    PageInfoDataBases, PageTempInfoDataBases


class ResourceDataBase(object):

    def __init__(self, char_version=STD_CHAR_VERSION):
        self.std_writing_db = StdCharInfoDataBases()
        self.control_std_writing_db = ControlStdCharInfoDataBases()
        self.page_info_db = PageInfoDataBases()
        self.page_temp_info_db = PageTempInfoDataBases()

        self.char_version = char_version

    async def get_std_writing(self, char_id):
        return await self.std_writing_db.get(char_id, version=self.char_version)

    async def get_control_std_writing(self, char_id):
        return await self.control_std_writing_db.get(char_id, version=self.char_version)

    async def get_page_info(self, page_id):
        page_info = await self.page_info_db.get(page_id)
        if page_info:
            page_type = page_info['page_type']
            page_temp_info = await self.page_temp_info_db.get(page_type)
            if page_temp_info:
                return dict(page_info, **page_temp_info)
            else:
                return None
        else:
            return None
