

class AlgorithmError(Exception):

    def __init__(self, *args):
        super().__init__(*args)


class AlgorithmCharValidityError(AlgorithmError):
    """ 汉字正确性异常 """
    pass


class AlgorithmUnknownPageIDError(AlgorithmError):
    """ 未知的page_id """
    pass

class AlgorithmUnknownQRCode(AlgorithmError):
    """ 二维码相关 """
    pass

class AlgorithmWrongCharIDError(AlgorithmError):
    """ 错误的char_id形式 """
    pass

class AlgorithmEmptyStdCharError(AlgorithmError):
    """ 无标准字库（汉字轨迹） """
    pass


class AlgorithmEmptyStdTrackError(AlgorithmError):
    """ 无标准轨迹库（非汉字轨迹） """
    pass


class AlgorithmIgnoredTrackError(AlgorithmError):
    pass


class RequestDatabaseError(Exception):

    def __init__(self, table):
        self.table = table

    def __str__(self):
        return "查询%s异常" % self.table


class RequestInputFormatError(Exception):
    pass
