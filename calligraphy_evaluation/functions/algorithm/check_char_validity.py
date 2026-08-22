""" 判断书写汉字正确性

    作者：
    创建日期：
"""
from calligraphy_evaluation.functions.algorithm import MatchChar
from calligraphy_evaluation.functions.label import INVALID_TYPE


class IsInvalidWriting(object):
    """ 验证书写正确性，包括：
        1.汉字辨识 2.笔划数
    """

    def __init__(self, model_dir):
        self.char_match = MatchChar(model_dir=model_dir)

    def __call__(self, user_wd, std_wd):
        if std_wd is None:
            return INVALID_TYPE['std_lib']
        elif not self._verify_char_type(user_wd, std_wd):
            fault_type = INVALID_TYPE['ocr']
        elif len(user_wd.strokes) > len(std_wd.strokes):
            fault_type = INVALID_TYPE['more_strokes']
        elif len(user_wd.strokes) < len(std_wd.strokes):
            fault_type = INVALID_TYPE['less_strokes']
        else:
            fault_type = INVALID_TYPE['none']
        return fault_type

    def _verify_char_type(self, user_wd, std_wd):
        return self.char_match(user_wd, std_wd)
    
    def pinyin_valid(self, user_mat, std_mat):
        similarity, consistent = self.char_match.compute_similarity(user_mat=user_mat, std_mat=std_mat)
        if consistent:
            return INVALID_TYPE['none']
        else:
            return INVALID_TYPE['ocr']

    @staticmethod
    def _verify_strokes_num(user_wd, std_wd):
        if len(user_wd.strokes) == len(std_wd.strokes):
            return True
        else:
            return False

    @property
    def invalid_type(self):
        return INVALID_TYPE
