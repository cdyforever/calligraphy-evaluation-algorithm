# -*- coding: utf-8 -*-
""" “汉字图像匹配算法”，输入标准模版汉字图像和手写汉字图像，输出匹配的相似度

    接口类型：CharMatcher
    作者：陈国栋
    创建日期：03/17/2022
    修改日期：07/27/2022

"""
import numpy as np

from calligraphy_evaluation.config import MODEL_DIR
from calligraphy_evaluation.functions.algorithm.match_char.ocr_model import CharModel
from calligraphy_evaluation.functions.algorithm.match_char.std_chars import STD_CHARS


# 笔划匹配列表
STROKE_CANDIDATE_LIST = [
    ["_卧钩", "_斜钩"],
    ["_竖弯", "_竖弯钩", "_竖折", "_撇折", "_撇点"],
    ["_短横", "_长横"],
    ["_垂露竖", "_悬针竖", "_短竖"],
    ["_反捺", "_斜捺", "_平捺", "_右点"],
    ["_左点", "_短竖", "_平撇", "_斜撇", "_短撇", "_竖撇", "_提"],
    ["_弯钩", "_竖钩"],
    ["_竖折折钩", "_竖折撇", "_竖折折"],
    ["_横折弯", "_横折弯钩", "_横折折", "_横折提", "_横斜钩"],
    ["_横折折折", "_横折折撇", "_横折折折钩", "_横撇弯钩"],
    ["_横折", "_横折钩", "_横撇"]
]

SPECIAL_STRU = ["左右结构", "上下结构"]


class MatchChar(object):

    def __init__(self, model_dir):
        """
        汉字图像匹配模型初始化
        模型下载地址：http://123.57.53.249/extract.onnx（最新版）
        """
        self.char_model_dir = model_dir
        self.char_model = CharModel(model_dir=self.char_model_dir)
        self.part_compare = False
        self.char_list = STD_CHARS
        self.char_score_thresh = 0.45
        self.stroke_score_thresh = 0.3
        return

    def _find_candidate_match_list(self, char_id):
        """
        如果是笔划，则返回笔划的相近匹配笔划列表
        *** 目前尚未测出 竖提 横钩 相近的笔划，暂且按照字符处理
        """
        match = None
        for match_list in STROKE_CANDIDATE_LIST:
            if char_id in match_list:
                match = match_list
                break
        return match

    def _get_match_result_for_new_char(self, user_feature, std_feature, thresh):
        """
        如果 char id 不在字典，则直接使用相似度判断
        """
        cos_distance = np.dot(user_feature, std_feature)
        char_match_result = True if cos_distance > thresh else False
        return char_match_result

    def _get_part_mat(self, std_wd, user_wd, components):
        part_0 = components[0]
        std_part_mat = np.max(std_wd.stacked_mat[part_0], axis=0)
        user_part_mat = np.max(user_wd.stacked_mat[part_0], axis=0)
        std_part_feature, _ = self.char_model.infer(std_part_mat)
        user_part_feature, _ = self.char_model.infer(user_part_mat)
        cos_distance = np.dot(user_part_feature, std_part_feature)
        if cos_distance < self.stroke_score_thresh:
            return False
        else:
            return True

    def _get_match_result_for_char(self, user_wd, std_wd, char_id, thresh):
        """
        如果不是笔划，则通过阈值和 top5 index 进行判断
        """
        user_mat = user_wd.mat
        components = std_wd.components
        structure_name = std_wd.structure_name
        if structure_name in SPECIAL_STRU:
            self.part_compare = True
        cos_distance = self.char_model.infer(user_mat)[1]
        std_label_index = self.char_list.index(char_id)
        index_sort_list = np.argsort(cos_distance)[::-1]
        top_five_index = index_sort_list[:5].tolist()
        # print("top five ", top_five_index, " and current idx is ", std_label_index)
        if std_label_index == top_five_index[0]:
            char_match_result = True
        elif cos_distance[std_label_index] > thresh and std_label_index in top_five_index:
            if self.part_compare:
                if self._get_part_mat(user_wd, std_wd,components):
                    char_match_result = True
                else:
                    char_match_result = False
            else:
                char_match_result = True
        else:
            char_match_result = False
        return char_match_result

    def _get_match_result_for_stroke(self, user_wd, match_candidate, thresh):
        """
        如果是笔划，则通过匹配列表内最大的相似度来判断
        """
        model_output = self.char_model.infer(user_wd.mat)[1]
        cosine_list = []
        for stroke_name in match_candidate:
            stroke_index = self.char_list.index(stroke_name)
            cosine_list.append(model_output[stroke_index])
        char_match_result = True if max(cosine_list) > thresh else False
        return char_match_result
    
    def compute_similarity(self, user_mat, std_mat):
        """
        新增方法，拼音图像测试相似度
        """
        user_mat_inv = 255 - user_mat
        user_feature, _ = self.char_model.infer(user_mat_inv)
        std_feature, _ = self.char_model.infer(std_mat)
        similarity = np.dot(user_feature, std_feature)
        consistent = True if similarity > self.stroke_score_thresh else False
        return similarity, consistent

    def __call__(self, user_wd, std_wd):
        """
        汉字图像匹配，获取模版文字图像和手写文字图像的匹配相似度
        tar_strokes: 手写文字对象
        std_strokes: 模板文字对象
        """
        char_id = std_wd.name
        match_candidate = self._find_candidate_match_list(char_id)
        if char_id not in self.char_list:
            current_thresh = self.char_score_thresh
            std_mat = std_wd.mat
            user_mat = user_wd.mat
            std_feature, _ = self.char_model.infer(std_mat)
            user_feature, _ = self.char_model.infer(user_mat)
            match_result = self._get_match_result_for_new_char(user_feature, std_feature, current_thresh)
        elif match_candidate is None:
            current_thresh = self.char_score_thresh
            match_result = self._get_match_result_for_char(user_wd, std_wd, char_id, current_thresh)
        else:
            current_thresh = self.stroke_score_thresh
            match_result = self._get_match_result_for_stroke(user_wd, match_candidate, current_thresh)
        return match_result


class LimitedCharOCR(object):
    """ 在有限生字范围内，判断当前字最可能的类别 """

    def __init__(self, model_dir=MODEL_DIR):
        """
        汉字识别模型初始化
        模型下载地址：http://123.57.53.249/charmodel.onnx（最新版）
        """
        self.char_model_dir = model_dir
        self.char_model = CharModel(model_dir=self.char_model_dir)
        self.char_list = STD_CHARS

    def __call__(self, user_mat: np.ndarray, char_ids: list = None, top: int =1) -> list:
        """ 有限范围汉字识别
            输入：
                user_mat: wd.mat；手写图像矩阵
                char_ids: 限制生字范围，识别结果只会从其中找最优；若为None则不做限制
            返回：
                char_ids:
        """
        _, cos_distance = self.char_model.infer(user_mat)
        char_ids = self._get_most_similar_char(cos_distance, char_ids, top)
        return char_ids

    @staticmethod
    def _get_most_similar_char(cos_distance, char_ids: list, top: int):
        # TODO: 校验cos_distance与STD_CHARS数量一致，以检测模型版本
        candidate_inds, candidate_chars = [], []
        if not char_ids:
            candidate_inds = list(range(len(STD_CHARS)))
            candidate_chars = STD_CHARS
        else:
            for candidate_char in char_ids:
                if candidate_char in STD_CHARS:
                    candidate_inds.append(STD_CHARS.index(candidate_char))
                    candidate_chars.append(candidate_char)
        assert len(candidate_inds) > 0, "候选的文字不在标准字库里"
        candidate_cost_distance = cos_distance[candidate_inds]
        chose_idx = np.argsort(candidate_cost_distance)[::-1][:top]
        return [candidate_chars[i] for i in chose_idx]
