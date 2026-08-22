# -*- coding: utf-8 -*-
""" 测试用，对提取的笔划轨迹进行测试，输出评论结果

    接口类型: test_comment
    作者：陈国栋

"""
import numpy as np
from calligraphy_evaluation.functions.preprocess import WritingData


def pts_to_dict(strokes):
    dicts = []
    for stroke in strokes:
        stroke_dict = []
        for pt in stroke:
            y, x, press, time = pt
            savedict = {}
            savedict["y"] = y
            savedict["x"] = x
            savedict["width"] = press
            savedict["time"] = time
            stroke_dict.append(savedict)
        dicts.append(stroke_dict)
    return dicts

def arrays_to_wd(dm_arrays):
    user_wd = WritingData(dm_arrays)
    return user_wd

def test_comment(dm_arrays):
    """
    测试，输入为文字的笔划数据，输出为评论结果
    """
    user_wd = arrays_to_wd(dm_arrays=dm_arrays)
    # norm_stroke_dicts = pts_to_dict(dm_arrays)
    # comment_data = loop.run_until_complete(esnw.run(norm_stroke_dicts, char_id=char_id, images=True))
    # print(comment_data["comment"])
    return user_wd
