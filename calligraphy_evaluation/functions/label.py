
# -------- algorithm -------- #
# 书写校验标签
INVALID_TYPE = {
    'none': 0,
    'std_lib': 1,  # 无对应标准模板
    'ocr': 2,  # 模型识别无效
    'more_strokes': 3,  # 多笔画
    'less_strokes': 4,  # 少笔画
    'redo_invalid': 5   # 经过重评仍然无法获取正确结果
}
# 笔划关系标签
STROKE_RElAT_T = {  # 单向笔划关系，即A->B
    'unknown': 0,
    'detached': 1,  # 离
    'connected': 2,  # 接
    'cut_off': 3,  # 切
    'cut_triple': 4  # 三叉相切
}
STROKE_BIRElAT_T = {  # 双向笔划关系，即A--B
    'unknown': 0,
    'detached': 1,
    'connected': 2,
    'cut_off': 3,
    'crossed': 4,
}
STROKE_BIRElAT_LABEL = {v: k for k, v in STROKE_BIRElAT_T.items()}


# -------- evaluator -------- #
# 笔划方向标签
STROKE_DIRECT_LABEL = {
    0: 'horizontal',  # 水平
    1: 'incline',  # 倾斜
    2: 'vertical',  # 竖直
    3: 'incline',  # 倾斜
}

# 笔划结构标签
STRUCTURE_LABEL = {
    0: '独体字',  # single
    1: '左右结构',  # left-right
    2: '左中右结构',  # left-middle-right
    3: '上下结构',  # top-bottom
    4: '上中下结构',  # top-middle-bottom
    5: '全包围结构',  # fully enclosed
    6: '半包围结构',  # semi enclosed
    7: '品字结构',  # pin
    8: '嵌套结构',  # nested
    9: '田字结构'
}
ADJ_STRUCT = ['左右结构', '上下结构', '左中右结构', '上中下结构', '品字结构']
EC_STRUCT = ['全包围结构', '半包围结构']


# -------- commentator -------- #
# 评语模块标签
LABEL_TO_TEXT = {
    'shape': {'h_more': '长', 'h_less': '矮', 'w_more': '宽', 'w_less': '窄',
              'area_more': '大', 'area_less': '小', 'more': '长', 'less': '短'},
    'position': {'U': '上', 'D': '下', 'L': '左', 'R': '右',
                 'RU': '右上', 'RD': '右下', 'LU': '左上', 'LD': '左下'},
    'radian': {'anti_clockwise': '角度太大', 'clockwise': '角度太小',
               'horizontal': '水平', 'no_horizontal': '倾斜', 'incline': '倾斜', 'no_incline': '正',
               'vertical': '垂直', 'no_vertical': '倾斜', 'mis_direct': '方向不对'},
    'distance': {'less': '紧密', 'more': '松散'},
    'curvature': {'more': '弯曲', 'less': '笔直', 'shake': '抖动'},
    'stroke_relation': {'detached': '相离', 'connected': '相连', 'cut_off': '相切', 'crossed': '相交'}

}
LABEL_TO_ANTONYM = {
    'shape': {'h_more': 'h_less', 'h_less': 'h_more', 'w_more': 'w_less', 'w_less': 'w_more',
              'area_more': 'area_less', 'area_less': 'area_more', 'more': 'less', 'less': 'more'},
    'position': {'U': 'D', 'D': 'U', 'L': 'R', 'R': 'L',
                 'RU': 'LD', 'RD': 'LU', 'LU': 'RD', 'LD': 'RU'},
    'radian': {'anti_clockwise': 'clockwise', 'clockwise': 'anti_clockwise',
               'horizontal': 'no_horizontal', 'no_horizontal': 'horizontal', 'incline': 'no_incline', 'no_incline': 'incline',
               'vertical': 'no_vertical', 'no_vertical': 'vertical'},
    'distance': {'less': 'more', 'more': 'less'},
    'curvature': {'more': 'less', 'less': 'more', 'shake': 'less'}
}

SEG_NUM_FOR_STROKE = {
    "撇": 1, "点": 1, "横": 1, "捺": 1, "竖": 1, "提画": 1,
    "卧钩": 2, "反捺": 1, "右点": 1, "垂露竖": 1, "左点": 1, "平捺": 1, "平撇": 1, "弯钩": 2,
    "悬针竖": 1, "提": 1, "撇折": 2, "撇点": 2, "斜捺": 1, "斜撇": 1, "斜钩": 2, "横折": 2, "横折弯": 3,
    "横折弯钩": 4, "横折折": 3, "横折折折": 4, "横折折折钩": 5, "横折折撇": 3, "横折提": 3, "横折钩": 3, "横撇": 2,
    "横撇弯钩": 4, "横斜钩": 3, "横钩": 2, "短撇": 1, "短横": 1, "短竖": 1, "竖弯": 2, "竖弯钩": 3, "竖折": 2,
    "竖折折": 3, "竖折折钩": 4, "竖折撇": 3, "竖提": 2, "竖撇": 1, "竖钩": 2, "长横": 1
}

SEG_MULTI_COEFF = {
    '撇': [0.25], '点': [0.1], '横': [1], '捺': [0.25], '竖': [1],
    '提画': [0.25, 0.25], '卧钩': [0.25, 0.25], '反捺': [0.25], '右点': [0.1],
    '垂露竖': [1], '左点': [0.1], '平捺': [0.25], '平撇': [0.25], '弯钩': [0.25, 0.1],
    '悬针竖': [1], '提': [0.5], '撇折': [0.25, 0.25],
    '撇点': [0.25, 0.1], '斜捺': [0.25], '斜撇': [0.25], '斜钩': [0.25, 0.1],
    '横折': [0.5, 0.25], '横折弯': [0.5, 0.25, 0.25], '横折弯钩': [0.5, 0.25, 0.25, 0.1],
    '横折折': [0.5, 0.25, 0.25], '横折折折': [0.5, 0.25, 0.25, 0.25],
    '横折折折钩': [0.5, 0.25, 0.25, 0.25, 0.1], '横折折撇': [0.5, 0.25, 0.25, 0.25],
    '横折提': [0.5, 0.25, 0.25], '横折钩': [0.5, 0.25, 0.1],
    '横撇': [0.5, 0.25], '横撇弯钩': [0.5, 0.25, 0.1, 0.1], '横斜钩': [0.5, 0.25, 0.1],
    '横钩': [0.5, 0.1], '短撇': [0.25], '短横': [0.8], '短竖': [0.8],
    '竖弯': [0.5, 0.25], '竖弯钩': [0.5, 0.1, 0.1], '竖折': [0.5, 0.5],
    '竖折折': [0.5, 0.25, 0.25], '竖折折钩': [0.5, 0.25, 0.1, 0.1],
    '竖折撇': [0.5, 0.25, 0.25], '竖提': [0.5, 0.2],
    '竖撇': [0.25], '竖钩': [0.8, 0.1], '长横': [1]
}
