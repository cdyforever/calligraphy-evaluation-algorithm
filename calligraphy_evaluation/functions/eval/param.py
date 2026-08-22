# 8个方向对应的弧度
DIRECT_RANGE = (('R', 0.125),
                ('RU', 0.375),
                ('U', 0.625),
                ('LU', 0.875),
                ('L', 1.125),
                ('LD', 1.375),
                ('D', 1.625),
                ('RD', 1.875),
                ('R', 2))


# ------------ 评价参数 ------------ #

# 每种笔划每个笔段的弯曲度差异缩放系数
SEG_CURVATURE_TOLERANCE_COEF_FOR_STROKE = {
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

# 其中DELTA均为与模板的差异值，BIAS均为归一化坐标内的绝对值
CONTOUR_DIST_T = 0.075  # 距离(归一化后)阈值，用于判断中心点是否过远
CONTOUR_LEN_BIAS = 0.2
CONTOUR_DELTA_LEN_T = 0.12
CONTOUR_AREA_BIAS = 0.25
CONTOUR_DELTA_AREA_T = 0.10

STRUCT_ADJ_DIST_BIAS = 0.2
STRUCT_ADJ_DELTA_DIST_T = 0.15
STRUCT_ADJ_RADIAN_T = 0.4  # 相邻结构部件连线同方向

STRUCT_EC_DIST_BIAS = 0.2
STRUCT_EC_DELTA_DIST_T = 0.2
STRUCT_EC_RADIAN_T = 2.0  # 包围结构不评价部件连线方向
STROKE_DELTA_INTER_DIST_T = 0.14  # 笔画间绝对距离差距阈值
OVERLAP_THRESH = 0.2

STROKE_LEN_BIAS = 0.2
STROKE_DELTA_LEN_T = 0.15
STROKE_RADIAN_T = 0.06
STROKE_MIS_DIRECT_RADIAN_T = 0.25
SEG_DELTA_LEN_T = 0.15
CURV_FIT_T = 0.18  # 用于区分笔画弯曲度是否一致，小于一致；大于不一致
CURV_STATUS_T = 0.01  # 用于区分弯曲度状况

STROKE_POS_DIST_BIAS = 0.2
STROKE_POS_DELTA_DIST_T = 0.25
STROKE_POS_RADIAN_T = 0.125


# ------------ 打分参数 ------------ #
ENSEMBLE_STATIS = {
    'distance': {'lambda': 0.285, 'y_mean': -1.9565, 'y_std': 0.292, 'y_max': -1.3, 'y_min': -2.6536},
    'delta_h': {'lambda': 0.3449, 'y_mean': -1.6353, 'y_std': 0.4091, 'y_max': -0.6828, 'y_min': -2.894},
    'delta_w': {'lambda': 0.3513, 'y_mean': -1.4003, 'y_std': 0.4553, 'y_max': -0.4066, 'y_min': -2.3971},
    'delta_area': {'lambda': 0.3503, 'y_mean': -1.2765, 'y_std': 0.5015, 'y_max': -0.1816, 'y_min': -2.4232},
}
COMPONENTS_STATIS = {
    'distance': {'lambda': 0.2735, 'y_mean': -1.9497, 'y_std': 0.3131, 'y_max': -1.254, 'y_min': -2.6694},
    'delta_h': {'lambda': 0.3333, 'y_mean': -1.6165, 'y_std': 0.448, 'y_max': -0.5338, 'y_min': -2.9936},
    'delta_w': {'lambda': 0.3282, 'y_mean': -1.411, 'y_std': 0.4903, 'y_max': -0.3211, 'y_min': -2.5031},
    'delta_area': {'lambda': 0.3156, 'y_mean': -1.3604, 'y_std': 0.5392, 'y_max': -0.1561, 'y_min': -2.6159},
}
STRUCT_ADJ_STATIS = {
    'included_radian': {'lambda': 0.3361, 'y_mean': -2.0557, 'y_std': 0.2747, 'y_max': -1.3752, 'y_min': -2.716},
    'delta_dist': {'lambda': 0.2905, 'y_mean': -1.784, 'y_std': 0.4689, 'y_max': -0.7161, 'y_min': -2.8711},
    'delta_mv': {'lambda': 0.2783, 'y_mean': -1.5704, 'y_std': 0.3631, 'y_max': -0.6278, 'y_min': -2.4258}
}
STRUCT_EC_STATIS = {
    'included_radian': {'lambda': 0.175, 'y_mean': -2.238, 'y_std': 0.6142, 'y_max': -0.3393, 'y_min': -3.8156},
    'delta_dist': {'lambda': 0.1428, 'y_mean': -1.8621, 'y_std': 0.7673, 'y_max': -0.0693, 'y_min': -3.6792},
    'delta_mv': {'lambda': 0.196, 'y_mean': -1.4399, 'y_std': 0.4843, 'y_max': -0.1157, 'y_min': -2.5733}
}
STROKES_STATIS = {
    'delta_len': {'lambda': 0.2239, 'y_mean': -1.6963, 'y_std': 0.6522, 'y_max': -0.1352, 'y_min': -3.2651},
    'pos_included_radian': {'lambda': 0.1103, 'y_mean': -2.2985, 'y_std': 0.8934, 'y_max': -0.1756, 'y_min': -4.5951},
    'pos_delta_dist': {'lambda': 0.1987, 'y_mean': -1.5564, 'y_std': 0.7495, 'y_max': 0.2321, 'y_min': -3.3719},
    'pos_delta_mv': {'lambda': 0.1395, 'y_mean': -1.2043, 'y_std': 0.6372, 'y_max': 0.3838, 'y_min': -2.7806}
}
SEGMENTS_STATIS = {
    'delta_ratio': {'lambda': 0.2196, 'y_mean': -2.0309, 'y_std': 1.3173, 'y_max': 0.0922, 'y_min': -4.4742},
    'delta_curv': {'lambda': 0.33587, 'y_mean': -1.4122, 'y_std': 0.2238, 'y_max': -0.0215, 'y_min': -2.8266},
    'included_radian': {'lambda': 0.2499, 'y_mean': -2.207, 'y_std': 0.4478, 'y_max': -1.1661, 'y_min': -3.2752}
}
STROKE_REL_FACTOR = {'max_delta': 0.25, 'factor': 0.675}
OVERLAP_FACTOR = {'max_delta': 1, 'factor': 1.5}
INTER_STRO_DIST_FACTOR = {'max_delta': 1, 'factor': 0.85}
STROKE_ORD_FACTOR = {'max_delta': 1, 'factor': 1}

PEAK_INCLINE_FACTOR = 0.375
PEAK_FLATTEN_FACTOR = 1.25


# 轮廓打分系数，用于评价整体、部件
SHAPE_H_COEF = 0.35
SHAPE_W_COEF = 0.35
SHAPE_AREA_COEF = 0.3
SHAPE_COEF = 0.4
DIS_COEF = 0.3
OVERLAP_COEF = 0.6
INTER_STROKES_COEF = 0.3
# 笔划打分系数
SEG_LEN_COEF = 0.3
SEG_CURV_COEF = 0.4
SEG_RADIAN_COEF = 0.3
STROKE_LEN_COEF = 0.2
STROKE_TREND_COEF = 0.4
STROKE_MV_COEF = 0.4
STROKE_TIP_DISCOUNT_COEF = 0.025
# 结构系数
COMP_RElATION_COEF = 0.45
COMP_CONTOUR_COEF = 0.25
STROKE_REL_COEF = 0.3
# 总分系数
ENSEMBLE_COEF = 0.1
STRUCTURE_COEF = 0.4
STROKE_COEF = 0.3
STROKE_NUM_COEF = 0.1
STROKE_ORDER_COEF = 0.1

# 缺陷影响系数，若大于1，高分权重下降速度快。反之低分权重上升速度快
DEFECT_DIM_FACTOR = 0.3  # 不同维度
DEFECT_OBJ_FACTOR = 0.25  # 部件
DEFECT_REL_FACTOR = 0.25  # 部件关系
DEFECT_STR_FACTOR = 0.25  # 笔划
DEFECT_SEG_FACTOR = 0.25  # 笔段
DEFECT_ITS_FACTOR = 2.00
# 平均系数，降低缺陷影响，使每项影响平均化
BASE_DIM = 1
BASE_OBJ = 1
BASE_REL = 1
BASE_STR = 1.5
BASE_SEG = 1
BASE_ITS = 1
