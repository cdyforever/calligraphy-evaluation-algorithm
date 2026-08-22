# model params
MODEL_FILE = "stroke_extract.onnx"
MODEL_SCORE_THRESH = 0.1
VALID_CHAR_THRESH = 0.3

# mask params
MASK_SIZE = 224
MASK_IOU_THRESH = 0.5
MASK_MIN_AREA = 4

# sample params
SAMPLE_OPP_MIN = 4
SAMPLE_OPP_MAX = 8
SAMPLE_THREE_PTS = 20
SAMPLE_TWO_PTS = 7
SAMPLE_THREE_PTS = 20

# skeleton params
SKELETON_MIN_PIXEL = 2
SKELETON_CROSS_MAX_NUM = 2
SKELETON_EDGE_PIXEL_SUM = 2
SKELETON_TREE_PIXEL_SUM = 3
SKELETON_APART_DIS = 3
SKELETON_INSERT_DIS = 24
SKELETON_INSERT_DIS_MAX = 4

# stroke params
STROKE_MIN_WIDTH = 3.0

# stroke join params
JOIN_MIN_STROKE_LENGTH = 7
HEAD_TAIL_LENGTH = 0.05
MIN_DIS_RATIO = 0.5
JOIN_MASK_IOU_VALUE = 0.45
MAX_CON_DIS = 0.07
HARD_STROKE_MAX_DIS = 0.15
HARD_STROKE_JOIN_MIN_SIMI = 0.7
IGNORE_LENGTH = 4
MIN_DIS_CONNECT = 3
MAX_DIS_UNCONNECT = 5
IGNORE_MAX_RATIO = 0.33

# strokes 
CATEGORY_IDX = {'点': 1, '横': 2, '竖': 3, '撇': 4, '提': 5,
                '横折': 6, '横撇/横钩': 7, '横撇': 7, '横钩': 7, '横折钩': 8, '竖弯钩': 9,
                '横折弯钩/横斜钩': 10, '横折弯钩': 10, '横斜钩': 10, '竖折折钩': 11, '横折折/横折弯': 12, '横折折': 12,
                '横折弯': 12, '横折提': 13, '横折折折钩/横撇弯钩': 14, '横折折折钩': 14, '横撇弯钩': 14, '竖折撇/竖折折': 15,
                '竖折撇': 15, '竖折折': 15, '横折折撇': 16, '横折折折': 16, '捺': 17, '斜钩': 18,
                '卧钩': 18, '卧勾': 18, '弯钩': 19, '竖钩': 20, '竖折/竖弯': 21, '竖折': 21,
                '竖弯': 21, '撇折': 22, '撇点': 23, '竖提': 24}