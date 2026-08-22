GEOM_PIX_T = 63

CORNER_B_SPLINE_K = 2
# 拐点条件（采样线段距离，弧度）
CORNER_GAPS_RAD_T = ((0.05, 0.75), (0.16, 0.7))
CORNER_GAP_WAVE = 0.2
CORNER_EPS = 0.035
CORNER_R_GAP2EPS = 0.7
CORNER_R_CANDI = 1.75
CORNER_R_FUSE = 1.42
CORNER_NPU = 25

SEG_MATCH_DOT_LEN = 0.275  # 小笔划长度上限
SEG_MATCH_MAJOR_LEN = 0.6  # 主笔段长度下限
SEG_MATCH_RADI = 0.225   # 同方向夹角弧度上限
SEG_MATCH_DELTA_RATIO = 0.25  # 长度比例差距阈值

JOINT_DIS = 0.008  # 对于可合并的两笔，前一笔末尾与后一笔开头最大距离
JOINT_PRESS = 0.2  # 对于可合并的两笔，前一笔末尾与后一笔开头最小压力
JOINT_PRESS_DIFF = 0.5  # 对于可合并的两笔，前一笔末尾与后一笔开头最大压力差
MIN_PRESS_THRESH = 0.1  # 压力阈值，过滤书写收笔时拉出的细丝线
MIN_TRACK_AREA = 0.01  # 误触点的最大面积
MIN_POINTS_DIST = 0.1


