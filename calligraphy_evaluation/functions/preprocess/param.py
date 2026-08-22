

# ---------- custom_type ---------- #
DPI = 300
COORD_COEF = 1 / (2.54 * 10)
PRESS_BIAS = 30
RADIUS_COEF = 1 / (2 * 256)

DEFAULT_IMG_SIZE = (128, 128)  # WritingData中图像默认大小
# DEFAULT_IMG_SIZE = (1024, 1024)  # H, W 与numpy一致
INIT_IMG_RES = 1024  # 高质量轨迹还原时的初始分辨率
LINE_RES = 256  # 缩放到该分辨率下，长度不低于1个像素的线可被绘制
W_RATIO = 31  # 轨迹还原宽度系数
W_MIN = 1  # 轨迹还原宽度最小值
NPU = 32  # 重新采样的轨迹点数/单位长度
SG_WINDOW = 7  # savgol轨迹平滑窗口大小
SG_RANK = 2  # savgol轨迹平滑算法级数
GIF_FPS = 4
GIF_DPS = 0.2  # 每帧画线距离

BURR_PRESS = 1.25 / W_RATIO  # 压力阈值，过滤笔画首尾毛刺
COVER_RATIO = 0.85  # 交集覆盖比例，用于过滤填笔笔画
