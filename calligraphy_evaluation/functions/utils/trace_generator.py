import math
import random
import numpy as np


class TraceGenerate:

    """
    生成随机的水平直线
    """
    @staticmethod
    def horizon_line_random(x_start=0.3, y_start=0.2, hinge=0.02, y_bias=0.002, length=20):
        result = []
        press_base = 0.2 + random.random() * 0.1
        for i in range(length):
            x = x_start + hinge * i
            y = y_start + random.uniform(-1, 1) * y_bias
            press = press_base + random.random() * 0.15
            result.append((y, x, press))
        result = np.array(result)
        return result

    """
    生成随机的垂直线条
    """
    @staticmethod
    def vertical_line_random(x_start=0.2, y_start=0.3, hinge=0.02, y_bias=0.002, length=20):
        result = []
        press_base = 0.15 + random.random() * 0.1
        for i in range(length):
            x = x_start + random.uniform(-1, 1) * y_bias
            y = y_start + hinge * i
            press = press_base + random.random() * 0.15
            result.append((y, x, press))
        result = np.array(result)
        return result

    """
    生成随机的倾斜直线
    """
    @staticmethod
    def slope_line_random(x_start=0.3, y_start=0.2, length=20, hinge=0.02, y_bias=0.002, slope_ratio=0.2):
        result = []
        press_base = 0.15 + random.random() * 0.1
        for i in range(length):
            x = x_start + hinge * i
            y = y_start + hinge * i * slope_ratio + random.uniform(-1, 1) * y_bias
            press = press_base + random.random() * 0.15
            result.append((y, x, press))
        result = np.array(result)
        return result

    """
    生成随机的圆弧
    """
    @staticmethod
    def circle_line_random(center=(0.5, 0.5), radian=0.3, y_bias=0.002, angle_hinge = 3, pts=61):
        result = []
        press_base = 0.15 + random.random() * 0.1
        for i in range(pts):
            angle = angle_hinge * i
            sinvalue = math.sin(math.radians(angle))
            cosvalue = math.cos(math.radians(angle))
            x = center[0] + radian * sinvalue
            y = center[1] + radian * cosvalue + random.uniform(-1, 1) * y_bias
            press = press_base + random.random() * 0.15
            result.append((y, x, press))
        result = np.array(result)
        return result
