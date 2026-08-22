from calligraphy_evaluation.functions.preprocess.param import DPI, COORD_COEF, PRESS_BIAS, RADIUS_COEF
from calligraphy_evaluation.functions.label import STRUCTURE_LABEL


def dm_coord_to_pix_coord(v, coef=COORD_COEF, dpi=DPI):
    """ “点阵坐标”转换到“像素坐标” """
    return round(v * dpi * coef)


def pix_coord_to_dm_coord(v, coef=COORD_COEF, dpi=DPI):
    """ “像素坐标”转换到“点阵坐标” """
    return v / dpi / coef


def dm_press_to_pix_radius(press, bias=PRESS_BIAS, coef=RADIUS_COEF, dpi=DPI):
    """ “压力系数”转换到“像素半径” """
    radius = max(1, (press - bias)) * coef
    return max(1, dm_coord_to_pix_coord(radius, dpi))


def convert_structure_label(structure_label):
    return STRUCTURE_LABEL[structure_label]


def mm2pix(mm: float, dpi=DPI):
    return int(round(mm / 25.4 * dpi))


def pix2mm(pix: int, dpi=DPI):
    return pix / dpi * 25.4


def inch2mm(inch: float):
    return inch * 25.4


def mm2inch(mm: float):
    return mm / 25.4


def pt2pix(pt: int, dpi=DPI):
    inch = pt / 72
    mm = inch2mm(inch)
    return mm2pix(mm, dpi)


def pix2pt(pix: int, dpi=DPI):
    mm = pix2mm(pix, dpi)
    inch = mm2inch(mm)
    return int(round(inch * 72))











