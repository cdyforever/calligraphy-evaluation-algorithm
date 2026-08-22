from calligraphy_evaluation.functions.algorithm.param import GEOM_PIX_T
from calligraphy_evaluation.functions.utils.geom_func import detach_pix_from_mat, get_focus, get_box


class GetCharFeature(object):

    def __init__(self, pix_thresh=GEOM_PIX_T):
        self.pix_thresh = pix_thresh

    def __call__(self, cchar_wd):
        """
        提取文字特征，返回文字的中心点和面积
        """
        char_mat = cchar_wd.mat
        points_y, points_x = detach_pix_from_mat(char_mat, self.pix_thresh)
        result = {
            'focus': get_focus(points_y, points_x),
            'box': get_box(points_y, points_x),
        }
        return result
