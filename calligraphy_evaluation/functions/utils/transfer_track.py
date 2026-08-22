""" 轨迹迁移，用于将一种字帖上的轨迹迁移至另一种字帖

    作者：陈禹
"""

from calligraphy_evaluation.functions.preprocess.utils import \
    sdk_data_to_dms, dms_to_sdk_data, copybook_dms_to_cchars_dms, cchars_dms_to_copybook_dms, scale_dms

import copy


class TransferDMS(object):

    def __init__(self, eps_ratio=0.225):
        self.eps_ratio = eps_ratio

    def __call__(self, cb_dms, src_cbt, tar_cbt, pos_range=(0, 0, 12, 10)):
        cc_dms, cc_pos = copybook_dms_to_cchars_dms(cb_dms, src_cbt, eps_ratio=self.eps_ratio)
        # 将“汉字级点阵笔划”从源字帖box尺寸缩放到目标字帖box尺寸
        tar_cc_dms = []
        tar_cc_pos = []
        for dms, pos in zip(cc_dms, cc_pos):
            if self._is_in_pos_range(pos, pos_range):
                tar_cc_dms.append(scale_dms(dms, src_cbt.box_size, tar_cbt.box_size))
                tar_cc_pos.append(pos)
        # 迁移至目标字帖模板中，保持行列不变
        tar_cb_dms = cchars_dms_to_copybook_dms(copy.deepcopy(tar_cc_dms), tar_cc_pos, tar_cbt)
        return tar_cb_dms, tar_cc_dms

    @staticmethod
    def _is_in_pos_range(pos, pos_range):
        row, col = pos
        min_row, min_col, max_row, max_col = pos_range
        if min_row <= row < max_row and min_col <= col < max_col:
            return True
        else:
            return False


class TransferAppData(object):

    def __init__(self, eps_ratio=0.225):
        self.transfer = TransferDMS(eps_ratio)

    def __call__(self, app_data, src_cbt, tar_cbt):
        src_dms = sdk_data_to_dms(app_data)
        tar_dms, _ = self.transfer(src_dms, src_cbt, tar_cbt)
        # TODO: 空tar_dms处理
        if tar_dms is None:
            return None
        return dms_to_sdk_data(tar_dms)
