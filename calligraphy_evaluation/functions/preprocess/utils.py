from calligraphy_evaluation.functions.preprocess import WritingData, StdCharWritingData
from calligraphy_evaluation.functions.preprocess import DotMatStrokes, DotMatNormTrack
from calligraphy_evaluation.functions.preprocess.db import ResourceDataBase
from calligraphy_evaluation.functions.preprocess.func import dm_coord_to_pix_coord, pix_coord_to_dm_coord
from calligraphy_evaluation.functions.utils.geom_func import euclidean_distance, get_points_center

import copy
import numpy as np
from sklearn.cluster import DBSCAN
from PIL import Image
import base64
from io import BytesIO


def nsd_to_dmnt(stroke_dicts):
    """ 归一化字典结构轨迹转数组结构轨迹 """
    norm_arrays = []
    for stroke in stroke_dicts:
        norm_arr = [[point['y'],
                     point['x'],
                     point['width'],
                     point.get('timestamp', 0)]
                    for point in stroke
                    ]
        norm_arr = np.array(norm_arr, dtype=np.float32)
        if len(norm_arr) > 0:
            norm_arrays.append(norm_arr)
    return DotMatNormTrack(norm_arrays)


def dmnt_to_nsd(dmnt):
    """ 数组结构轨迹转归一化字典结构轨迹 """
    stroke_arrays = dmnt.arrays
    stroke_dicts = []
    for stroke_array in stroke_arrays:
        stroke = []
        for pt in stroke_array:
            if len(pt) == 3:
                y, x, p = pt
                t = 0
            else:
                y, x, p, t = pt
            point = {'y': np.float32(y),
                     'x': np.float32(x),
                     'width': np.float32(p),
                     'timestamp': np.float32(t)
                     }
            stroke.append(point)
        stroke_dicts.append(stroke)
    return stroke_dicts


def sdk_data_to_dms(app_data):
    # TODO: 与平台对接数据格式(暂时与旧版一致)
    strokes = app_data['strokes']
    page_id = app_data['pageId']
    stroke_arrays = []
    for stroke in strokes:
        stroke_array = [[dm_coord_to_pix_coord(point['y']),
                         dm_coord_to_pix_coord(point['x']),
                         point['width'],
                         point.get('timestamp', 0)]
                        for point in stroke
                        ]
        stroke_array = np.array(stroke_array, dtype=np.float32)
        if len(stroke_array) > 0:
            stroke_arrays.append(stroke_array)
    return DotMatStrokes(arrays=stroke_arrays, page_id=page_id)


def dms_to_sdk_data(dms):
    stroke_arrays = dms.arrays
    page_id = dms.page_id
    paper_type = dms.paper_type
    strokes = []
    for stroke_array in stroke_arrays:
        stroke = []
        for pt in stroke_array:
            if len(pt) == 3:
                y, x, p = pt
                t = 0
            else:
                y, x, p, t = pt
            point = {
                'y': np.float32(pix_coord_to_dm_coord(y)),
                'x': np.float32(pix_coord_to_dm_coord(x)),
                'width': np.float32(p),
                'timestamp': np.float32(t),
            }
            stroke.append(point)
        strokes.append(stroke)
    app_data = {
        'strokes': strokes,
        'pageId': page_id,
        'paperType': paper_type
    }
    return app_data


def img_b64_to_img_np(img_base64):
    b64bin = base64.b64decode(img_base64)
    img = Image.open(BytesIO(b64bin))
    img_np = np.asarray(img)
    return img_np


def img_np_to_img_b64(img_np):
    if len(img_np.shape) == 3:
        _, _, c = img_np.shape
        fname = 'png' if c == 4 else 'jpeg'
    else:
        fname = 'jpeg'
    buffer = BytesIO()
    img = Image.fromarray(img_np)
    img.save(buffer, format=fname, quality=100)
    img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return img_base64


def joint_cchars_dms_in_same_region(cchars_dms, cchars_pos, copybook_page):
    """ 合并在同一个区域的dms """
    pos_idx = {}
    for pos in cchars_pos:
        pos_idx[pos] = [idx for idx in range(len(cchars_pos)) if cchars_pos[idx] == pos]

    new_cchars_dms = []
    new_cchars_pos = []
    for pos, idxes in pos_idx.items():
        if len(idxes) > 1:
            new_arrays = []
            for idx in idxes:
                cchar_dms = cchars_dms[idx]
                offset_y, offset_x = cchar_dms.offset
                cchar_dms = cchar_dms.shift(-offset_y, -offset_x)
                new_arrays.extend(cchar_dms.arrays)
            new_cchar_dms = DotMatStrokes(arrays=new_arrays, page_id=copybook_page.page_id)
            region = copybook_page.query_region_by_position(pos)
            offset_y, offset_x = region[1], region[0]
            new_cchar_dms = new_cchar_dms.shift(-offset_y, -offset_x)
            new_cchars_dms.append(new_cchar_dms)
        else:
            new_cchars_dms.append(cchars_dms[idxes[0]])
        new_cchars_pos.append(pos)
    return new_cchars_dms, new_cchars_pos


def copybook_dms_to_cchars_dms(copybook_dms, copybook_page, eps_ratio=0.25):
    """ 按字帖模，将“字帖级点阵笔划”切分成“汉字级点阵笔划”
        输入：
            copybook_dms: 字帖级点阵笔划
            copybook_page: 字帖模板
            eps_ratio: 计算eps的系数
        返回：
            cchars_dms: 独立的“汉字级点阵笔划”
            cchars_pos: ......对应的字帖行列
    """
    copybook_dms = copy.deepcopy(copybook_dms)
    arrays = copybook_dms.arrays
    page_id = copybook_dms.page_id
    stroke_clusters, n_char = cluster_strokes_to_cchar(arrays, copybook_page, eps_ratio)
    cchars_dms = []
    cchars_pos = []
    for char_idx in range(n_char):
        # 找到当前汉字的笔划
        idxes_in_char = np.where(stroke_clusters == char_idx)[0]
        arrays_in_char = [arrays[idx] for idx in idxes_in_char]
        cchar_dms = DotMatStrokes(arrays=arrays_in_char, page_id=page_id)
        # 查询汉字所属区域
        position = copybook_page.query_position_by_point(cchar_dms.center)
        if None not in position:
            region = copybook_page.query_region_by_position(position)
            offset_y, offset_x = region[1], region[0]
            # 轨迹坐标偏移，使每个汉字轨迹独从字帖坐标分离
            cchar_dms = cchar_dms.shift(-offset_y, -offset_x)
            cchars_dms.append(cchar_dms)
            cchars_pos.append(position)
    cchars_dms, cchars_pos = joint_cchars_dms_in_same_region(cchars_dms, cchars_pos, copybook_page)
    return cchars_dms, cchars_pos


def cchars_dms_to_copybook_dms(cchars_dms, cchars_pos, copybook_page):
    """ 将“汉字级点阵笔划”还原成“字帖级点阵笔划”
        虽然dms记录了偏移量，但此处为通用方法，将独立的点阵笔划还原到任意字帖模板
        如果要适应新字帖模板的方格。须在传入前缩放
        输入：
            cchars_dms: 汉字级点阵笔划
            cchars_pos: ......对应的行列
            copybook_page: 目标字帖页
    """
    # TODO: 空列表处理
    if len(cchars_dms) == 0:
        return None
    cchars_dms = copy.deepcopy(cchars_dms)
    stroke_arrays = []
    for cchar_dms, cchar_pos in zip(cchars_dms, cchars_pos):
        region = copybook_page.query_region_by_position(cchar_pos)
        offset_y, offset_x = region[1], region[0]
        new_cchar_dms = cchar_dms.shift(offset_y, offset_x)
        stroke_arrays.extend(new_cchar_dms.arrays)
    page_id = copybook_page.page_id
    paper_type = copybook_page.paper_type
    return DotMatStrokes(arrays=stroke_arrays, page_id=page_id, paper_type=paper_type)


def scale_dms(src_dms, src_region_size, tar_region_size):
    """ 等比例缩放“汉字级点阵笔划”到新的尺寸
    """
    src_h, src_w = src_region_size
    tar_h, tar_w = tar_region_size
    # 将源region中的轨迹缩放到目标region中
    arrays = src_dms.normalize(src_h, src_w)
    for array in arrays:
        array[:, 0] = np.round(array[:, 0] * tar_h)
        array[:, 1] = np.round(array[:, 1] * tar_w)
    page_id = src_dms.page_id
    paper_type = src_dms.paper_type
    return DotMatStrokes(arrays=arrays, page_id=page_id, paper_type=paper_type)


def align_cchar_wd(src_wd, centroid_src, centroid_tar, rect_src, rect_tar):
    """ 对齐wd """
    _, _, src_w, src_h = rect_src
    _, _, tar_w, tar_h = rect_tar
    assert src_w > 0 and src_h > 0
    assert tar_w > 0 and tar_h > 0
    # w_ratio = tar_w / src_w
    # h_ratio = tar_h / src_h
    # # 按HW中差距小的值为对齐标准，等比缩放
    # ratio = w_ratio if abs(w_ratio - 1) > abs(h_ratio - 1) else h_ratio

    ratio = (tar_h + tar_w + tar_h * tar_w) / (src_h + src_w + src_h * src_w)
    ratio = min(ratio, 1 / src_w, 1 / src_h)
    arrays = copy.deepcopy([stroke.array for stroke in src_wd.strokes])
    src_y, src_x = centroid_src
    tar_y, tar_x = centroid_tar
    for array in arrays:
        array[:, 0] = (array[:, 0] - src_y) * ratio + tar_y
        array[:, 1] = (array[:, 1] - src_x) * ratio + tar_x
    return WritingData(stroke_norm_arrays=arrays, optim=False)


def get_components_writing_data(src_wd, strokes_idx_in_comps: list = None):
    """ 汉字数据拆分成部件数据 """
    assert isinstance(src_wd, WritingData)
    comps_wd = []
    if isinstance(src_wd, StdCharWritingData):
        strokes_idx_in_comps = src_wd.components

    for strokes_idx in strokes_idx_in_comps:
        comp_stroke_arrays = [src_wd.strokes[i].array for i in strokes_idx]
        comp_wd = WritingData(stroke_norm_arrays=comp_stroke_arrays, optim=False)
        comps_wd.append(comp_wd)
    return comps_wd


def cluster_strokes_to_cchar(stroke_arrays, copybook_page, eps_ratio):
    """ 按空间距离将笔划聚类成汉字
        返回：
            stroke_clusters: 每个笔划所属汉字的索引
            n_char: 汉字个数
    """
    # 获取每一笔的图像中心
    stroke_centers = []
    for stroke_array in stroke_arrays:
        center = get_points_center(stroke_array[:, :2])
        stroke_centers.append(center)
    stroke_centers = np.asarray(stroke_centers)
    box_h = copybook_page.box_h
    box_w = copybook_page.box_w
    h_interval = copybook_page.h_interval
    w_interval = copybook_page.w_interval
    # 按米字格对角线长度得到DBSCAN的eps
    eps = round(
        euclidean_distance((0, 0), (box_h + h_interval, box_w + w_interval)) * eps_ratio
    )
    stroke_clusters = DBSCAN(eps=eps, min_samples=1).fit_predict(stroke_centers)
    n_char = len(set(list(stroke_clusters)))
    return stroke_clusters, n_char


if __name__ == '__main__':
    import asyncio

    loop = asyncio.get_event_loop()

    resource_db = ResourceDataBase()

    msg = loop.run_until_complete(resource_db.get_std_writing('欢'))
    print(msg)



