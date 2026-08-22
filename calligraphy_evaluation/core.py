""" 手写评测对外接口

    接口命名规范：由三部分组成<执行动作><目标内容><内容形式>



"""
from calligraphy_evaluation.config import MODEL_DIR
from calligraphy_evaluation.functions.algorithm import MatchStroke, IsInvalidWriting, ParseCopybookPhoto, StrokeExtract, \
    StrokeExtractWithPrior, ComputeTracesSimilarity
from calligraphy_evaluation.functions.preprocess.to_feat import ComputeEvalFeature
from calligraphy_evaluation.functions.preprocess.parser import ParseWriting, ParseSingleWriting, ParseCopybookWriting
from calligraphy_evaluation.functions.preprocess.utils import \
    nsd_to_dmnt, dmnt_to_nsd, sdk_data_to_dms, align_cchar_wd, DotMatNormTrack, img_np_to_img_b64, img_b64_to_img_np
from calligraphy_evaluation.functions.preprocess import EvalMeta, WritingData, StdCharWritingData, TEXT_PUNC, \
    PUNCTUATION
from calligraphy_evaluation.functions.eval import Evaluator, Commentator, Rater
from calligraphy_evaluation.functions.utils.drawer import TrackDrawer
from calligraphy_evaluation.functions import AlgorithmError, AlgorithmIgnoredTrackError, AlgorithmEmptyStdCharError, \
    AlgorithmEmptyStdTrackError, AlgorithmWrongCharIDError
from calligraphy_evaluation.functions.label import INVALID_TYPE

from collections.abc import Iterable
import aiohttp
import base64
import numpy as np
import cv2


module_writing_validator = IsInvalidWriting(model_dir=MODEL_DIR)
module_stroke_matcher = MatchStroke(model_dir=MODEL_DIR)
# module_stroke_extractor = StrokeExtract(model_dir=MODEL_DIR)
module_stroke_extractor = StrokeExtractWithPrior(model_dir=MODEL_DIR)

parser_writing = ParseWriting()
parser_single_norm_writing = ParseSingleWriting()
parser_copybook_writing = ParseCopybookWriting()


def is_scrawl(char_id):
    return char_id.startswith('#') or (char_id in PUNCTUATION) or char_id.startswith(TEXT_PUNC)


def is_pinyin(char_id):
    return char_id.startswith('@')


def is_cchar(char_id):
    return (len(char_id) == 1 and '\u4e00' <= char_id <= '\u9fff') or char_id.startswith('_')


def _get_stroke_arrays(wd, dp=4):
    """ 获取笔画轨迹列表，
        此处将保存numpy的list转化为嵌套list，并简化小数点位数用于存储
    """
    stroke_arrays = wd.stroke_arrays
    if stroke_arrays:
        return [[[round(v, dp) for v in array] for array in arrays.tolist()] for arrays in stroke_arrays]
    else:
        return None


# ---------- 轨迹评测 ---------- #
class _EvaluateCCharWriting(object):

    def __init__(self):
        self.is_invalid_writing = module_writing_validator
        self.match_strokes = module_stroke_matcher
        self.parser = ParseWriting()

        self.compute_features = ComputeEvalFeature()
        self.evaluator = Evaluator()
        self.commentator = Commentator()
        self.rater = Rater()
        self.drawer = TrackDrawer()

    def __call__(self, *args, **kwargs):
        pass

    def run(self, *args, **kwargs):
        pass

    def forward(self, user_wd: WritingData, std_wd: StdCharWritingData,
                images: bool = False, detail: bool = False, track: bool = False, 
                feat: bool = False, invalid_label = None):
        if user_wd is None:
            raise AlgorithmIgnoredTrackError("无效的书写轨迹!")
        elif std_wd is None:
            raise AlgorithmEmptyStdCharError("标准字未入库!")
        # 默认为 None, 这里标记一下
        # print("input invalid label ", invalid_label)
        if invalid_label == None:
            invalid_label = self.is_invalid_writing(user_wd, std_wd)
        if invalid_label == INVALID_TYPE['none']:
            user_feat, std_feat, meta, aligned_user_feat, aligned_user_wd = self._to_features(user_wd, std_wd)
            evaluation = self.evaluator(user_feat, std_feat, meta, aligned_user_feat)
            scores, score_details = self.rater(evaluation, meta)
            ensemble_text, structure_text, strokes_text, order_text, stroke_num_text = self.commentator(evaluation, user_feat)
            result = {
                'labels': evaluation.visit_labels,
                'metric': evaluation.visit_metric,
                'meta': meta(),
                'score': scores,
                'num_star': self.rater.score_to_rank(scores['total']),
                'comment': {'ensemble': ensemble_text,
                            'structure': structure_text,
                            'stroke': strokes_text,
                            'order': order_text,
                            'stroke_num': stroke_num_text,
                            'validity': [self.commentator.suggest_validity(invalid_label, std_wd.name)]},
                'app_labels': {'invalid': invalid_label, 'stroke_order': evaluation.order['labels']['order_label'] is False},
                'details': score_details if detail else None,
                'feat': {'user': user_feat(),
                         'aligned_user': aligned_user_feat(),
                         'std': std_feat()} if feat else None,
                'track': _get_stroke_arrays(user_wd) if track else None,
                'img_b64': self._get_img_b64(user_wd) if images else None,
            }
        else:
            match_dict = None
            if invalid_label == INVALID_TYPE['more_strokes'] or \
                    invalid_label == INVALID_TYPE['less_strokes']:
                match_result = self.match_strokes(user_wd=user_wd, std_wd=std_wd)
                match_dict = self.match_strokes.analyze_match_result(match_result=match_result,
                                                                     user_wd=user_wd, std_wd=std_wd)
            # TODO: 过滤掉多余笔画后，再做评测？
            result = {
                'labels': None,
                'metric': None,
                'meta': None,
                'score': None,
                'num_star': None,
                'comment': {'ensemble': None,
                            'structure': None,
                            'stroke': None,
                            'order': None,
                            'stroke_num': None,
                            'validity': None if invalid_label == INVALID_TYPE['std_lib'] else [
                                self.commentator.suggest_validity(invalid_label, std_wd.name, match_dict)]
                            },
                'app_labels': {'invalid': invalid_label, 'stroke_order': False},
                'details': None,
                'feat': None,
                'track': _get_stroke_arrays(user_wd) if track else None,
                'img_b64': self._get_img_b64(user_wd) if images else None
            }
        result['eval_type'] = 'char'
        # TODO: 遍历labels，找到不可json序列化的字段
        result = eval(str(result))
        return result

    def _to_features(self, user_wd, std_wd):
        match_result = self.match_strokes(user_wd=user_wd, std_wd=std_wd)
        std_seq, user_seq = list(zip(*match_result))
        meta = self._get_eval_meta(std_wd)
        std_feat = std_wd.feature
        # 计算笔画特征时，按笔顺匹配结果将user笔画与std配对，结果以std顺序排列
        user_feat = self.compute_features(user_wd, components=meta.components, stro_seq=user_seq)
        aligned_user_wd = align_cchar_wd(user_wd,
                                         centroid_src=user_feat.cchar_feat.centroid,
                                         rect_src=user_feat.cchar_feat.rect,
                                         centroid_tar=std_feat.cchar_feat.centroid,
                                         rect_tar=std_feat.cchar_feat.rect)
        aligned_user_feat = self.compute_features(aligned_user_wd, meta.components, user_seq)
        return user_feat, std_feat, meta, aligned_user_feat, aligned_user_wd

    @staticmethod
    def _get_eval_meta(std_wd):
        eval_meta = EvalMeta(
            cchar_name=std_wd.name,
            comps_name=std_wd.components_name,
            strokes_name=std_wd.strokes_name,
            structure_name=std_wd.structure_name,
            components=std_wd.components)
        return eval_meta

    def get_features(self, dmnt: DotMatNormTrack, components: list, optim=False) -> (dict, list):
        """ 计算特征 """
        # TODO: 入参形式统一成nsd
        cchar_wd = self.parser.norm_arrays_to_cchar_wd(dmnt.arrays, optim=optim)
        feat = self.compute_features(cchar_wd, components)
        stroke_arrays_optim = [stroke.array.tolist() for stroke in cchar_wd.strokes]
        res = {
            'stroke_corner': [f.corners for f in feat.strokes_feat],  # 笔画拐点
            'stroke_vertex': [f.vertices for f in feat.strokes_feat],  # 笔画拐点坐标
            'stroke_len': [f.length for f in feat.strokes_feat],  # 笔画长度
            'stroke_focus': [f.focus for f in feat.strokes_feat],  # 笔画重心
            'seg_curvature': [[curv for curv in f.curvature] for f in feat.strokes_feat],  # 笔段弯曲度
            'seg_ratios': [f.ratios for f in feat.strokes_feat],  # 笔段长度比例
            'seg_radians': [f.radians for f in feat.strokes_feat],  # 笔段角度（弧度值）
            'component_rect': [f.rect for f in feat.components_feat],  # 部件外接矩形
            'component_focus': [f.focus for f in feat.components_feat],  # 部件重心
            'component_centroid': [f.centroid for f in feat.components_feat],  # 部件中心
            'component_convexhull': [f.convexhull for f in feat.components_feat],  # 部件凸包
            'char_rect': feat.cchar_feat.rect,  # 整字外接矩形
            'char_focus': feat.cchar_feat.focus,  # 整字重心
            'char_centroid': feat.cchar_feat.centroid,  # 整字中心
            'char_convexhull': feat.cchar_feat.convexhull  # 汉字凸包
        }
        return res, stroke_arrays_optim

    async def get_wd_meta(self, wd, char_id):
        """ 用于将书写记录轨迹转换为coco_format数据 """
        std_wd = await self.parser.get_writing_template(char_id)
        if std_wd is None:
            raise AlgorithmEmptyStdCharError("The Char ID: %s has not been supported yet" % char_id)
        match_result = self.match_strokes(user_wd=wd, std_wd=std_wd)
        meta = self._get_eval_meta(std_wd)
        _, stroke_seq = list(zip(*match_result))
        return stroke_seq, meta, std_wd

    @staticmethod
    def _get_img_b64(user_wd):
        img_np = np.asarray(user_wd.img)
        return img_np_to_img_b64(img_np)


class EvaluateCopybookCCharsWriting(_EvaluateCCharWriting):

    def __init__(self):
        super().__init__()
        self.parser = parser_copybook_writing

    async def __call__(self, app_data):
        """ 字帖整页评测算法调用入口
            输入：
                app_data: SDK点阵轨迹数据
            返回：
                results: 结果列表，其中每一项为字典类型，key包括：
                    pos: 结果所在字帖行列
                    data: 算法评测结果数据
                    score: 算法评分
                    comment: 算法评语
                    url: 资源上传地址
        """
        results = [result for result in await self.run(app_data)]
        return results

    async def run(self, app_data,
                  images: bool = False, detail: bool = False, track: bool = False,
                  spec_pos: tuple = None):
        """ 评测运行接口
            输入：
                app_data: 轨迹json，包含轨迹，点阵码id
                visualize: 是否可视化
                images: 是否上传图片资源
                detail: 是否包含评分细节
                track: 是否返回单字轨迹
                spec_pos: 指定方格，元组或元组列表
        """
        groups, page_id = await self._parse_copybook_data(app_data)
        results = []
        if spec_pos is None:
            for pos, user_wd, std_wd, char_id, write_type in groups:
                if user_wd is None:
                    pass
                else:
                    result = self.forward(user_wd, std_wd, images, detail, track)
                    result['page_id'] = page_id
                    result['pos'] = pos
                    result['char_id'] = char_id
                    result['write_type'] = write_type
                    results.append(result)
        else:
            if not isinstance(spec_pos[0], tuple):
                if isinstance(spec_pos[0], Iterable):
                    spec_pos = [tuple(p) for p in spec_pos]
                else:
                    spec_pos = [tuple(spec_pos)]
            for pos, user_wd, std_wd, char_id, write_type in groups:
                if pos in spec_pos:
                    if user_wd is None:
                        pass
                    else:
                        result = self.forward(user_wd, std_wd, images, detail, track)
                        result['page_id'] = page_id
                        result['pos'] = pos
                        result['char_id'] = char_id
                        result['write_type'] = write_type
                        results.append(result)
        return results

    async def _parse_copybook_data(self, app_data):
        """ 解析字帖/汉字书写轨迹
            输入：
                app_data: 客户端传入的原生数据
            返回：
                groups: 由“用户字，行列，模板字”组成的列表，列表每一项为算法的一组完整输入
        """
        copybook_dms = sdk_data_to_dms(app_data)
        user_cchars_pos, user_cchars_wd, std_cchars_wd, cchar_id, write_types = await self.parser(copybook_dms)
        groups = list(zip(user_cchars_pos, user_cchars_wd, std_cchars_wd, cchar_id, write_types))
        return groups, copybook_dms.page_id


class EvaluateSingleCCharWriting(_EvaluateCCharWriting):

    def __init__(self):
        super().__init__()
        self.parser = parser_single_norm_writing

    async def __call__(self, norm_stroke_dicts, char_id=None, page_id=None, pos=None, write_type=None):
        """ 单字评测算法调用入口
            输入：
                norm_stroke_dicts: 归一化坐标的SDK轨迹数据（方格左上角为原点偏移后）
                char_id: 字id
                page_id: 字帖页id
                pos: 格子所在位置(col, row)
            返回：
                pos: 结果所在字帖行列
                data: 算法评测结果数据
                score: 算法评分
                comment: 算法评语
                url: 资源上传地址
        """
        return await self.run(norm_stroke_dicts, char_id, page_id, pos, write_type)

    async def run(self, norm_stroke_dicts, char_id=None, page_id=None, pos=None, write_type=None,
                  images: bool = False, detail: bool = False, track: bool = False):
        """ 评测运行接口
            输入：
                norm_stroke_dicts: 归一化坐标的SDK轨迹数据（方格左上角为原点偏移后）
                char_id: 字id
                page_id: 字帖页id
                pos: 格子所在位置(col, row)
                write_type: 书写类型，如果为空则查询copybook_page获取
                images: 返回图片np矩阵
                detail: 是否包含评分细节
                track: 是否返回轨迹
            返回：
                result: 略
        """
        dmnt = nsd_to_dmnt(norm_stroke_dicts)
        user_wd, std_wd, char_id, write_type = await self.parser(dmnt, char_id, page_id, pos, write_type)
        result = self.forward(user_wd, std_wd, images, detail, track)
        result['page_id'] = page_id
        result['pos'] = pos
        result['char_id'] = char_id
        result['write_type'] = write_type
        return result


class EvaluateSingleScrawlWriting(object):
    """ 评测非汉字轨迹，衡量几何相似度
        主要应用：控笔训练、拼音书写、符号书写
    """

    def __init__(self):
        self.parser = parser_single_norm_writing
        self.compute_traces_similarity = ComputeTracesSimilarity()

    async def __call__(self, norm_stroke_dicts, char_id=None, page_id=None, pos=None):
        """ 轨迹质量评测算法调用入口
            输入：
                norm_stroke_dicts: 归一化坐标的SDK轨迹数据（方格左上角为原点偏移后）
                char_id: 字id
                page_id: 字帖页id
                pos: 格子所在位置(col, row)
            返回：
                pos: 结果所在字帖行列
                score: 算法评分
                comment: 算法评语
        """
        return await self.run(norm_stroke_dicts, char_id, page_id, pos)

    async def run(self, norm_stroke_dicts, char_id=None, page_id=None, pos=None, write_type=None,
                  images: bool = False, track: bool = False):
        """ 评测运行接口
            输入：
                norm_stroke_dicts: 归一化坐标的SDK轨迹数据（方格左上角为原点偏移后）
                page_id: 字帖页id
                char_id: 字id
                pos: 格子所在位置(col, row)
                visualize: 是否可视化
                images: 是否上传图片资源
                detail: 是否包含评分细节
                track: 是否返回单字轨迹
        """
        dmnt = nsd_to_dmnt(norm_stroke_dicts)
        user_wd, std_wd, char_id, write_type = await self.parser(dmnt, char_id, page_id, pos, write_type)
        result = self.forward(user_wd, std_wd, images, track)
        result['page_id'] = page_id
        result['pos'] = pos
        result['char_id'] = char_id
        result['write_type'] = write_type
        return result

    def forward(self, user_wd: WritingData, std_wd: StdCharWritingData,
                images: bool = False, track: bool = False):
        if user_wd is None:
            raise AlgorithmIgnoredTrackError("Invalid track!")
        elif std_wd is None:
            raise AlgorithmEmptyStdTrackError("Could not find standard track!")
        result = self.compute_traces_similarity(user_wd.stacked_mat, std_wd.stacked_mat)
        result['track'] = _get_stroke_arrays(user_wd) if track else None
        result['img_b64'] = self._get_img_b64(user_wd) if images else None
        result['eval_type'] = 'track'
        # TODO: result['comment'] = text
        return result

    @staticmethod
    def _get_img_b64(user_wd):
        img_np = np.asarray(user_wd.img)
        return img_np_to_img_b64(img_np)


class EvaluateSingleMixedWriting(object):
    """ 评测汉字/非汉字轨迹，复合功能接口
        1. 根据char_id区分
        2. 或根据page_id和pos区分
    """

    def __init__(self):
        self.parser = parser_single_norm_writing
        self.eval_single_scrawl_writing = EvaluateSingleScrawlWriting()
        self.eval_single_cchar_writing = EvaluateSingleCCharWriting()

    async def __call__(self, norm_stroke_dicts, char_id=None, page_id=None, pos=None, write_type=None):
        """ 智能写字业务句子区域评测接口
            该接口用于兼顾句子中可能出现的“标点符号”评测（EvalTrackControl）
            输入：
                norm_stroke_dicts: 归一化坐标的SDK轨迹数据（方格左上角为原点偏移后）
                char_id: 字id
                page_id: 字帖页id
                pos: 格子所在位置(col, row)
            返回：
                result: 评测结果，见EvaluateSingleNormWriting/EvalTrackControl
        """
        return await self.run(norm_stroke_dicts, char_id, page_id, pos, write_type)

    async def run(self, norm_stroke_dicts, char_id=None, page_id=None, pos=None, write_type=None,
                  images: bool = False, detail: bool = False, track: bool = False):
        dmnt = nsd_to_dmnt(norm_stroke_dicts)
        user_wd, std_wd, char_id, write_type = await self.parser(dmnt, char_id, page_id, pos, write_type)
        result = self.forward(user_wd, std_wd, images, detail, track)
        result['char_id'] = char_id
        result['page_id'] = page_id
        result['pos'] = pos
        result['write_type'] = write_type
        return result

    def forward(self, user_wd: WritingData, std_wd: StdCharWritingData,
                images: bool = False, detail: bool = False, track: bool = False):
        char_id = std_wd.name
        if is_scrawl(char_id):
            result = self.eval_single_scrawl_writing.forward(
                user_wd=user_wd, std_wd=std_wd, images=images, track=track)
        elif is_cchar(char_id):
            result = self.eval_single_cchar_writing.forward(
                user_wd=user_wd, std_wd=std_wd, images=images, detail=detail, track=track)
        else:
            raise AlgorithmWrongCharIDError()
        return result


# ---------- 照片评测 ---------- #
class EvaluateSingleCCharPatch(_EvaluateCCharWriting):

    def __init__(self):
        super().__init__()
        self.extract_stroke = module_stroke_extractor

    async def __call__(self, img_base64, char_id=None, page_id=None, pos=None, write_type=None):
        """ 单字评测算法调用入口
            输入：
                norm_stroke_dicts: 归一化坐标的SDK轨迹数据（方格左上角为原点偏移后）
                char_id: 字id
                page_id: 字帖页id
                pos: 格子所在位置(col, row)
            返回：
                pos: 结果所在字帖行列
                data: 算法评测结果数据
                score: 算法评分
                comment: 算法评语
                url: 资源上传地址
        """
        return await self.run(img_base64, char_id, page_id, pos, write_type)

    async def run(self, img_base64, char_id, page_id=None, pos=None, write_type=None,
                  images: bool = False, detail: bool = False, track: bool = False):
        """ 1. 由于笔画提取需要标准字模板；因此此处调用forward而不是run，以避免重复读取模板
            2. 当前方法由消费者调用，返回通常无序；因此将page_id、pos、write_type做入参标记结果。
        """
        img_np = img_b64_to_img_np(img_base64)
        std_wd = await self.parser.get_writing_template(char_id)
        user_wd = self.extract_stroke(img_np, std_wd)
        try:
            result = {'has_char': True}
            result.update(self.forward(user_wd, std_wd, images=images, detail=detail, track=track))
        except AlgorithmError:
            result = {'has_char': False}
        result['char_id'] = char_id
        result['page_id'] = page_id
        result['pos'] = pos
        result['write_type'] = write_type
        return result
    
    async def redo(self, param_dicts):
        """ 1. 重新评价
        """
        artificial_select = param_dicts["artificial_select"]
        expected_score = param_dicts["expected_score"]
        img_base64 = param_dicts["img_base64"]
        char_id = param_dicts["char_id"]
        page_id = param_dicts["page_id"]
        pos = param_dicts["pos"]
        write_type = param_dicts["write_type"]
        images = param_dicts["images"]
        track = param_dicts["track"]
        img_src = img_b64_to_img_np(img_base64)
        std_wd = await self.parser.get_writing_template(char_id)
        user_wd, user_mat, invalid_type = self.extract_stroke.redo(img_src, std_wd)
        if artificial_select == 0:
            invalid_type = INVALID_TYPE['ocr']
        try:
            result = {'has_char': True}
            result.update(self.forward(user_wd, std_wd, images=images, detail=False, track=track, invalid_label=invalid_type))
        except AlgorithmError:
            result = {'has_char': False}
        result['char_id'] = char_id
        result['page_id'] = page_id
        result['pos'] = pos
        # 注意这里是覆盖 img_b64，用本类的方法
        result['img_b64'] = self._get_img_base64(user_mat)
        result['write_type'] = write_type
        return result
    
    def _get_img_base64(self, mat):
        """ mat为黑字白底单通道图片 """
        op_mat = 255 - mat
        img_mat = np.concatenate([mat[:, :, np.newaxis]] * 3 + [op_mat[:, :, np.newaxis]], axis=2)
        return img_np_to_img_b64(img_mat)


class EvaluateSinglePinyinPatch(object):

    def __init__(self):
        super().__init__()
        self.parser = parser_writing
        self.is_invalid_writing = module_writing_validator
        self.compute_traces_similarity = ComputeTracesSimilarity()

    async def __call__(self, img_base64, char_id, page_id=None, pos=None, write_type=None):
        return await self.run(img_base64, char_id, page_id, pos, write_type)

    async def run(self, img_base64, char_id, page_id=None, pos=None, write_type=None,
                  images: bool = False):
        user_mat = img_b64_to_img_np(img_base64)
        std_wd = await self.parser.get_writing_template(char_id)
        std_mat = std_wd.mat
        try:
            result = {'has_char': True}
            result.update(self.forward(user_mat, std_mat, images=images))
        except AlgorithmError:
            result = {'has_char': False}
        result['char_id'] = char_id
        result['page_id'] = page_id
        result['pos'] = pos
        result['write_type'] = write_type
        return result

    def forward(self, user_mat, std_mat, images: bool = False):
        user_mat = cv2.resize(user_mat, std_mat.shape)
        user_stacked_mat = user_mat[np.newaxis, :]
        std_stacked_mat = std_mat[np.newaxis, :]
        result = self.compute_traces_similarity(user_stacked_mat, std_stacked_mat)
        invalid_label = self.is_invalid_writing.pinyin_valid(user_mat, std_mat)
        result['app_labels'] = {'invalid': invalid_label}
        result['eval_type'] = 'pinyin' if images else None
        return result
    

class EvaluateSingleScrawlPatch(object):

    def __init__(self):
        super().__init__()
        self.parser = parser_writing
        self.compute_traces_similarity = ComputeTracesSimilarity()

    async def __call__(self, img_base64, char_id, page_id=None, pos=None, write_type=None):
        return await self.run(img_base64, char_id, page_id, pos, write_type)

    async def run(self, img_base64, char_id, page_id=None, pos=None, write_type=None,
                  images: bool = False):
        user_mat = img_b64_to_img_np(img_base64)
        std_wd = await self.parser.get_writing_template(char_id)
        if std_wd is None:
            raise AlgorithmEmptyStdTrackError("Could not find standard track!")
        std_mat = std_wd.mat
        result = self.forward(user_mat, std_mat)
        result['char_id'] = char_id
        result['page_id'] = page_id
        result['pos'] = pos
        result['write_type'] = write_type
        return result

    def forward(self, user_mat, std_mat):
        user_mat = cv2.resize(user_mat, std_mat.shape)
        user_stacked_mat = user_mat[np.newaxis, :]
        std_stacked_mat = std_mat[np.newaxis, :]
        result = self.compute_traces_similarity(user_stacked_mat, std_stacked_mat)
        result['app_labels'] = {'invalid': 0}
        result['eval_type'] = 'track'
        return result


class _CutCopybookPhoto(object):
    """ 字贴照片版面识别，裁切成若干写字格补丁图像
        注： 1.仅返回存在手写的补丁
            2.仅返回

    """

    def __init__(self):
        self.process_photo = ParseCopybookPhoto()

    async def cut_photo_b64(self, img_base64, page_id=None, start_row=None, num_row=None):
        img_np = img_b64_to_img_np(img_base64)
        if page_id:
            return await self._cut_photo_b64_no_qr(img_np, page_id, start_row, num_row)
        else:
            return await self._cut_photo_b64_w_qr(img_np)

    async def cut_photo_http(self, img_url, page_id=None, start_row=None, num_row=None):
        if page_id:
            return await self._cut_photo_http_no_qr(img_url, page_id, start_row, num_row)
        else:
            return await self._cut_photo_http_w_qr(img_url)

    async def _cut_photo_b64_w_qr(self, img_np):
        page_id, region_idx, srow, nrow, patches = await self.process_photo(img_np)
        if page_id:
            for patch in patches:
                patch['img_b64'] = img_np_to_img_b64(patch['img_np'])
                patch['img_src_b64'] = img_np_to_img_b64(patch['img_src'])
                patch.pop('img_np')
                patch.pop('img_src')
        return {'page_id': page_id, 'region_idx': region_idx, 'srow': srow, 'nrow': nrow, 'patches': patches}

    async def _cut_photo_http_w_qr(self, img_url):
        img_b64 = await self.download_photo_base64(img_url)
        img_np = img_b64_to_img_np(img_b64)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        return await self._cut_photo_b64_w_qr(img_np)

    async def _cut_photo_b64_no_qr(self, img_np, page_id, srow, nrow):
        page_id, region_idx, srow, nrow, patches = await self.process_photo(img_np, page_id, srow, nrow)
        for patch in patches:
            patch['img_b64'] = img_np_to_img_b64(patch['img_np'])
            patch['img_src_b64'] = img_np_to_img_b64(patch['img_src'])
            patch.pop('img_np')
            patch.pop('img_src')
        return {'page_id': page_id, 'region_idx': region_idx, 'srow': srow, 'nrow': nrow, 'patches': patches}

    async def _cut_photo_http_no_qr(self, img_url, page_id, srow, nrow):
        img_b64 = await self.download_photo_base64(img_url)
        img_np = img_b64_to_img_np(img_b64)
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        return await self._cut_photo_b64_no_qr(img_np, page_id, srow, nrow)

    @staticmethod
    async def download_photo_base64(url):
        async with aiohttp.ClientSession() as session:
            async with session.get(url) as response:
                img_bytes = await response.content.read()
                img_b64 = base64.b64encode(img_bytes).decode('utf-8')
                return img_b64


class EvalCopybookPagePhoto(_CutCopybookPhoto):
    """ 手写字贴拍照评测，支持：
        1.手写汉字评测
        2.手写拼音/英文评测
        3.控笔训练评测
    """

    def __init__(self):
        super().__init__()
        self.parser = parser_writing
        self.extract_stroke = module_stroke_extractor
        self.eval_single_cchar_patch = EvaluateSingleCCharPatch()
        self.eval_single_pinyin_patch = EvaluateSinglePinyinPatch()
        self.eval_single_scrawl_patch = EvaluateSingleScrawlPatch()

    async def __call__(self, img_base64, images: bool = False, detail: bool = False, track: bool = False):
        results = []
        patch_info = await self.cut_photo_b64(img_base64)
        page_id = patch_info['page_id']
        patches = patch_info['patches']
        if page_id:
            for i, patch in enumerate(patches):
                img_b64 = patch['img_b64']
                img_src_b64 = patch['img_src_b64']
                img_median = patch['img_median']
                char_id = patch['char_id']
                result = await self.run(
                    img_base64=img_b64, img_src_base64=img_src_b64, img_median=img_median, char_id=char_id, images=images, detail=detail, track=track)
                result['char_id'] = char_id
                result['page_id'] = patch['page_id']
                result['pos'] = patch['pos']
                result['write_type'] = patch['write_type']

                if result['has_char']:
                    results.append(result)
        return results

    async def run(self, img_base64, img_src_base64, img_median, char_id, page_id=None, pos=None, write_type=None,
                  images: bool = False, detail: bool = False, track: bool = False):
        """ 1. 由于笔画提取需要标准字模板；因此此处调用forward而不是run，以避免重复读取模板
            2. 当前方法由消费者调用，返回通常无序；因此将page_id、pos、write_type做入参标记结果

            如果char_id非汉字类，则detail、track参数不会起作用
        """
        user_mat = img_b64_to_img_np(img_base64)
        user_src = img_b64_to_img_np(img_src_base64)
        # TODO: topN再按业务，做筛选策略
        char_id = self.parser.char_ocr_model(user_mat, top=1)[0] if char_id is None else char_id
        std_wd = await self.parser.get_writing_template(char_id)
        if std_wd is not None:
            result = {'has_char': True}
            if is_cchar(char_id):
                user_wd = self.extract_stroke(user_mat, std_wd)
                if user_wd is None:
                    result = {'has_char': False}
                else:
                    invalid_label = self.eval_single_cchar_patch.is_invalid_writing(user_wd, std_wd)
                    if invalid_label != INVALID_TYPE['none']:
                        user_wd, user_mat = self.extract_stroke.second_extract(user_mat, user_src, img_median, std_wd)
                    if user_wd is not None:
                        result.update(
                            self.eval_single_cchar_patch.forward(user_wd, std_wd, images=images, detail=detail, track=track)
                        )
                    else:
                        result = {'has_char': False}
            elif is_scrawl(char_id):
                std_mat = std_wd.mat
                result.update(
                    self.eval_single_scrawl_patch.forward(user_mat, std_mat)
                )
            elif is_pinyin(char_id):
                std_mat = std_wd.mat
                result.update(
                    self.eval_single_pinyin_patch.forward(user_mat, std_mat, images=images)
                )
            else:
                raise AlgorithmWrongCharIDError()
        else:
            result = {'has_char': False}
        result['char_id'] = char_id
        result['page_id'] = page_id
        result['img_b64'] = self._get_img_b64(user_mat)
        result['pos'] = pos
        result['write_type'] = write_type
        return result
    
    @staticmethod
    def _get_img_b64(mat):
        """ mat为黑字白底单通道图片 """
        op_mat = 255 - mat
        img_mat = np.concatenate([mat[:, :, np.newaxis]] * 3 + [op_mat[:, :, np.newaxis]], axis=2)
        return img_np_to_img_b64(img_mat)


if __name__ == '__main__':
    from io import BytesIO
    # import base64
    # import cv2
    from PIL import Image
    import asyncio
    import time
    import profile

    # stroke_arr = [[[0.1764, 0.5844, 0.7011, 0.0], [0.1806, 0.5871, 0.7461, 0.0], [0.1838, 0.5895, 0.7884, 0.0], [0.1861, 0.5917, 0.828, 0.0], [0.1867, 0.5943, 0.8658, 0.0], [0.1883, 0.595, 0.9009, 0.0], [0.1889, 0.5965, 0.9296, 0.0], [0.1916, 0.599, 0.9513, 0.0], [0.1943, 0.6028, 0.9699, 0.0], [0.1972, 0.6061, 0.9847, 0.0], [0.2002, 0.6066, 0.9945, 0.0], [0.2043, 0.6031, 0.9994, 0.0], [0.2094, 0.5971, 1.0021, 0.0], [0.2175, 0.5914, 1.0, 0.0], [0.227, 0.5852, 1.0, 0.0], [0.2381, 0.5778, 1.0, 0.0], [0.2495, 0.569, 1.0, 0.0], [0.2616, 0.5605, 1.0009, 0.0], [0.2746, 0.5514, 1.0013, 0.0], [0.2879, 0.544, 0.9974, 0.0], [0.3018, 0.5351, 0.9909, 0.0], [0.3135, 0.5266, 0.9769, 0.0], [0.3212, 0.5195, 0.9537, 0.0], [0.3258, 0.5153, 0.9232, 0.0], [0.3284, 0.5124, 0.8876, 0.0], [0.3306, 0.5114, 0.8492, 0.0], [0.335, 0.5087, 0.8127, 0.0], [0.3401, 0.5049, 0.7741, 0.0], [0.346, 0.5001, 0.7342, 0.0], [0.3529, 0.4945, 0.6931, 0.0]], [[0.3757, 0.5802, 0.792, 0.0], [0.3746, 0.5791, 0.8312, 0.0], [0.3742, 0.5787, 0.8675, 0.0], [0.3745, 0.579, 0.901, 0.0], [0.3747, 0.5793, 0.9356, 0.0], [0.3766, 0.5817, 0.9599, 0.0], [0.3799, 0.5863, 0.9779, 0.0], [0.385, 0.5893, 0.988, 0.0], [0.3934, 0.5879, 0.9886, 0.0], [0.4048, 0.5806, 0.9888, 0.0], [0.4202, 0.5687, 0.9836, 0.0], [0.438, 0.5563, 0.9774, 0.0], [0.4533, 0.5469, 0.9694, 0.0], [0.4637, 0.5403, 0.9529, 0.0], [0.4697, 0.5363, 0.9234, 0.0], [0.4716, 0.5341, 0.8832, 0.0], [0.4746, 0.5314, 0.8404, 0.0], [0.4789, 0.5281, 0.8067, 0.0], [0.4871, 0.5226, 0.7757, 0.0], [0.4976, 0.5154, 0.7466, 0.0], [0.5086, 0.5071, 0.7182, 0.0], [0.5167, 0.5, 0.6855, 0.0], [0.5224, 0.4952, 0.6533, 0.0], [0.5238, 0.4933, 0.6201, 0.0], [0.5248, 0.4922, 0.5841, 0.0], [0.5252, 0.4919, 0.5471, 0.0], [0.526, 0.4911, 0.5109, 0.0], [0.5268, 0.4903, 0.4746, 0.0], [0.5276, 0.4894, 0.4383, 0.0], [0.5284, 0.4886, 0.402, 0.0]], [[0.5342, 0.6143, 0.7913, 0.0], [0.5337, 0.6132, 0.8363, 0.0], [0.5341, 0.6128, 0.8772, 0.0], [0.5354, 0.6131, 0.914, 0.0], [0.5376, 0.6134, 0.9516, 0.0], [0.5411, 0.6153, 0.9763, 0.0], [0.5463, 0.6201, 0.9907, 0.0], [0.5492, 0.6245, 0.9957, 0.0], [0.5549, 0.6277, 0.9978, 0.0], [0.5628, 0.6274, 0.9985, 0.0], [0.5712, 0.6242, 1.0012, 0.0], [0.5812, 0.6196, 1.0, 0.0], [0.5958, 0.6139, 1.0, 0.0], [0.6101, 0.6061, 1.0, 0.0], [0.6261, 0.5985, 1.0, 0.0], [0.642, 0.5912, 1.0, 0.0], [0.6534, 0.5852, 1.0, 0.0], [0.6653, 0.5798, 1.0, 0.0], [0.6799, 0.5722, 1.0, 0.0], [0.6951, 0.5622, 1.0, 0.0], [0.7097, 0.5514, 1.0, 0.0], [0.7227, 0.5414, 1.0, 0.0], [0.7332, 0.5341, 1.0002, 0.0], [0.7445, 0.528, 1.0001, 0.0], [0.7541, 0.5222, 0.9997, 0.0], [0.7645, 0.5139, 0.9986, 0.0], [0.7762, 0.5049, 0.9968, 0.0], [0.788, 0.4961, 0.9915, 0.0], [0.7994, 0.4882, 0.9798, 0.0], [0.8078, 0.4822, 0.9587, 0.0], [0.8118, 0.4785, 0.929, 0.0], [0.8141, 0.4756, 0.8931, 0.0], [0.8148, 0.4744, 0.8554, 0.0], [0.8168, 0.4732, 0.8184, 0.0], [0.8213, 0.4704, 0.7818, 0.0], [0.8276, 0.4659, 0.7437, 0.0], [0.8346, 0.4605, 0.7053, 0.0], [0.8409, 0.4551, 0.6673, 0.0], [0.8456, 0.4506, 0.631, 0.0], [0.8492, 0.4467, 0.5958, 0.0], [0.8515, 0.4433, 0.5618, 0.0]]]
    # components = [[0, 1, 2]]
    # esnw = EvaluateSingleNormWriting()
    #
    # dmnt = DotMatNormTrack(stroke_arr)
    # res = esnw.get_features(dmnt, components=components)
    # print(res)

    # def img_np_to_img_b64(img_np):
    #     img = Image.fromarray(img_np).convert('RGB')
    #     buffer = BytesIO()
    #     img.save(buffer, format='jpeg')
    #     data = buffer.getvalue()
    #     img_base64 = base64.b64encode(data).decode('utf-8')
    #     return img_base64

    ecpw = EvalCopybookPagePhoto()
    loop = asyncio.get_event_loop()
    image = Image.open(r'G:\pycharm_work\imgs\38-lostchar.jpg')
    img_np = np.array(image)
    img_b64 = img_np_to_img_b64(img_np)

    res = loop.run_until_complete(ecpw(img_b64, track=True, images=True))
    print(res)

    # qr_img = Image.open('test_qr.jpg')
    # qr_img_np = np.array(qr_img)
    # # # qr_img_b64 = img_np_to_img_b64(qr_img_np)
    # page_id, srow, nrow = ecpw.process_photo.decode_qr_code(qr_img_np)
    # st = time.time()
    # page_id, srow, nrow, patches = loop.run_until_complete(ecpw.photo_processor(img_np, page_id, srow, nrow))
    # print(len(patches))
    # print(time.time() - st)

