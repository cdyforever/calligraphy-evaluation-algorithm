import numpy as np
from calligraphy_evaluation.functions.algorithm import MatchStroke
from calligraphy_evaluation.config import MODEL_DIR
from calligraphy_evaluation.functions.label import INVALID_TYPE
from calligraphy_evaluation.functions.preprocess import WritingData
from .match_tracks import MatchTracks
from .param import SAMPLE_OPP_MAX, SAMPLE_OPP_MIN


class StrokeRank:

    """
    根据匹配结果进行笔划排序
    """
    def __init__(self, model_dir=MODEL_DIR):
        self.matcher = MatchStroke(model_dir=model_dir)
        return
    
    def _get_stroke_opp(self, user_track, std_track):
        """ 计算与标准字的采样标准差，确定笔划的方向 """
        std_len = len(std_track)
        user_len = len(user_track)
        sample_num = min(max(std_len, SAMPLE_OPP_MIN), SAMPLE_OPP_MAX)
        user_sample_hinge = 1.0 * user_len / sample_num
        std_sample_hinge = 1.0 * std_len / sample_num
        std_track_sample_ids = [int(std_sample_hinge * i) for i in range(sample_num)]
        user_track_sample_ids = [int(user_sample_hinge * i) for i in range(sample_num)]
        std_track_sample = [std_track[idx] for idx in std_track_sample_ids]
        user_track_sample = [user_track[idx] for idx in user_track_sample_ids]
        track_diff = np.array(std_track_sample) - np.array(user_track_sample)
        track_diff_opp = np.array(std_track_sample) - np.array(user_track_sample)[::-1]
        std_forward = np.std(track_diff)
        std_backward = np.std(track_diff_opp)
        opp = True if std_backward < std_forward else False
        return opp

    def stroke_rank(self, user_strokes, std_wd, match_result):
        """ 笔划排序并确定每个笔划的方向 """
        user_length = len(user_strokes)
        std_length = len(std_wd.strokes)
        final_strokes = []
        for std_idx, user_idx in match_result:
            if user_idx > user_length - 1:
                continue
            user_stroke = user_strokes[user_idx]
            if std_idx > std_length - 1:
                final_strokes.append(user_stroke)
                continue
            std_track = std_wd.strokes[std_idx].track
            user_track = user_stroke[:, :2]
            opp = self._get_stroke_opp(user_track, std_track)
            if opp:
                user_stroke = user_stroke[::-1]
            final_strokes.append(user_stroke)
        return final_strokes
    
    def score_refrain(self, user_strokes, user_masks, user_scores, std_length):
        user_length = len(user_masks)
        if user_length <= std_length:
            return user_strokes, user_masks
        user_valid_length = len([item for item in user_scores if item > 0.5])
        save_length = max(user_valid_length, std_length)
        save_user_strokes = [user_strokes[idx] for idx in range(save_length)]
        save_user_masks = [user_masks[idx] for idx in range(save_length)]
        return save_user_strokes, save_user_masks

    def __call__(self, user_strokes, user_masks, user_scores, std_wd):
        std_length = len(std_wd.strokes)
        user_strokes, user_masks = self.score_refrain(user_strokes, user_masks, user_scores, std_length)
        
        user_wd = WritingData(user_strokes, optim=False)
        user_length = len(user_wd.strokes)
        self.matchtrack = MatchTracks(user_wd, std_wd)
        match_result = self.matcher(user_wd, std_wd)
        print("user - std is ", user_length - std_length)
        if std_length < user_length and std_length > user_length - 3:
            user_strokes = self.matchtrack.more_process(user_wd, std_wd, user_strokes, user_masks, match_result, strict=True)
        if std_length > user_length and std_length < user_length + 3:
            lack_time = std_length - user_length
            for i in range(lack_time):
                user_strokes = self.matchtrack.lack_process(user_wd, std_wd, user_strokes, match_result)
                user_wd = WritingData(user_strokes, optim=False)
                self.matchtrack = MatchTracks(user_wd, std_wd)
                match_result = self.matcher(user_wd, std_wd)
        # 再次匹配
        user_wd = WritingData(user_strokes, optim=False)
        match_result = self.matcher(user_wd, std_wd)
        final_strokes = self.stroke_rank(user_strokes, std_wd, match_result)
        final_user_wd = WritingData(final_strokes, optim=False)
        return final_user_wd
    
    def redo(self, user_strokes, user_masks, std_wd):
        user_wd = WritingData(user_strokes, optim=False)
        std_length = len(std_wd.strokes)
        user_length = len(user_wd.strokes)
        self.matchtrack = MatchTracks(user_wd, std_wd)
        match_result = self.matcher(user_wd, std_wd)
        if std_length < user_length:
            user_strokes = self.matchtrack.more_process(user_wd, std_wd, user_strokes, user_masks, match_result, strict=False)
        if std_length > user_length:
            user_strokes = self.matchtrack.lack_process(user_wd, std_wd, user_strokes, match_result)
        # 再次匹配
        user_wd = WritingData(user_strokes, optim=False)
        match_result = self.matcher(user_wd, std_wd)
        final_strokes = self.stroke_rank(user_strokes, std_wd, match_result)
        final_user_wd = WritingData(final_strokes, optim=False)
        final_user_length = len(final_user_wd.strokes)
        if final_user_length != std_length:
            return final_user_wd, INVALID_TYPE["redo_invalid"]
        return final_user_wd, None
    