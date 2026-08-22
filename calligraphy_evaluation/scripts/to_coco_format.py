""" 将用户书写记录导出为coco format
    用于笔画分割模型训练

    作者：陈禹
    日期：01/02/2023
"""
from calligraphy_evaluation.functions.preprocess import WritingData, DotMatNormTrack
from calligraphy_evaluation import EvaluateSingleNormWriting
from calligraphy_evaluation.functions.preprocess.utils import dmnt_to_nsd, nsd_to_dmnt

import os
import json
import numpy as np
from PIL import Image
import cv2
import shutil
import asyncio
from pycocotools import mask as coco_mask
import random
from collections import defaultdict


DATA_INFO = {
    'description': 'Handwritten ChineseStroke Dataset of Intelligent-writing-background',
    'url': None,
    'version': '1.0',
    'year': 2023,
    'contributor': 'Chen Yu',
    'date_created': '2023/01/01',
}

CATEGORY = [{'supercategory': 'zhebi', 'id': 1, 'name': 'wangou'}, {'supercategory': 'pingbi', 'id': 2, 'name': 'na'},
            {'supercategory': 'pingbi', 'id': 3, 'name': 'ti'}, {'supercategory': 'pingbi', 'id': 4, 'name': 'pie'},
            {'supercategory': 'zhebi', 'id': 5, 'name': 'piezhe'}, {'supercategory': 'zhebi', 'id': 6, 'name': 'piedian'},
            {'supercategory': 'zhebi', 'id': 7, 'name': 'xiegouhuowogou'}, {'supercategory': 'pingbi', 'id': 8, 'name': 'heng'},
            {'supercategory': 'zhebi', 'id': 9, 'name': 'hengzhe'}, {'supercategory': 'zhebi', 'id': 10, 'name': 'hengzhezhehuohengzhewan'},
            {'supercategory': 'zhebi', 'id': 11, 'name': 'hengzhezhezhe'}, {'supercategory': 'zhebi', 'id': 12, 'name': 'hengzhezhezhegouhuohengpiewangou'},
            {'supercategory': 'zhebi', 'id': 13, 'name': 'hengzhezhepie'}, {'supercategory': 'zhebi', 'id': 14, 'name': 'hengzheti'},
            {'supercategory': 'zhebi', 'id': 15, 'name': 'hengzhegou'}, {'supercategory': 'zhebi', 'id': 16, 'name': 'hengpiehuohenggou'},
            {'supercategory': 'zhebi', 'id': 17, 'name': 'hengxiegou'}, {'supercategory': 'pingbi', 'id': 18, 'name': 'dian'},
            {'supercategory': 'pingbi', 'id': 19, 'name': 'shu'}, {'supercategory': 'zhebi', 'id': 20, 'name': 'shuwan'},
            {'supercategory': 'zhebi', 'id': 21, 'name': 'shuwangou'}, {'supercategory': 'zhebi', 'id': 22, 'name': 'shuzhezhegou'},
            {'supercategory': 'zhebi', 'id': 23, 'name': 'shuzhepiehuoshuzhezhe'}, {'supercategory': 'zhebi', 'id': 24, 'name': 'shuti'},
            {'supercategory': 'pingbi', 'id': 25, 'name': 'shugou'}]

CATEGORY_INDEX = {item['name']: item['id'] for item in CATEGORY}

CATEGORY_ZH2PINYIN = {
    '横': 'heng', '横斜钩': 'hengxiegou', '横撇': 'hengpiehuohenggou', '横钩': 'hengpiehuohenggou',
    '横折': 'hengzhe', '横折提': 'hengzheti', '横折弯': 'hengzhezhehuohengzhewan', '横折折': 'hengzhezhehuohengzhewan',
    '横折钩': 'hengzhegou', '横折折折': 'hengzhezhezhe', '横折折撇': 'hengzhezhepie',
    '横折折折钩': 'hengzhezhezhegouhuohengpiewangou', '横折弯钩': 'hengzhezhezhegouhuohengpiewangou',
    '横撇弯钩': 'hengzhezhezhegouhuohengpiewangou', '竖': 'shu', '竖提': 'shuti', '竖折': 'shuwan', '竖钩': 'shugou',
    '竖弯': 'shuwan', '竖弯钩': 'shuwangou', '竖折折': 'shuzhepiehuoshuzhezhe', '竖折撇': 'shuzhepiehuoshuzhezhe',
    '竖折折钩': 'shuzhezhegou', '撇': 'pie', '撇折': 'piezhe', '撇点': 'piedian', '卧钩': 'xiegouhuowogou',
    '斜钩': 'xiegouhuowogou', '弯钩': 'wangou', '提': 'ti', '点': 'dian', '捺': 'na',
}


class WD2COCOFormat(object):

    def __init__(self, loop=None, title='HandwrittenData'):
        self.title = title
        self.eval_single_norm_writing = EvaluateSingleNormWriting()

        self.loop = asyncio.get_event_loop() if loop is None else loop

        self.img_id = 1
        self.ann_id = 1

    def __call__(self, data: list, save_dir='./data_saved'):
        self.save_dir = save_dir
        self.img_save_dir = os.path.join(save_dir, 'image')
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.img_save_dir, exist_ok=True)

        result = {
            'info': DATA_INFO,
            'categories': CATEGORY,
            'images': [],
            'annotations': []
        }
        for record_id, char_id, wd in tqdm(data):
            image_info, annotations = self.to_coco_format(wd, char_id, record_id)
            result['images'].append(image_info)
            result['annotations'].extend(annotations)
        with open(os.path.join(self.save_dir, 'annotations.json'), 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)

    def to_coco_format(self, wd: WritingData, char_id, record_id):
        annotations = self._get_annotations_from_wd(wd, char_id)
        image_info = self._get_image_from_wd(wd, record_id)
        return image_info, annotations

    def _get_image_from_wd(self, wd: WritingData, record_id):
        file_name = self.title + '_%s_%d.jpg' % (record_id, self.img_id)
        image_np = wd.mat
        x, y, w, h = cv2.boundingRect(image_np)
        image_np = 255 - image_np[y: y + h, x: x + w]
        image = Image.fromarray(image_np).convert('L')
        image.save(os.path.join(self.img_save_dir, file_name))
        w, h = image.size
        image_info = {
            'file_name': file_name,
            'coco_url': '',
            'height': h,
            'width': w,
            'id': self.img_id
        }
        self.img_id += 1
        return image_info

    def _get_annotations_from_wd(self, wd: WritingData, char_id):
        image_np = wd.mat
        x, y, w, h = cv2.boundingRect(image_np)
        stroke_seq, meta, _ = self.loop.run_until_complete(
            self.eval_single_norm_writing.get_wd_meta(wd, char_id))

        annotations = []
        for stroke_idx in stroke_seq:
            stroke = wd.strokes[stroke_idx]
            stroke_name = meta.strokes_name[stroke_idx]
            image_np = stroke.mat
            image_np = image_np[y: y + h, x: x + w]
            bbox = cv2.boundingRect(image_np)
            segmentations = image_np2segmentations(image_np)
            segmentation, mask, area = find_largest_segmentation(h, w, segmentations)

            category_id = self._encode_zh_label(stroke_name)
            annotation = {
                'segmentation': segmentation,
                'bbox': bbox,
                'category_id': category_id,
                'iscrowd': 0,
                'area': area,
                'image_id': self.img_id,
                'id': self.ann_id,
            }
            annotations.append(annotation)
            self.ann_id += 1
        return annotations

    @staticmethod
    def _encode_zh_label(zh_label):
        return CATEGORY_INDEX[CATEGORY_ZH2PINYIN[zh_label]]


class MixCOCOData(object):

    def __init__(self):
        self.img_id = 1
        self.ann_id = 1
        self.targets = ['train', 'val', 'test']

    def __call__(self, dir_list, save_dir='./data_saved/mixed'):
        mix_results = {t: {'images': [], 'annotations': []} for t in self.targets}
        for data_dir in dir_list:
            results = self.parse(data_dir)
            for target in self.targets:
                mix_results[target]['annotations'].extend(results[target]['annotations'])
                mix_results[target]['images'].extend(results[target]['images'])
                mix_results[target]['info'] = DATA_INFO
                mix_results[target]['categories'] = CATEGORY
                imgs_dir = os.path.join(save_dir, target)
                os.makedirs(imgs_dir, exist_ok=True)
                src_imgs_dir = os.path.join(data_dir, target)
                for file in os.listdir(src_imgs_dir):
                    if file.endswith('.jpg') or file.endswith('png'):
                        shutil.copy(os.path.join(src_imgs_dir, file),
                                    os.path.join(imgs_dir, file))
        anns_dir = os.path.join(save_dir, 'annotations')
        os.makedirs(anns_dir, exist_ok=True)
        for target in self.targets:
            with open(os.path.join(anns_dir, target + '.json'), 'w', encoding='utf-8') as f:
                json.dump(mix_results[target], f, ensure_ascii=False)

    def parse(self, data_dir):
        results = {t: {'images': [], 'annotations': []} for t in self.targets}
        for target in self.targets:
            ann_path = os.path.join(data_dir, 'annotations', target + '.json')
            anns_info, imgs_info, img_id2anns = self.parse_ann_json(ann_path)
            for img_info in imgs_info:
                old_img_id = img_info['id']
                new_ann_info = self.recount_ann_id(old_img_id, img_id2anns)
                new_img_info = self.recount_img_id(img_info)
                results[target]['annotations'].extend(new_ann_info)
                results[target]['images'].append(new_img_info)
        return results

    def parse_ann_json(self, ann_path):
        with open(ann_path, 'r') as f:
            data = json.load(f)
        anns_info = data['annotations']
        imgs_info = data['images']
        img_id2anns = defaultdict(list)
        for ann in anns_info:
            img_id2anns[ann['image_id']].append(ann)
        return anns_info, imgs_info, img_id2anns

    def recount_img_id(self, img_info):
        img_info['id'] = self.img_id
        self.img_id += 1
        return img_info

    def recount_ann_id(self, old_img_id, img_id2anns):
        anns = img_id2anns[old_img_id]
        new_anns = []
        for ann in anns:
            ann['id'] = self.ann_id
            ann['image_id'] = self.img_id
            new_anns.append(ann)
            self.ann_id += 1
        return new_anns


def image_np2segmentations(image_np):
    contours, hierarchy = cv2.findContours((image_np).astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    segmentations = []
    for contour in contours:
        contour_list = contour.flatten().tolist()
        if len(contour_list) > 4:  # and cv2.contourArea(contour)>10000
            segmentations.append(contour_list)
    return segmentations


def find_largest_segmentation(h, w, segmentations):
    records = []
    for segmentation in segmentations:
        segmentation = [segmentation]
        mask = np.zeros((h, w), dtype=np.uint8)
        polygons = np.round(segmentation)
        polygons = np.asarray(polygons, np.int32)  # 这里必须是int32，其他类型使用fillPoly会报错
        shape = polygons.shape
        polygons = polygons.reshape(shape[0], -1, 2)
        cv2.fillPoly(mask, polygons, color=1)  # 非int32 会报错
        area = get_mask_area(mask)
        records.append((segmentation, mask, area))
    segmentation, mask, area = max(records, key=lambda x: x[2])
    return segmentation, mask, area


def get_mask_area(mask):
    mask = np.asfortranarray(mask)
    rle = coco_mask.encode(mask)
    area = int(coco_mask.area(rle))
    return area


def parse_user_records_json(json_paths: list):
    """ 解析用户书写轨迹json，文件从数据库导出 """
    if isinstance(json_paths, str):
        json_paths = [json_paths]
    cnt = 1
    all_records = []
    for json_path in json_paths:
        with open(json_path, 'r', encoding='utf-8') as f:
            records = json.load(f)
            records = records['RECORDS']
            for record in records:
                all_records.append(record)
    result = []
    for record in all_records:
        if record['score'] is not None:
            stroke_arr = eval(record['stroke_arr'])
            dmnt = DotMatNormTrack(stroke_arr)
            dmnt = nsd_to_dmnt(dmnt_to_nsd(dmnt))
            w_ratio = np.random.randint(26, 60)
            char_id = record['char_id']
            if not char_id.startswith('_'):
                wd = WritingData(dmnt.arrays, optim=False, w_ratio=w_ratio)
                record_id = record['_id']
                result.append((record_id, char_id, wd))
            if cnt % 100 == 0:
                print(cnt)
            cnt += 1
    return result


def filter_records(parsed_data, data_dir='data_saved_bak'):
    print('before filter: %d' % len(parsed_data))
    record_ids = []
    for root, _, files in os.walk(data_dir):
        for file in files:
            if file.endswith('.jpg'):
                record_id = file.split('_')[1]
                record_ids.append(record_id)
    parsed_data = {data[0]: data for data in parsed_data}
    parsed_data = [parsed_data[record_id] for record_id in record_ids]
    print('after filter: %d' % len(parsed_data))
    return parsed_data


def split_train_val_test(parsed_data, ratio=0.1):
    random.shuffle(parsed_data)
    total_num = len(parsed_data)
    interval = int(round(total_num * ratio))
    train_data = parsed_data[2 * interval:]
    val_data = parsed_data[: interval]
    test_data = parsed_data[interval: 2 * interval]
    return train_data, val_data, test_data


if __name__ == '__main__':
    from tqdm import tqdm

    # wd2coco_format = WD2COCOFormat()
    # parsed_data = parse_user_records_json(['UserChar.json', 'UserChar_new.json'])
    # parsed_data = filter_records(parsed_data)
    # train_data, val_data, test_data = split_train_val_test(parsed_data, ratio=0.1)
    # wd2coco_format(train_data, save_dir='./data_saved/train')
    # wd2coco_format(val_data, save_dir='./data_saved/val')
    # wd2coco_format(test_data, save_dir='./data_saved/test')

    mix_coco = MixCOCOData()
    mix_coco(['handwritten_chinese_stroke_2021', 'kaiti_chinese_stroke_2021', 'user_handwritten_chinese_stroke'])
