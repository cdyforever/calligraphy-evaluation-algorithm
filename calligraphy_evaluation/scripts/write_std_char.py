import requests
import json
import base64
def img_to_b64(file_path=None):
    # file_path: 文件路径
    if not file_path:
        return None
    with open(file_path, 'rb') as f:
        content = f.read()
        # 图片转为b64
        byte_data = base64.b64encode(content)
        result = byte_data.decode('UTF-8')  # 将bytes格式转为字符串
        img_data = {
            "body": "b64," + result,
            "filename": "{}.png".format('default')
        }
    return json.dumps(img_data)


def write_std(char_id, strokes, part, part_name, pic_b64=None, video_cover_b64=None, pic_order_b64=None,
              pic_pinyin_b64=None, pic_advice_b64=None, video_url=None):
    url = 'http://127.0.0.1:9910/resource/copybook/write_std_char'
    headers = {}

    data = {
        "char_id": char_id,
        "strokes": str(strokes),
        "part": str(part),
        "part_name": str(part_name),
        "radical_data": "[]",
        "version": "2022_10_09_test",
        "secret": "app_znxz",
        "pic_b64": pic_b64,
        "video_url": video_url,
        "video_cover_b64": video_cover_b64,
        "pic_order_b64": pic_order_b64,
        "pic_pinyin_b64": pic_pinyin_b64,
        "pic_advice_b64": pic_advice_b64,
        # "comments": "",
    }
    response_data = requests.post(url, data=data, headers=headers)
    response_data = response_data.json()
    print(response_data)


if __name__ == '__main__':
    import os, sys, json
    import traceback
    import asyncio
    from calligraphy_evaluation.functions.preprocess.parser import ParseCopybookWriting
    from calligraphy_evaluation.functions.preprocess.utils import sdk_data_to_dms, dmnt_to_nsd
    from calligraphy_evaluation.functions.preprocess.custom_type.page import DotMatNormTrack
    from calligraphy_evaluation.functions.utils.drawer import TrackDrawer

    base_path = os.getcwd()

    with open('part.json', 'r') as f:
        content = json.loads(f.read())
        part_map = {part['char_id']: part for part in content}

    parser = ParseCopybookWriting()
    trawer = TrackDrawer()
    dir_li = os.listdir('ZKJ_Track')
    cur_path = os.path.join(base_path, 'ZKJ_Track')
    for dire in dir_li:
        dir_path = os.path.join(cur_path, dire)
        file_li = os.listdir(dir_path)
        for file in file_li:
            file_path = os.path.join(dir_path, file)
            with open(file_path, mode='r') as f:
                content = json.loads(f.read())

            loop = asyncio.get_event_loop()

            strokes = {'pageId': content['pageId'], 'strokes': content['strokes']}
            copybook_dms = sdk_data_to_dms(strokes)
            user_cchars_pos, user_cchars_wd, std_cchars_wd, cchar_id = loop.run_until_complete(parser(copybook_dms))
            groups = list(zip(user_cchars_pos, user_cchars_wd, std_cchars_wd, cchar_id))
            for pos, wd, _, cchar_id in groups:
                # wd.img.show()
                dmnt = DotMatNormTrack(wd.arrays)
            
                # print([arr.tolist() for arr in dmnt.arrays])
                storkes_data = [arr.tolist() for arr in dmnt.arrays]
                img_path = os.path.join(base_path, 'tiny_pics', "{}.png".format(cchar_id))
                pic_b64 = img_to_b64(img_path)
                # nsd = dmnt_to_nsd(dmnt)
                part_info = part_map.get(cchar_id)
                if part_info:
                    part = part_info['part']
                    part_name = part_info['part_name']
                    part_length = len([i for p in part for i in p])
                    if len(wd.strokes) == part_length:
                        try:
                            write_std(cchar_id, storkes_data, part=part, part_name=part_name, pic_b64=pic_b64)
                        except Exception as e:
                            with open('write.log', 'a+', encoding='utf-8') as f:
                                f.write("{}入库失败: {} \n".format(cchar_id, str(e)))
                    else:
                        # wd.img.show()
                        with open('error.log', 'a+', encoding='utf-8') as f:
                            f.write("轨迹长度不一致: {}, stroke length: {}, part length: {} \n".format(
                                cchar_id, len(wd.strokes), part_length))
                else:
                    with open('error.log', 'a+', encoding='utf-8') as f:
                        f.write("没有找到部件信息: {} \n".format(cchar_id))
            #print(file)

    # char_id = ''
    # # file_name
    # pic_b64 = img_to_b64()
    # video_cover_b64 = img_to_b64()
    # pic_order_b64 = img_to_b64()
    # pic_pinyin_b64 = img_to_b64()
    # pic_advice_b64 = img_to_b64()
    # video_url = None
    # write_std(char_id, pic_b64, video_cover_b64, pic_order_b64, pic_pinyin_b64, pic_advice_b64, video_url)
