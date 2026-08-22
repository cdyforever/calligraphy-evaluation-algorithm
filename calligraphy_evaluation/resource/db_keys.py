

# 暂存放数据库中的一些特殊定义

BOOK_ID = {
    '笔画练习一': 'CBHLX_1_text',
    '笔画练习二': 'CBHLX_2_text',
    '偏旁部首练习一': 'CBSLX_1_text',
    '偏旁部首练习二': 'BSLX_2_text',
    '偏旁部首练习三': 'BSLX_3_text',
    '控笔练习一': 'CCTLX_1_text'
}

RESOURCE_TYPE_ENUM = {
    'static': 0,
    'app': 1,
}

RESOURCE_ID_ENUM = {
    # 1,2为app资源,其它为静态资源
    'ios': 1,
    'android': 2,
    'ancientchar': 3,
    'lessioninfo': 4,
    'pageinfo': 5,
    'pagetempinfo': 6,
    'peninfo': 7,
    'stdcharinfo': 8,
    'voiceinfo': 9
}
# 语音类型
VOICE_TYPE_ENUM = {
    "ruoxi": 0
}

RESOURCE_PARAM_MAP = {
    'pic_b64': 'pic_url',
    'video_cover_b64': 'video_front_cover_url',
    'pic_order_b64': 'page_pic_order_url',
    'pic_pinyin_b64': 'page_pic_pinyin_url',
    'pic_advice_b64': 'page_pic_advice_url',
}

GRADE_ENUM = {
    '学龄前': 0,
    '一年级': 1,
    '二年级': 2,
    '三年级': 3,
    '四年级': 4,
    '五年级': 5,
    '六年级': 6,
}