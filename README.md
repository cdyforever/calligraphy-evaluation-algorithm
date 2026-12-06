<div align="center">

<img src="docs/banner.svg" alt="书法评测算法" width="100%">

<br>

![Python](https://img.shields.io/badge/Python-3.7%20--%203.9-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.8-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-5C3EE8?logo=opencv&logoColor=white)
![Release](https://img.shields.io/badge/models-v1.0-c8102e)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-lightgrey)

**简体中文** · [English](README.en.md)

</div>

---

## 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [快速开始](#快速开始)
- [输入与输出](#输入与输出)
- [API 一览](#api-一览)
- [算法流程](#算法流程)
- [评分体系](#评分体系)
- [模型清单](#模型清单)
- [项目结构](#项目结构)
- [算法评审与优化建议](docs/ALGORITHM_REVIEW.md)
- [已知问题与限制](#已知问题与限制)
- [参与贡献](#参与贡献)

---

## 项目简介

`calligraphy_evaluation` 是一个**汉字书写评测算法库**：给定用户写下的笔迹（点阵笔轨迹，或字帖拍照），算法会把它与标准字模板逐笔比对，输出**总分、分维度得分、星星等级、问题标签和中文评语**。

评测覆盖四个层次：

| 层次 | 评什么 | 典型问题 |
| :--- | :--- | :--- |
| **整字** | 外框高宽、面积、重心位置、轮廓交并比 | 字写大了、整体偏上 |
| **部件** | 部件轮廓、部件间相对位置与方向、部件内笔画间距 | 左右部件贴得太紧、上下部件错位 |
| **笔画** | 笔画长度、位置、走向、笔画间拓扑关系（离/连/切/交） | 横写短了、竖写歪了、两笔本应相离却相连 |
| **笔段** | 拐点切分后的笔段长度比例、角度、弯曲度 | 折角角度不对、撇捺弧度不对 |

除汉字外，同一套框架还支持**控笔训练**、**拼音**和**符号**书写评测（基于骨架形态相似度，不依赖深度模型）。

## 核心特性

- **双输入模态** — 既支持点阵笔 SDK 上报的实时轨迹，也支持字帖拍照后的离线评测（版面识别 + 笔画提取）。
- **笔画级对齐** — 用 CNN 笔画特征 + 轨迹几何距离构造代价矩阵，匈牙利算法（`munkres`）求最优配对，方向写反也能匹配上。
- **可解释** — 每个扣分都能追溯到具体维度、具体笔画、具体笔段，并给出标签（`more` / `less` / `shake` / `mis_direct` …）。
- **自带评语** — 评语由标签驱动、从语料模板生成，覆盖整体、结构、笔画、笔顺、笔画数五个维度。
- **拒绝无效样本** — 写错字、多笔画、少笔画在评测前就被识别出来，返回具体原因而不是一个低分。
- **纯 CPU 推理** — 全部模型以 ONNX / Caffe 形式加载，无需 GPU。

## 快速开始

> [!IMPORTANT]
> 完整评测依赖**标准字模板库**（MySQL）和**用户书写记录库**（MongoDB）。仓库中不包含这两份数据，且连接配置写在 `calligraphy_evaluation/config.py` 中，因此**克隆后无法直接跑通一次完整评测**。若只需阅读代码或复用其中的算法模块，可跳过第 3 步。

### 1. 安装依赖

```bash
git clone https://github.com/cdyforever/calligraphy-evaluation-algorithm.git
cd calligraphy-evaluation-algorithm

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip install aiohttp              # core.py 需要，但未写入 requirements.txt
```

推荐使用 **Python 3.7 – 3.9**。`requirements.txt` 中的 `scikit-learn~=0.24.1`、`scipy~=1.6.2`、`pillow==8.2.0` 等版本较旧，在 Python 3.10+ 上可能需要自行调整。

### 2. 下载模型

模型文件不随仓库提交（约 336 MB），由 GitHub Release `v1.0` 提供：

```bash
python download_models.py
```

脚本会把 9 个模型文件下载到 `calligraphy_evaluation/models/`，已存在的文件会跳过。也可以手动从 [Releases](https://github.com/cdyforever/calligraphy-evaluation-algorithm/releases/tag/v1.0) 下载后放入该目录。

### 3. 配置数据库

修改 `calligraphy_evaluation/config.py` 中的 `MYSQL_CONFIG`、`MONGO_CONFIG` 与 `STD_CHAR_VERSION`，指向你自己的标准字库和记录库。标准字模板的字段说明见 [`resource/static/models.py`](calligraphy_evaluation/resource/static/models.py) 中的 `StdCharInfo`。

### 4. 调用评测

```python
import asyncio
from calligraphy_evaluation import EvaluateSingleCCharWriting

evaluator = EvaluateSingleCCharWriting()

# norm_stroke_dicts: 归一化到方格内的轨迹数据（方格左上角为原点）
result = asyncio.run(evaluator(
    norm_stroke_dicts,
    char_id='肚',
    page_id=67178,
    pos=(0, 5, 5),
))

print(result['score']['total'])   # 总分
print(result['num_star'])         # 星星等级
print(result['comment'])          # 各维度评语
```

## 输入与输出

### 输入

**单字评测**传入归一化轨迹（`norm_stroke_dicts`），**字帖整页评测**传入 SDK 原始数据（`app_data`）。两者的笔画点结构一致：

```jsonc
{
  "strokes": [                                  // 一个数组 = 一笔
    [
      { "y": 0.2265, "x": 0.5907, "width": 0.5779, "timestamp": 1672898808.9342 },
      { "y": 0.2260, "x": 0.5916, "width": 0.6141, "timestamp": 1672898808.9363 }
      // ...
    ]
  ],
  "pageId": "67178"
}
```

| 字段 | 含义 |
| :--- | :--- |
| `x` / `y` | 点阵坐标，归一化后取值约在 `[0, 1]` |
| `width` | 压感系数，渲染时决定笔画粗细 |
| `timestamp` | 时间戳。SDK 只记录每笔首尾两点，中间点在内部按 `np.linspace` 均匀补齐 |

内部表示为 `np.float32` 的 `(N, 4)` 数组，列顺序为 **`[y, x, press, time]`**；三列的旧版数据会在读取时自动补零。

**拍照评测**传入图片的 base64 字符串（`img_base64`），可以是单格补丁，也可以是整页字帖照片。

### 输出

评测结果是一个字典，主要字段如下：

| 字段 | 类型 | 含义 |
| :--- | :--- | :--- |
| `score` | dict | 各维度得分与总分，详见[评分体系](#评分体系) |
| `num_star` | int | 星星等级，由总分映射得到 |
| `labels` | dict | 七个维度的标签树，键名均以 `_label` 结尾 |
| `metric` | dict | 七个维度的原始数值（与模板的差异量） |
| `comment` | dict | `ensemble` / `structure` / `stroke` / `order` / `stroke_num` / `validity` 六类评语 |
| `app_labels` | dict | `invalid`（无效类型）与 `stroke_order`（笔顺是否正确） |
| `meta` | dict | 模板字信息：字名、部件名、笔画名、结构类型 |
| `details` | dict | 逐项得分与权重明细（需 `detail=True`） |
| `feat` | dict | 用户 / 对齐后用户 / 标准字三份特征（需 `feat=True`） |
| `track` | list | 用户笔画轨迹（需 `track=True`） |
| `img_b64` | str | 渲染出的书写图像（需 `images=True`） |
| `eval_type` | str | `char` / `track` / `pinyin` |
| `page_id` `pos` `char_id` `write_type` | — | 结果定位信息，由各 `run()` 包装层写入 |

当书写被判定为无效时，`score`、`num_star`、`labels`、`metric` 均为 `None`，`comment.validity` 会给出原因，例如缺的是哪一笔、多的是哪一笔。

## API 一览

所有入口都在 `calligraphy_evaluation` 包的顶层命名空间中。

| 入口 | 输入 | 场景 |
| :--- | :--- | :--- |
| `EvaluateSingleCCharWriting` | 归一化轨迹 + `char_id` | 单字轨迹评测 |
| `EvaluateCopybookCCharsWriting` | SDK 整页轨迹 | 字帖整页轨迹评测 |
| `EvaluateSingleMixedWriting` | 归一化轨迹 | 汉字 / 符号混合场景，按 `char_id` 自动分流 |
| `EvaluateSingleScrawlWriting` | 归一化轨迹 | 控笔训练、拼音、符号（几何相似度） |
| `EvaluateSingleCCharPatch` | 单格图片 base64 | 单字拍照评测 |
| `EvalCopybookPagePhoto` | 整页照片 base64 | 字帖整页拍照评测（含版面识别与切格） |
| `EvaluateSinglePinyinPatch` | 单格图片 base64 | 拼音拍照评测 |
| `SummarizeBatchResults` | 评测记录列表 | 批量汇总：共性问题、最大进步、雷达图得分 |
| `CountBatchProblems` | 评测记录列表 | 批量统计各类问题的出现次数 |

## 算法流程

### 轨迹评测

```mermaid
flowchart LR
    A["SDK 轨迹<br/>norm_stroke_dicts"] --> B["轨迹预处理<br/>补时间戳 · 去噪 · 断笔合并<br/>重采样 · Savitzky-Golay 平滑"]
    B --> C["有效性校验<br/>IsInvalidWriting"]
    C -->|无效| Z["返回原因<br/>多笔 / 少笔 / 写错字"]
    C -->|有效| D["笔画匹配<br/>MatchStroke"]
    D --> E["特征提取<br/>整字 · 部件 · 笔画 · 笔段"]
    E --> F["位置对齐<br/>align_cchar_wd"]
    F --> G["七维评测<br/>Evaluator"]
    G --> H["打分<br/>Rater"]
    G --> I["评语<br/>Commentator"]
    H --> J["结果字典"]
    I --> J
    Z --> J
```

**1. 轨迹预处理**（`WritingData`，`optim=True`）
补齐时间戳 → `FilterNoise`（压力归一化、断笔合并、按压力切掉提笔拖尾、丢弃面积过小的误触）→ 滤除首尾毛刺 → 按单位长度重采样并做 Savitzky-Golay 平滑 → 丢弃被已有笔画覆盖 85% 以上的填涂笔画。

**2. 有效性校验**（`IsInvalidWriting`）
先用 `charmodel.onnx` 确认写的是不是模板字（对左右、上下结构还会额外比对首部件），再比较笔画数。结果是 `INVALID_TYPE` 之一：`none` / `std_lib`（模板未入库）/ `ocr`（识别为错字）/ `more_strokes` / `less_strokes` / `redo_invalid`。

**3. 笔画匹配**（`MatchStroke`）
把用户每一笔与模板每一笔配对：

1. 先把用户笔画整体仿射变换到模板字的坐标系（按外接框面积与重心对齐）；
2. `stroke_match.onnx` 提取 512 维笔画特征，两两内积得到外观相似度；
3. 每笔取首、中、尾三点计算轨迹距离，并取正向、反向的较小值 —— 因此**倒笔也能匹配**；
4. 融合代价 `distance / sqrt(1 + cosine)`，补齐为方阵后交给 `Munkres` 求最优指派。

配对结果决定了后续所有特征按哪一顺序计算，笔顺正误也由此判定。

**4. 特征提取**（`ComputeEvalFeature`）
拐点检测是其中的关键：先用 B 样条拟合曲线并按等弧长重采样，在多组「采样间隔 + 夹角阈值」下取候选拐点的交集并聚类，再映射回原始轨迹点、合并过近的拐点。随后得到整字 / 部件的外接框、重心、凸包，笔画的弧长、弧度、笔段长度比例、弯曲度直方图，以及笔画两两之间的拓扑关系（离 / 连 / 切 / 交）。

**5. 评测、打分、评语**
`Evaluator` 产出七个维度的数值与标签；`Rater` 用 Box-Cox 统计参数把差异量映射为分数并加权；`Commentator` 按标签从语料中选句生成评语。详见下一节。

### 拍照评测

```mermaid
flowchart LR
    A["整页照片"] --> B["图像增强<br/>自适应二值化 · 去除边缘阴影"]
    B --> C["二维码识别<br/>WeChatQRCode"]
    C -->|未识别| C2["方向分类<br/>orient.onnx"] --> C
    C --> D["解析 page_id<br/>srow / nrow"]
    D --> E["版面类型判定<br/>compact / dissected / lzz …"]
    E --> F["切格<br/>TextLineAnalyze / BoxAnalyze / LzzAnalyze"]
    F --> G["单格二值化<br/>铅笔 / 钢笔 / 蓝笔分支处理"]
    G --> H["笔画提取<br/>StrokeExtractWithPrior"]
    H --> I["轨迹评测流程"]
```

**二维码**（`QRDetector`）：先在页面右侧筛选填充率高的候选区域，再用 OpenCV contrib 的 `WeChatQRCode`（`detect.caffemodel` + `sr.caffemodel`）解码，失败时退回 `cv2.QRCodeDetector` 并尝试透视校正。码内容形如 `page_id#srow_nrow` 或 `page_id#region_srow_nrow`。

**版面识别**（`ParseCopybookPhoto`）：按 `book_id` 路由到五种版面之一（大开本连续行、小开本整框、分块网格、练字纸、练字纸带笔顺栏），再用连通域 + 轮廓 + DBSCAN 聚类确定每个方格的四角并透视变换到 224×224。

**单格处理**（`crop_blocks`）：先做光照归一化，再按颜色统计判断书写介质（铅笔 / 黑笔 / 蓝笔），擦除红色与绿色印刷格线、去掉米字格中线与边框线，丢弃墨迹像素不足的空格。

**笔画提取**（`StrokeExtractWithPrior`）：把模板字按笔画类别染成 24 种颜色，与用户图像平均后送入 `stroke_extract_prior.onnx` 做实例分割；掩码经 NMS 合并后骨架化为轨迹，再由 `StrokeRank` 依据模板笔画顺序重排、纠正方向，并在笔画数不符时尝试合并或拆分。

## 评分体系

### 七个评测维度

| 维度 | 标识 | 主要数值 |
| :--- | :--- | :--- |
| 整字 | `ensemble` | `distance`、`delta_h`、`delta_w`、`delta_area` |
| 部件 | `component` | `distance`、`delta_h`、`delta_w`、`delta_area`、`delta_overlap` |
| 结构 | `structure` | `included_radian`、`delta_dist`、`delta_mv` |
| 笔画 | `stroke` | `delta_len`、`std_len`，笔段含 `delta_ratio`、`delta_curv` |
| 笔画关系 | `strokes_relation` | `delta_rel` |
| 笔画间距 | `inter_strokes` | `delta_dist`、`avg_delta_dist` |
| 笔顺 | `order` | `delta_order` |

### 总分权重

总分由五个分项加权得到（`functions/eval/param.py`）：

| 分项 | `score` 键 | 权重 | 说明 |
| :--- | :--- | :---: | :--- |
| 整体 | `ensemble` | 0.10 | 整字轮廓 |
| 结构 | `structure` | 0.40 | 部件轮廓 0.25 · 部件关系 0.45 · 笔画关系 0.30 |
| 笔画 | `stroke` | 0.30 | 笔画长度 0.2 · 走向 0.4；笔段长度 0.3 · 弯曲度 0.4 · 角度 0.3 |
| 笔画数 | `stroke_num` | 0.10 | 恒为 1（笔画数错误已被提前拦截） |
| 笔顺 | `stroke_order` | 0.10 | 书写顺序是否正确 |

总分 = `Σ(权重 × 分项得分) / Σ(权重)`。所有分数取值在 `[0, 1]`，保留三位小数。`structure` 在独体字等无部件、无结构关系的情况下为 `None`。

### 差异量到分数

轮廓、笔画、笔段类差异量（`delta_*`）通过 Box-Cox 变换映射为分数：

```
y     = (|x|^λ - 1) / λ                  # Box-Cox
y_s   = (y - y_mean) / y_std             # 标准化
grade = 1 - y_s / (y_s_max - y_s_min) * 1.25 - 0.625
grade = clip(grade, 0, 1) ** 0.375       # 截断后压缩高分段
```

`λ`、`y_mean`、`y_std`、`y_max`、`y_min` 来自真实样本的拟合结果（见 `scripts/statis_script.py`），按整字、部件、相邻结构、包围结构、笔画、笔段分别给出。差异量超过统计上界 `y_max` 时分数直接归零。

不同笔画类型对弯曲度的容忍度也不同：`SEG_CURVATURE_TOLERANCE_COEF_FOR_STROKE` 按笔画名给出逐段缩放系数，例如直线类的「横」「竖」是 `1.0`（最严格），「点」是 `0.1`（最宽松），多段折笔首段 `0.5`、后续段 `0.25`、末段钩或点 `0.1`。

笔画关系、交并比、笔画间距、笔顺四项不走 Box-Cox，而是线性映射 `score = 1 - clip(|x| / max_x, 0, 1) ^ factor`。

### 缺陷放大权重

除总分层外，各层聚合子项时使用**动态权重**而非固定系数：

```
w_i = (1 - score_i) ^ factor * coef_i     # 分数越低，权重越大
score = Σ(w_i * score_i) / Σ(w_i)
```

也就是说，**问题越严重的项对总分影响越大**。`base` 参数会把权重向均匀拉拢，避免单项垄断；`factor > 1` 时放大效应更强，笔画间距层（`DEFECT_ITS_FACTOR = 2.0`）是唯一大于 1 的一层。

笔画聚合时以标准笔画长度 `std_len` 作为系数，长笔画权重更大。起笔、落笔多余或缺失各扣 2.5%。

### 需要留意的实现细节

- **总分层使用固定系数**，不做缺陷放大，与其他层级不一致。
- **无结构分时总分被抬高**：`structure` 为 `None` 时加权分母从 1.0 降到 0.6，但分子也同步减少，实际影响取决于各项得分分布。
- **笔画数分恒为 1**：笔画数错误在有效性校验阶段就被拦截，不会进入评分。
- **部件统计参数未生效**：`COMPONENTS_STATIS` 因初始化顺序问题实际未被使用，部件与整字共用 `ENSEMBLE_STATIS`。
- **评语每类只取最严重的一处**：部件、结构、笔画关系、笔画间距、笔画、笔段各自只评论 top-1 问题，避免评语过长。

### 星星等级

`num_star` 由总分按固定区间映射：

| 总分区间 | `(0.90, 1.00]` | `(0.85, 0.90]` | `(0.80, 0.85]` | `(0.70, 0.80]` | `(0.60, 0.70]` | `(0.50, 0.60]` | `(0.30, 0.50]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 等级 | 10 | 9 | 8 | 7 | 6 | 5 | 4 |

区间为左开右闭。总分 ≤ 0.30 时未覆盖，`num_star` 返回 `None`（见[已知问题](#已知问题与限制)）。

### 批量汇总

`SummarizeBatchResults` 在单字评测之上做三件事：

- **共性问题**（`problems`）：按「问题树」路径（笔顺、无效、整体、部件、部件关系、笔画关系、笔画、笔段）聚合，同一问题出现 **≥ 3 次**才计入，每类取样本数最多的前 5 条。
- **最大进步**（`progress`）：同一字多次书写的最低分与最高分之差，取差值最大的字。
- **雷达图得分**（`radar`）：笔画数与笔顺是**正确率**，整体、结构、笔画是**平均分**，并据此生成一段总结文字。

`CountBatchProblems` 进一步把共性问题按评语文本去重计数，用于班级统计。

## 模型清单

共 9 个文件，约 336 MB，全部由 `python download_models.py` 获取。

| 文件 | 大小 | 加载位置 | 用途 |
| :--- | ---: | :--- | :--- |
| `charmodel.onnx` | 109.4 MB | `match_char/ocr_model.py` | 256 维字形特征 + 与标准字库的全量余弦相似度。用于校验写的是否为目标字、拼音相似度、受限词表 OCR |
| `stroke_extract_prior.onnx` | 176.6 MB | `stroke_extract/stroke_extract.py` | 以彩色模板字为先验的笔画实例分割（拍照评测） |
| `trajectory.onnx` | 36.6 MB | `photo_process/trajectory.py` | 笔迹概率图，铅笔照片二值化失败时的兜底 |
| `orient.onnx` | 6.8 MB | `photo_process/rotate_image.py` | 页面方向四分类（0/90/180/270），二维码识别失败时旋转重试 |
| `stroke_match.onnx` | 5.9 MB | `match_strokes/stroke_match_model.py` | 512 维笔画特征，驱动笔画配对与合并/拆分判定 |
| `detect.caffemodel` + `.prototxt` | 1.0 MB | `photo_process/qr_detector.py` | 二维码检测（OpenCV `WeChatQRCode`） |
| `sr.caffemodel` + `.prototxt` | 0.03 MB | `photo_process/qr_detector.py` | 二维码超分（OpenCV `WeChatQRCode`） |

> [!NOTE]
> 代码中还引用了两个**未随 Release 发布**的模型：`stroke_extract.onnx`（旧版 `StrokeExtract`，已在 `core.py` 中注释掉）和 `ppocr_qp.onnx`（`ocr_paddle/` 包，无任何调用方）。使用这两个类会因缺少模型文件而失败。

## 项目结构

```
calligraphy_evaluation/
├── core.py                 # 对外评测入口：轨迹评测 + 拍照评测
├── znxz.py                 # 批量汇总：共性问题统计、雷达图得分
├── config.py               # 数据库连接、STD_CHAR_VERSION、模型目录
├── functions/
│   ├── label.py            # 标签与枚举定义
│   ├── algorithm/          # 核心算法
│   │   ├── check_char_validity.py   # 书写有效性校验
│   │   ├── filter_noise.py          # 轨迹去噪、断笔合并
│   │   ├── match_strokes/           # 笔画配对（ONNX + Munkres）
│   │   ├── match_char/              # 字形校验与受限词表 OCR
│   │   ├── match_segments.py        # 笔段配对
│   │   ├── geom_feat/               # 拐点、笔画/部件/整字几何特征
│   │   ├── stroke_extract/          # 图像笔画提取与重排
│   │   ├── photo_process/           # 二维码、版面识别、切格
│   │   ├── trace_control.py         # 控笔训练相似度
│   │   └── radical_feature/         # 偏旁特征（已导出但尚未接入主流程）
│   ├── preprocess/         # 数据解析与特征装配
│   │   ├── parser.py                # 轨迹 / 模板 / 字帖页解析
│   │   ├── to_feat.py               # 特征计算入口
│   │   └── custom_type/             # WritingData、EvalFeature、Evaluation 等数据结构
│   ├── eval/               # 评测、打分、评语
│   │   ├── evaluator.py             # 七维评测
│   │   ├── rater.py                 # 打分与星星等级
│   │   ├── commentator.py           # 评语生成
│   │   └── language/                # 评语语料
│   └── utils/              # 渲染、几何工具、字帖生成等
├── resource/               # 数据访问层
│   ├── static/             # MySQL：标准字库、字帖页、课程等
│   └── dynamic/            # MongoDB：用户书写记录
└── scripts/                # 离线工具
    ├── export_resource_script.py    # 导入标准字与字帖资源
    ├── statis_script.py             # 拟合 Box-Cox 打分参数
    ├── to_coco_format.py            # 导出 COCO 格式训练数据
    ├── check_wd_script.py           # 人工标注与结果视检
    └── gen_copybook/                # 生成各版本字帖图片与 JSON
```

## 已知问题与限制

**安全**

- `config.py` 中**硬编码了远程 MySQL 与 MongoDB 的地址、账号和明文密码**，且在导入包时就会建立连接。公开仓库前请先轮换这些凭据，并改为从环境变量读取。
- `resource/__init__.py` 的 `List` / `Dict` 字段与 `core.py` 的结果序列化使用了 `eval()` 解析字符串内容，存在代码执行风险，建议替换为 `json.loads`。

**数据依赖**

- 标准字库未随仓库提供，评测前必须自行准备 MySQL 中的 `StdCharInfo`、`PageInfo`、`PageTempInfo` 等表，并保证 `STD_CHAR_VERSION` 与库中版本一致，否则会报「标准字未入库」。
- `STD_CHAR_VERSION` 是硬编码的版本号，且 `StdCharInfo` 以 `char_id` 为主键，实际无法在同一张表中并存多个版本。

**代码状态**

- `scripts/check_wd_script.py`、`statis_script.py`、`visual_script.py` 仍引用已改名的旧接口（`EvaluateSingleNormWriting`、`ParseSingleNormWriting`、`EvaluatePageWriting`），当前无法直接运行。
- `transfer_db_schema_version.py` 依赖仓库外的 `user_writing_conn` 包。
- `ocr_paddle/` 包、`stroke_extract/test_comment.py` 无任何调用方；`radical_feature/` 已导出但未接入评测流程。
- 笔画匹配无法同时处理「既多笔又少笔」的情况（代码注释已说明）。
- 评语中笔段长度比例的评论点选取误用了角度的注意力数组（`commentator.py` 中一处笔误）。
- 笔画相对位置评价（`STROKE_POS_*` 相关常量与打分项）已被注释，未参与评分。
- `Rater.score_to_rank` 未覆盖总分 ≤ 0.30 的区间，此时 `num_star` 会返回 `None` 而非 0。
- `requirements.txt` 缺少 `aiohttp`；`gen_copybook/` 中的六个脚本有大量重复代码。

## 参与贡献

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feat/your-feature`
3. 提交改动：`git commit -m "feat: 描述你的改动"`
4. 推送到分支：`git push origin feat/your-feature`
5. 提交 Pull Request

发现算法问题或想讨论评测标准，欢迎直接开 [Issue](https://github.com/cdyforever/calligraphy-evaluation-algorithm/issues)。

---

<div align="center">
<sub>如需商用或二次分发，请先与维护者确认授权条款 —— 仓库当前尚未包含 LICENSE 文件。</sub>
</div>
