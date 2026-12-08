# 试运行诊断与模型升级评估

> 本文基于 `cdyforever/calligraphy-evaluation-algorithm`（基线提交 `385b3fde`，日期 `2026-12-08`）在 Python 3.11 云端沙盒中的全量依赖安装、9 个 Release `v1.0` 模型实测加载与核心链路试运行结果整理，并衔接 [算法评审与优化建议](ALGORITHM_REVIEW.md) 给出分梯队的模型替代路线。
> 核心结论：**纯几何评测与打分链路已在 Python 3.11 跑通；全库性能瓶颈集中在 `stroke_extract_prior.onnx`（493.7 ms）和 `trajectory.onnx`（276.7 ms），工程解耦最高性价比入口是零训练替换 `charmodel.onnx`、`WeChatQRCode` 与 `Hausdorff` 距离实现。**

## 目录

- [一、云端沙盒试运行诊断（L2 实测）](#一云端沙盒试运行诊断l2-实测)
  - [1.1 实测环境与验证矩阵](#11-实测环境与验证矩阵)
  - [1.2 合成用例端到端输出（“十”字正反对比）](#12-合成用例端到端输出十字正反对比)
  - [1.3 已落地修复（提交 `385b3fde`）](#13-已落地修复提交-385b3fde)
  - [1.4 跑通全项目仍需补齐的 3 项阻塞](#14-跑通全项目仍需补齐的-3-项阻塞)
- [二、现有 6 组模型实测基准](#二现有-6-组模型实测基准)
- [三、模型升级与替代方案（分三梯队）](#三模型升级与替代方案分三梯队)
  - [3.1 第一梯队：零训练或低成本即可落地](#31-第一梯队零训练或低成本即可落地)
  - [3.2 第二梯队：最大性能与精度收益区（需数据重训或蒸馏）](#32-第二梯队最大性能与精度收益区需数据重训或蒸馏)
  - [3.3 第三梯队：不建议优先换模型](#33-第三梯队不建议优先换模型)
- [四、推荐推进路线](#四推荐推进路线)
- [五、参考资料](#五参考资料)

## 一、云端沙盒试运行诊断（L2 实测）

### 1.1 实测环境与验证矩阵

测试环境：`Python 3.11.2`、`NumPy 2.1.3`、`OpenCV 4.11.0`（headless）、`ONNX Runtime 1.31.1`、`SciPy 1.15.2`、`Shapely 2.1.2`、`scikit-image 0.26.0`，并拉取 Release `v1.0` 全部 9 个模型文件（约 321 MB）。

| 模块 / 检查项 | 状态 | 实测结果与定位 |
| :--- | :--- | :--- |
| **全库语法校验 (`compileall`)** | 通过 | 全部 114 个 `.py` 文件 0 语法错误 |
| **5 个 ONNX 模型加载** | 通过 | `charmodel`、`stroke_match`、`stroke_extract_prior`、`orient`、`trajectory` 在 ONNX Runtime 1.31.1 下全部成功加载并完成前向推理 |
| **字形有效性推理 (`IsInvalidWriting`)** | 通过 | 调用真实 `charmodel.onnx`：规范“十”字返回 `invalid_label=0`，错写“一”字返回 `invalid_label=2` |
| **特征 + 评测 + 打分 + 评语核心链路** | 通过 | 绕过顶层急切导入后，零补丁壳跑通 `WritingData -> StdCharWritingData -> ComputeEvalFeature -> Evaluator -> Rater -> Commentator` |
| **控笔相似度 (`ComputeTracesSimilarity`)** | 通过 | 零补丁壳实跑通过，合成双笔画样例输出 `score=0.8963` |
| **笔画匹配 (`MatchStroke`) & 二维码 (`QRDetector`)** | 阻塞 | 依赖 `opencv-contrib` 扩展接口（`cv2.createHausdorffDistanceExtractor`、`cv2.wechat_qrcode.WeChatQRCode`） |
| **顶层 `import calligraphy_evaluation`** | 阻塞 | 受 `peewee-async` 2.x API 变更与导入期急切连接远程 MySQL/MongoDB 阻塞 |

### 1.2 合成用例端到端输出（“十”字正反对比）

以标准两笔“十”（横 + 竖）为模板，构造规范书写与偏斜缩小书写两组合成轨迹，实测输出如下：

| 指标 | 规范书写（Good Writing） | 偏斜缩小书写（Poor Writing） |
| :--- | :--- | :--- |
| **总分 (`total`)** | `0.961`（10 星） | `0.736`（7 星） |
| **整体 (`ensemble`)** | `0.915` | `0.402` |
| **结构 (`structure`)** | `0.996` | `0.823` |
| **笔画 (`stroke`)** | `0.903` | `0.556` |
| **笔顺 / 笔画数** | `1.0` / `1.0` | `1.0` / `1.0` |
| **整体评语** | 字面大小恰当，占格正确，很棒噢。 | “十”字写得偏右下了，应该往左上一点，大小不准确，应该写大一点。 |
| **笔画评语** | 笔画写得很标准，不错哦。 | 第1笔横应该写长一点，书写角度不要太倾斜，应该垂直一点。 |

### 1.3 已落地修复（提交 `385b3fde`）

1. **新增仓库规范文件 `AGENTS.md`**：明确分支策略、验证命令、模块边界与外部产物红线。
2. **修复新版 `scikit-image` 骨架类型崩溃**：`scikit-image>=0.20` 的 `morphology.skeletonize` 返回 `bool` 掩码，传入 OpenCV `cv2.dilate` / `cv2.threshold` 会抛出 `src data type = bool is not supported`。已在以下两处统一改为 `(morphology.skeletonize(...) > 0).astype(np.uint8) * 255`，兼容新旧版本：
   - `calligraphy_evaluation/functions/algorithm/geom_feat/get_stroke_feat.py:379`
   - `calligraphy_evaluation/functions/algorithm/trace_control.py:132`
3. **补齐 `requirements.txt` 隐式依赖**：通过全库 AST 扫描补入核心代码实际导入但原清单遗漏的 5 个包：`aiohttp`、`peewee-async==0.7.2`、`aiomysql`、`motor`、`qrcode`。

### 1.4 跑通全项目仍需补齐的 3 项阻塞

1. **`opencv-contrib-python` 扩展依赖**：`match_strokes/match.py:36` 调用 `cv2.createHausdorffDistanceExtractor()`，`photo_process/qr_detector.py:19` 调用 `cv2.wechat_qrcode.WeChatQRCode`。普通 `opencv-python` / `opencv-python-headless` 不包含这两个接口。
2. **`peewee-async` 版本兼容**：`resource/static/__init__.py:10` 导入 `PooledMySQLDatabase`，该符号在 `peewee-async>=1.x` 中已移除。部署时需锁定 `peewee-async==0.7.2`，或将 `resource/static/__init__.py` 迁移至 `peewee-async 2.x` 的 `MySQLDatabase`。
3. **数据库导入期强耦合与标准字库依赖**：`calligraphy_evaluation/__init__.py` 导入 `core.py`，连带实例化全部 ONNX 模型与远程 MySQL/MongoDB 连接池；完整 `EvaluateSingleCCharWriting` 还依赖 MySQL 中的 `StdCharInfo`、`PageInfo`、`PageTempInfo`。若要支持离线本地运行与自动化 CI，后续建议将数据库连接改为延迟初始化，并提供基于 JSON/SQLite 的离线标准字加载入口，同时将 `config.py` 中的明文凭据迁移至环境变量。

## 二、现有 6 组模型实测基准

以下 CPU 耗时为云端沙盒单次前向推理均值（`CPUExecutionProvider`，先预热 1 次；`stroke_extract_prior.onnx` 实测 2 次均值，其余 4 个 ONNX 实测 5 次均值）：

| 模型文件 | 实测大小 | 输入 -> 输出形状 | CPU 耗时 | 加载位置 | 替换优先级 |
| :--- | ---: | :--- | ---: | :--- | :--- |
| `stroke_extract_prior.onnx` | 168.41 MB | `[3, H, W]` -> boxes / masks / labels / scores | **493.7 ms** (256×256) | `stroke_extract/stroke_extract.py` | **高（需重训）** |
| `trajectory.onnx` | 34.94 MB | `[B, 3, H, W]` -> `[B, 1, H, W]` | **276.7 ms** (256×256) | `photo_process/trajectory.py` | **高（需重训/蒸馏）** |
| `charmodel.onnx` | 104.33 MB | `[1, 1, 128, 128]` -> `[1, 3347]`, `[1, 512]` | 24.6 ms | `match_char/ocr_model.py` | **高（可零训练替换）** |
| `orient.onnx` | 6.47 MB | `[B, 3, 224, 224]` -> `[B, 4]` | 5.0 ms | `photo_process/rotate_image.py` | **低（顺手可平替）** |
| `stroke_match.onnx` | 5.64 MB | `[B, 1, 128, 128]` -> `[B, 512]` | 1.5 ms | `match_strokes/stroke_match_model.py` | **不建议优先换** |
| `detect/sr.caffemodel` | 0.99 MB | Caffe SSD + QRSR (`WeChatQRCode`) | 未测（缺 contrib） | `photo_process/qr_detector.py` | **中（工程解耦）** |

关键观察：

- **延迟瓶颈高度集中**：`stroke_extract_prior.onnx` 与 `trajectory.onnx` 两项合计超过 770 ms/字（256×256 基准），高分辨率拍照场景下延迟还会进一步放大。
- **体积大头可快速瘦身**：`charmodel.onnx` 占总权重体积近 1/3（104.3 MB），却受限于固定 3347 字表，是最容易零训练替换的模块。

## 三、模型升级与替代方案（分三梯队）

### 3.1 第一梯队：零训练或低成本即可落地

#### 1. `charmodel.onnx` -> `PP-OCRv5_mobile_rec` / `PP-OCRv6_small_rec`

- **问题**：单模型 104.3 MB，固定 3347 字表难以扩展生僻字，同时耦合了“错字识别”与“字形相似度向量”两个目标。
- **替代方案**：
  - **错字校验与拼音/受限词表识别**：直接切换为 [PaddleOCR 通用文本识别模型](http://www.paddleocr.ai/main/version3.x/pipeline_usage/OCR.html) 中的 **`PP-OCRv5_mobile_rec`**（16 MB，单模型覆盖简中、繁中、英文、日文、拼音、手写体及生僻字，官方 CPU 耗时 5.3-21.2 ms）或 **`PP-OCRv6_small_rec`**（20.4 MB，PPLCNetV4 + LightSVTR）。模型体积缩减 80% 以上，且无需重新标注训练。
  - **若保留字形相似度向量**：单独用 `MobileNetV4` / `PP-LCNetV2` + ArcFace 在 128×128 灰度图上重训 10-18 MB 级轻量嵌入模型，避免继续维护 104 MB 旧骨干。

#### 2. `detect/sr.caffemodel` (`WeChatQRCode`) -> `zxing-cpp`

- **问题**：绑定 `opencv-contrib-python` 与旧版 Caffe 模型，导致环境部署和跨版本升级阻力大。
- **替代方案**：替换为纯 C++ Python 绑定 **`zxing-cpp`**。零外部模型文件、无 `opencv-contrib` 依赖；在 A4 文档 780 张合成多场景基准（[python-qrcode-synthetic-benchmark](https://github.com/Kazuhito00/python-qrcode-synthetic-benchmark)）中，`zxing-cpp` 综合识别率达 **93.3%**（高于 `WeChatQRCode` 的 87.6%）。如果业务实拍中存在大量严重失焦小码，可做成 `zxing-cpp` 优先、失败再触发 `WeChatQRCode` 二级兜底。

#### 3. `orient.onnx` -> `PP-LCNet_x1_0_doc_ori`

- **问题**：6.5 MB / 5.0 ms 本身已足够轻量，仅在复杂光照与透视畸变下存在自维护成本。
- **替代方案**：可按需平替为 [PaddleOCR 文档方向分类模型](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/model_list.md) **`PP-LCNet_x1_0_doc_ori`**（7 MB，0/90/180/270° 四分类 Top-1 准确率 99.06%，官方 CPU 耗时 1.2-3.2 ms）。若拍照字帖弯曲严重，还可在预处理阶段选配同系列的 **`UVDoc`** 做文档展平。

### 3.2 第二梯队：最大性能与精度收益区（需数据重训或蒸馏）

#### 4. `stroke_extract_prior.onnx` -> 独立通道先验配准 + 轻量一阶段分割

- **问题**：168.4 MB、256×256 输入 CPU 耗时 493.7 ms，是全库最大性能与体积瓶颈；同时如 [算法评审与优化建议](ALGORITHM_REVIEW.md) 第七章所述，当前彩色叠图先验融合粗糙，且不能换成会丢失笔画实例层的端到端轨迹恢复模型（否则无法输出笔画级评语）。
- **替代方案**：
  1. **先改先验融合**：将彩色叠加图改为独立通道输入 + 可学习空间配准（参考 ExtractNet 五路输入）。
  2. **再换轻量分割骨干**：用 **`YOLO11n/s-seg`** 或 **`YOLOv8n-seg + BiFPN`** 替换旧版 Mask R-CNN，预期体积从 168 MB 压至 10-25 MB，CPU 推理压至 20-50 ms。
  3. **标注提效**：若笔画掩码重标成本高，可离线使用 `SAM 2` / `MobileSAM` 生成伪标签辅助迭代，不建议将大模型直接部署到线上 CPU 推理。

#### 5. `trajectory.onnx` -> 轻量笔迹前景分割（蒸馏或微调）

- **问题**：仅用于铅笔照片传统二值化失效时的兜底，却占 34.9 MB 与 276.7 ms CPU 耗时。
- **替代方案**：以现有 `trajectory.onnx` 输出作软标签进行知识蒸馏，或结合弱对比度铅笔字迹样本微调 **`MobileNetV3 + U-Net`**、**`PP-LiteSeg`** 或 **`SegFormer-B0`**，目标压缩至 3-8 MB、CPU 20-35 ms。

### 3.3 第三梯队：不建议优先换模型

#### 6. `stroke_match.onnx`（5.6 MB | 1.5 ms）

- **判断**：模型本身极轻极快，不是瓶颈。当前笔画匹配准确率短板主要来自 `match_strokes/match.py` 的下游代价函数（几何项仅采样首/中/尾三点，混用经验融合权重，且绑定 `opencv-contrib` 的 Hausdorff 距离）。
- **建议**：
  1. 优先用 **DTW / Chamfer 距离 + 方向余弦** 替代三点几何项与 `cv2.createHausdorffDistanceExtractor`（顺带彻底解除 `opencv-contrib` 依赖）。
  2. 只有在连笔、多笔与少笔并发场景成为核心瓶颈且具备标注基准后，再考虑升级为联合编码整字所有笔画与相对位置的 **Transformer / GNN 笔画匹配模型**。

## 四、推荐推进路线

```mermaid
flowchart TD
    A["阶段 1：无训练工程瘦身与解耦<br/>(zxing-cpp + 纯 NumPy/SciPy 距离 + DB 延迟初始化)"] --> B["阶段 2：零训练模型平替<br/>(charmodel -> PP-OCRv5_mobile_rec / orient -> PP-LCNet_x1_0_doc_ori)"]
    B --> C["阶段 3：建立冻结评测基准<br/>(补齐笔画数准确率、匹配准确率与 CPU P95 耗时)"]
    C --> D["阶段 4：重训高耗时分割模型<br/>(trajectory 轻量蒸馏 + stroke_extract_prior 先验配准与 YOLO-seg)"]
```

## 五、参考资料

- [算法评审与优化建议（仓库内）](ALGORITHM_REVIEW.md)
- [PaddleOCR 通用 OCR 产线使用教程（PP-OCRv5 / PP-OCRv6）](http://www.paddleocr.ai/main/version3.x/pipeline_usage/OCR.html)
- [PaddleOCR 模型列表（含 PP-LCNet_x1_0_doc_ori / UVDoc）](https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/model_list.md)
- [python-qrcode-synthetic-benchmark（zxing-cpp vs WeChatQRCode 合成基准）](https://github.com/Kazuhito00/python-qrcode-synthetic-benchmark)
