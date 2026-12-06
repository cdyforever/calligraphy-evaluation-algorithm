# 算法评审与优化建议

> 本文基于源码逐文件分析，并对照 2022–2026 年 handwriting evaluation / stroke extraction 方向的论文与开源项目整理。
> 结论：**架构方向正确，技术栈停在 2022 年范式**。深度模型只用在三个局部环节，真正决定分数的 `Evaluator` / `Rater` 里没有一处是学出来的——全是 `functions/eval/param.py` 中手调的常量。

## 目录

- [零、先决条件](#零先决条件)
- [一、评分体系](#一评分体系规则权重未经校准影响最大)
- [二、笔画匹配](#二笔画匹配代价函数太弱)
- [三、笔段匹配](#三笔段匹配穷举--硬阈值且有一个真-bug)
- [四、拐点检测](#四拐点检测启发式误差会级联)
- [五、笔画位置评价缺口](#五笔画相对位置评价被注释掉了覆盖缺口)
- [六、评语系统](#六评语系统非确定性--覆盖不足)
- [七、笔画提取](#七笔画提取专题)
- [八、被浪费的数据](#八被浪费的数据压感和速度)
- [九、控笔训练](#九控笔训练纯形态学无旋转无缩放)
- [十、工程与可复现性](#十工程与可复现性)
- [值得肯定的设计](#值得肯定的设计)
- [建议的推进顺序](#建议的推进顺序)
- [参考文献与项目](#参考文献与项目)

---

## 零、先决条件

**整个项目没有测试、没有基准集、没有与人类评分的相关性指标。**

- `setup.py` 的 `extras_require["dev"]` 列了 `pytest`，但仓库里没有一个真正的测试（`stroke_extract/test_comment.py` 是死代码）。
- 没有 CI、没有实验记录、没有冻结的评测集。

下面所有优化建议，在缺少基准的前提下**都无法验证优劣**——改完只能靠「看几个样本感觉对了」。这是最高杠杆的一件事，必须先做。

### 建议：建立基准

| 要素 | 建议规格 |
| :--- | :--- |
| 数据 | 1000–3000 条「字图 / 轨迹 + 教师评分 + 教师评语」，按字、书写人、分数段分层切分 |
| 冻结 | 测试集单独冻结，不参与任何调参 |
| 指标 | 总分 PCC（皮尔逊相关）、MAE、分级 F1；笔画级另算配对准确率 |
| 参考 | CCL 2025 Task 11：1500 训练 / 300 测试，三级标注（优秀 / 中等 / 不合格），224×224 |

有了它之后，第一件事应该是测出**当前算法的 PCC 和 MAE**——这个基线数字比任何优化都重要。

---

## 一、评分体系：规则权重未经校准（影响最大）

`functions/eval/param.py` 里五个总分权重是 `0.1 / 0.4 / 0.3 / 0.1 / 0.1`，结构分内部还有 `0.25 / 0.45 / 0.30`，缺陷放大因子是 `0.3 / 0.25 / 0.25 / 0.25 / 0.25 / 2.0`。**这些数字没有任何来源说明。**

### 具体问题

**1. Box-Cox 参数是全局的**

`ENSEMBLE_STATIS`、`COMPONENTS_STATIS`、`STRUCT_ADJ_STATIS`、`STRUCT_EC_STATIS`、`STROKES_STATIS`、`SEGMENTS_STATIS` 六套参数，每套只有一组 `λ / y_mean / y_std / y_max / y_min`。

但「一」字和「鬱」字的差异量分布显然不同，成人和一年级学生的分布也不同。一套参数覆盖所有字和所有人，低笔画数字会被系统性高估或低估。

**2. `y_max` 硬截断**

差异量超过统计上界时分数直接归零，且在边界处不连续。两笔差一点和差很多可能拿到同样的 0 分。

**3. 总分层不做缺陷放大**

`FinialScore.weights = self.coef` 直接用固定系数，不调 `get_effect_weights`，与其他所有层不一致。

**4. 无结构分时总分被抬高**

`structure` 为 `None` 时加权分母从 1.0 变成 0.6。这是好是坏取决于数据，无法凭空判断。

**5. `StrokeNumScore` 硬编码为 1**

笔画数错误在 `IsInvalidWriting` 阶段就拦截了，等于这一项 10% 的权重白给。

### 建议

保留现有的可解释特征（这是资产），但把「特征 → 分数」这一段从规则换成拟合：

1. 先用基准集算每个 `delta_*` 与教师评分的相关性，剔除无区分度的项；
2. 权重用带**单调性约束**的回归或 learning-to-rank 拟合（保证「差异越大分越低」）；
3. Box-Cox 换成**保序回归（isotonic regression）**或按笔画数分桶的 Box-Cox，天然单调且无截断不连续问题；
4. `get_effect_weights` 的缺陷放大机制思路不错（问题越严重权重越大），但 `factor` / `base` 需要在基准上做敏感性分析。

### 前沿参照

- **TabNet 书法美学评分**（2025）：在 22 个全局形状特征上再加 10 个，用 TabNet 拟合。思路正是「可解释特征 + 可学习权重」，且 TabNet 自带特征重要性归因，比黑盒孪生网络更适合教学场景。
- **VGG16 + Transformer 孪生网络**（硬笔评测）：MAE 0.076、PCC 0.681。关键价值在于它**对齐了人工评分**——这正是本项目缺的。

---

## 二、笔画匹配：代价函数太弱

`match_strokes/match.py` 的做法是经典二分图最优匹配。匈牙利算法是这一问题的标准解法（Hsieh 等人的 BWM 路线），**选型没错**，问题在代价函数。

### 1. 几何项只取首/中/尾三点

```python
src_index = [0, src_len // 2, src_len - 1]
distance = min(np.sum(dis), np.sum(dis_opp)) / 1e5
```

代码注释自己写了「简化为三点距离，提升算法运行速度」。后果是：**两条起止点相同但弧度完全不同的笔画，几何代价一样**。而弧度恰恰是撇、捺、钩的核心差异——虽然后面有弯曲度评价兜底，但配对一旦错位，后面的评价全错。

### 2. 融合公式是「经验公式」

```python
distance_matrix = geometry_distance_matrix / np.sqrt(1 + cosine_distance_matrix)
```

`1/sqrt(1+cos)` 没有任何理论依据，也从未验证过 `sqrt` 是否是最优幂次。

更值得注意的是这里用的是 `np.inner`（原始内积）而不是余弦——文件里就定义了一个 `_cosine_metric` 函数，**但从未被调用**。如果 `stroke_match.onnx` 输出的 512 维向量没有做 L2 归一化，那么这个「cosine」实际上是模长敏感的。

### 3. 多笔/少笔判定脆弱

`_matrix_fill` 用 `max_element * 100` 填充方阵，`analyze_match_result` 的 TODO 明确写了两个已知缺陷：

> 目前算法无法解决同时存在多余和缺失的情形……存在同类型缺失的 id 判断不准确的情形，比如三横缺失最上一横，但是可能会认为缺失中间一横

「三横缺一横」判不准，本质是匈牙利算法只给全局最优配对，没有任何「这一笔不存在」的显式建模。

### 建议

- **几何项换成 DTW**（带压力维度的多维 DTW 更好），或至少保留更多采样点。DTW 在单笔画相似度上是成熟方案；多笔画场景可参考 **DTW-A\***（Mouchère 等）。
- **融合权重学出来**：把 `geometry` 和 `cosine` 两项作为特征，训练一个二分类器判「是否配对」，用其对数几率作为代价。这一步收益大且改动小。
- **引入「空匹配」显式代价**：给每一笔加一个「不匹配任何模板笔画」的虚拟节点，代价由数据标定，而不是靠 `max*100` 填充。这样多笔/少笔的判定就变成一个可解释的阈值判断。
- 可微匹配（Sinkhorn）如果要端到端训练是标准做法，但目前不需要端到端，不必上。

---

## 三、笔段匹配：穷举 + 硬阈值，且有一个真 bug

`match_segments.py` 的三重门限（主段判定、方向一致、比例接近）会**同时**生效，任何一项不满足就整段丢弃。代码 TODO 承认：

> 目前仍然存在部分笔划（与笔划长度有关，短小的笔划出现的概率相对大一些）实际可以匹配而无法匹配的问题

短笔画容易匹配失败——这是硬阈值门限的典型症状。

### 更严重的是排序函数

```python
@staticmethod
def get_ratio_mse(user_ratios, std_ratios):
    diff_ratios = user_ratios - std_ratios
    return np.nanmin(diff_ratios * diff_ratios)   # ← nanmin，不是 mean
```

函数名叫 `mse`，但取的是**最小值**。这意味着：三段匹配中，两段比例差得很离谱、一段碰巧接近，会拿到比「三段都略有偏差」更好的分数。

`evaluator.py` 里 `compute_bend` 也有同样的 `min(...)` 模式，并且源码里留了 `# TODO: 为什么取最小值` 的疑问——**这个疑问至今没有答案**。

### 建议

- `nanmin` → `mean`（或加权 mean），先确认这是笔误还是有意设计；
- 把「硬门限 + 穷举」换成**笔段序列的 DTW / 编辑距离对齐**：笔段序列本身是短序列（1–5 段），DTW 天然处理「多一段 / 少一段」，不需要穷举也不需要硬门限，还直接给出段级对应关系。

---

## 四、拐点检测：启发式，误差会级联

`CornerDetector` 的流程是：B 样条拟合 → 等弧长重采样 → 多组（采样间隔, 夹角阈值）取候选点交集 → 聚类取中点 → 映射回原始轨迹 → 融合过近拐点。参数有 `CORNER_GAPS_RAD_T`、`CORNER_EPS`、`CORNER_R_FUSE` 等十几个。

问题在于：**拐点数量错一个，笔段数就变，笔段匹配可能整体失败，该笔画的走势分直接归零**（`_gather_scores` 在笔段数为 0 时返回 0）。这是一个高风险的级联。

### 建议

- 拐点检测改成可学习的小模型（笔画序列上的关键点检测，输出拐点概率分布，用 NMS 取峰）；
- 或更彻底——**绕开显式拐点检测**，直接用整条笔画的 DTW 距离 + 弯曲度曲线对齐。离线转在线的 SORT 方法（sub-stroke transformer）在「子笔画」层面建模，不依赖显式拐点，效果更好。

---

## 五、笔画相对位置评价被注释掉了（覆盖缺口）

`evaluator.py` 第 256–263 行，`STROKE_POS_DIST_BIAS`、`STROKE_POS_DELTA_DIST_T`、`STROKE_POS_RADIAN_T` 三个常量、`STROKES_STATIS` 里的 `pos_included_radian` / `pos_delta_dist` / `pos_delta_mv`、以及 `STROKE_MV_COEF = 0.4` —— **全部未生效**。

结果是：**一笔写在了错误的位置，但形状、长度都对，只会通过「笔画间距」被间接扣分**。而笔画间距层恰好是唯一 `factor > 1`（`DEFECT_ITS_FACTOR = 2.0`）的层，代价被不成比例地放大了。

这是个明确的功能缺口，不是实现细节。建议要么恢复并校准，要么明确记录「笔画位置不单独评价」的设计决定。

---

## 六、评语系统：非确定性 + 覆盖不足

`DescribeElement.__init__` 里：

```python
temp_idx = random.randint(0, len(sentences) - 1)
```

**同一条书写记录，两次评测会得到不同评语。** 对产品是问题（用户刷新看到不同反馈），对评测更是问题（无法回归测试、无法 A/B）。

### 其他问题

- 每类只评 top-1 最严重问题（`COMPONENT_K = STRUCT_K = STROKE_K = ... = 1`）。教师反馈通常会同时指出 2–3 个问题。
- `describe_stroke_num` **无条件返回肯定语**，永远说「笔画数正确，很棒哦」。
- `LABEL_TO_ANTONYM['radian']` 不含 `mis_direct`，靠独立分支兜住——脆弱。
- `corpus.py` 里 `inter_strokes_description_sentence` 用的是 `StrokePosDesc` 而不是已定义的 `InterStrokesDistDesc`；`NegativePero`、`PositiveStrokeRelationPero`、`ListenText` 三个语料元素从未被引用。
- `commentator.py` 第 387 行 `ratio_idxes = _find_top_idxes(rotat_attn, ...)` 应为 `ratio_attn`。

### 前沿参照

评语生成现在是 VLM 的主场：CCL 2025 Task 11 子任务二就是评语生成，Qwen2.5-VL + LoRA 拿到 ROUGE-L 加权 0.52。

**但不建议直接换成 VLM**——模板评语有 `hash_key` 可缓存、可追溯、零延迟、成本为零，这些是产品优势。

### 建议的混合方案

- 保留模板评语作为主体（确定性、可解释）；
- VLM 只做「多条模板评语的自然语言润色与排序」；
- 或反过来——用 VLM 生成的评语做**离线数据增强**，训练一个小的评语选择模型，替换掉 `random.randint`。

---

## 七、笔画提取专题

### 7.1 现状：先验条件实例分割

`StrokeExtractWithPrior` 的做法：

```
模板字按 24 类笔画染色 → 与用户图像素平均 → stroke_extract_prior.onnx 实例分割
→ NMS-with-merge → 骨架化为轨迹 → StrokeRank 重排 / 纠正方向 / 合并拆分
```

**这个方向是对的。** AAAI 2023 的 **ExtractNet**（`MengLi-l1/StrokeExtraction`）的消融实验显示，先验信息把 mIOU 从 0.567 提到 0.924——**先验是决定性的**。所以技术路线并不落后。

### 7.2 现有实现的具体问题

**① 像素平均融合先验，破坏了图像的物理含义**

```python
std_color_img[mat >= 127] = color
std_img_np = cv2.resize(std_color_mat, (w, h))
img_np = (std_img_np + img_np) / 2
```

用户图（灰度 0–255）与彩色先验图直接算术平均，等于把两种语义完全不同的信号混在一起。模型必须从「半透明叠加图」里同时解码出「哪里是墨迹」和「这一笔属于哪一类」，难度远高于把两者作为**独立通道**或**独立分支**。

ExtractNet 的做法是五路输入（目标图、参考笔画变换图、参考分割变换图、SegNet 特征、目标数据），用 STN 做**可学习的空间配准**，而不是固定 resize + 平均。

**② 先验配准是「resize 到同一外接框」，过于粗糙**

当前只把模板字 resize 到用户字的外接框尺寸。用户字整体歪了 5°、某部件写得偏大，先验就完全错位——而先验错位会直接导致分割失败。

**③ 介质判断是颜色阈值规则**

`black_zone_median > 235` 判空白、`> 160` 判铅笔、蓝区计数 `> 32` 判蓝笔。这些常量绑定特定纸张和笔，换个场景就失效。

**④ `second_extract` 的兜底是穷举碰运气**

试三种形态学操作（闭运算、膨胀、腐蚀、开运算），命中即用。

**⑤ 明确的 bug**

`photo_process/trajectory.py` 的 `preprocess` 把图像**除以了两次 255**。

**⑥ 没有任何公开指标**

模型 `stroke_extract_prior.onnx` 没有公开的 AP / mIoU 数据，无法知道它处于什么水平。

### 7.3 候选方案对比

| 方案 | 代表 | 公开指标 | 优势 | 劣势 | 适配本项目 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **当前：先验 + Mask R-CNN** | — | 无 | 已在生产运行 | 先验融合粗糙、无基准 | — |
| **可变形配准 + 语义分割** | ExtractNet（AAAI'23） | CCSEDB mIOUm 0.924；RHSEDB 0.917 | 先验配准可学习；含手写数据集 RHSEDB（基于 CASIA-OLHWDB，28080 样本 / 17 人） | 需重新训练；两阶段 | ⭐⭐⭐⭐⭐ |
| **纯实例分割** | CCSE benchmark（`lizhaoliu-Lec/CCSE`） | CCSE-Kai APmask 44.89 / CCSE-HW | 有公开数据集与基准，可直接比较 | **无先验**，交叉笔画易错 | ⭐⭐⭐ |
| **YOLOv8n-seg + CAA + BiFPN** | Mo & Wei 2024 | CCSE-Kai/HW mAP 80.11%，比 Mask R-CNN 高 **19.33** 点 | 一阶段、速度快 | 同上无先验 | ⭐⭐⭐⭐ |
| **超图拓扑 + 双注意力** | HCS-Net（2026） | CCSE-NW mAP50 94.64% / mAP50-95 81.35% | 显式建模笔画间高阶关系，缓解交叉处混淆 | 需训练；实现复杂 | ⭐⭐⭐ |
| **自回归有序笔画实例预测** | arXiv 2609.02251（2026） | 无公开中文数字 | **把笔顺纳入实例生成过程**，而非先分割再排序 | 全新范式，需重训 | ⭐⭐⭐⭐ |
| **离线→在线轨迹恢复** | PEN-Net（ACCV'22） | 中文 AIoU 0.450 / LDTW 3.11 | 直接输出带笔顺的轨迹，跳过实例分割 | 端到端黑盒，**丢失笔画级可解释性** | ⭐⭐ |
| **SAM / Hi-SAM 微调** | Hi-SAM | Total-Text fgIOU 84.86% | 预训练强、标注成本低 | 面向拉丁文字笔画，非汉字笔画实例 | ⭐⭐ |
| **骨架图 + 交叉点分类** | SLD-Vectorization（2025） | 交叉分类合成 95% / 平板 88% / 纸笔 79% | 轻量、可解释、适合细长对象 | 无笔画语义先验 | ⭐⭐⭐ |

### 7.4 推荐路线

```mermaid
flowchart TD
    A["第一步：先测基准<br/>CCSE-HW 上跑当前模型<br/>得到 AP / 笔画数正确率"] --> B["第二步：改先验融合<br/>独立通道 + 可学习配准<br/>参考 ExtractNet 五路输入"]
    B --> C["第三步：换更强骨干<br/>YOLOv8n-seg-CAA-BiFPN<br/>或 HCS-Net"]
    C --> D["可选：自回归有序预测<br/>把笔顺纳入实例生成"]
```

**为什么第一步必须是测基准：**

`StrokeRank` 里的合并/拆分逻辑（`more_process` / `lack_process`）是纯启发式（`JOIN_MASK_IOU_VALUE`、`HARD_STROKE_MAX_DIS`、`HARD_STROKE_JOIN_MIN_SIMI` 等十几个阈值）。如果当前模型的笔画数正确率已经 90%+，那么改进分割的收益有限，重点应转向 `StrokeRank`；如果只有 60%，那么分割是瓶颈，必须先换模型。**这个问题不测就不知道。**

**为什么第二步改先验融合性价比最高：**

不改模型结构、不需要重新标注，只改前处理（`_get_std_color_mat` + 输入组装）。ExtractNet 的消融数据说明先验质量对结果影响极大（0.567 → 0.924），所以改进先验的配准精度是投入产出比最高的一步。

**为什么不建议直接上 PEN-Net 类的端到端轨迹恢复：**

PEN-Net 在中文上 AIoU 0.450、LDTW 3.11，指标很好，但它直接输出整条轨迹，**跳过了笔画实例这一层**。而本项目的核心价值恰恰是笔画级可解释评语（「第三笔的折角角度不对」）——没有笔画实例，评语系统就失去输入。**这是不能放弃的架构约束。**

---

## 八、被浪费的数据：压感和速度

这是**最可惜**的一点。

项目明确是给**点阵笔**用的，`width`（压力）和 `timestamp` 都在数据里。但：

- `timestamp` 只在首尾两点有，中间按 `np.linspace` 均匀补齐——等于**没有速度信息**；
- `width` 只用于渲染笔画粗细和去噪，**完全不参与评分**；
- 所有评测特征（长度、弧度、比例、弯曲度、重心）都是纯几何的。

而书写质量里，**行笔速度曲线**（起笔慢、行笔快、收笔顿）和**压力曲线**（顿笔轻重）是极强的判别信号——硬笔书法教学里「用笔有轻重变化之分」是 CCL 2025 三级标注标准的核心条款之一。有硬件却不用，白白浪费。

### 建议

增加压力 / 速度曲线特征：起笔压力、行笔平均速度、速度变异系数、收笔压力、压力与曲率的耦合（转弯处是否减速）。这些特征的可解释性也很好——「这个折角写得太快，没有顿笔」是教师会说的话。

---

## 九、控笔训练：纯形态学，无旋转无缩放

`trace_control.py` 的做法：骨架化 → 网格搜索平移（`MOVE_HINGE=2` 像素步长，±`max_move_dis`，仅水平和垂直）→ 膨胀后算 IoU。

问题：只补偿平移，不补偿旋转和缩放。控笔训练画的是直线、圆、折线，**旋转恰恰是最常见的偏差**。

而且 `KERNEL_MAT_IOU_RATIO`、`KERNEL_TRACE_IOU_RATIO` 两个常量声明了但没用到，`_get_center` 是死代码。

### 建议

至少加上旋转补偿（用主成分分析或最小外接矩形求主轴角度），或者直接复用 `charmodel.onnx` 的 256 维嵌入做相似度——既然模型已经加载了，不用白不用。

---

## 十、工程与可复现性

这部分严格说不是「算法」，但会影响验证任何算法改动：

- **零测试**。改动任何评分参数都无法回归。
- **无 CI、无基准集、无实验记录**。所有阈值只能靠「拍脑袋 + 看几个样本」。
- **`config.py` 硬编码明文数据库密码**（MySQL `123456`、Mongo `qpznxztest` + 公网 IP），且导入即连接。
- **`eval()` 解析数据**：`resource/__init__.py` 的 `List` / `Dict` 字段和 `core.py` 的 `result = eval(str(result))`。
- **`STD_CHAR_VERSION` 硬编码 + `char_id` 为主键**，导致同一字无法多版本并存。
- **死代码**：`ocr_paddle/` 整个包、`StrokeExtract`（模型文件缺失）、`radical_feature/`（导出但未接入）、`GetStrokesRelation` 里十几个 `_is_*` / `_get_direlat_type` 辅助函数。
- **`gen_copybook/` 六个脚本约 95% 重复**。

---

## 值得肯定的设计

为了不显得全盘否定，几处做得好的地方：

- **笔画级可解释性是真正的护城河。** 端到端孪生网络给你一个 0.71 的分数，你没法告诉学生「第三笔的折角角度不对」——这是本项目最有价值的地方，别为了追 SOTA 丢掉它。
- **先验条件笔画分割**的方向与 AAAI 2023 ExtractNet 一致，不是野路子。
- **缺陷放大权重**（分数越低权重越大）思路正确，只是参数需要标定。
- **评语 `hash_key` 机制**（含 `CORPUS_VERSION`）便于缓存和版本管理。
- **有效性前置拦截**（`IsInvalidWriting`）——写错字、多笔、少笔在评分前就识别并给出原因，比给一个低分更有教学价值。
- **Box-Cox 归一化的想法**本身合理（把有偏的差异量分布拉正），问题只是参数太粗。

---

## 建议的推进顺序

| 阶段 | 做什么 | 为什么先做 |
| :--- | :--- | :--- |
| **0** | 建基准集（字图 + 教师评分 + 评语），冻结；测出当前 PCC / MAE 基线 | 没有它，后面全是盲改 |
| **0** | 修三个确定性缺陷（`nanmin`、统计参数未生效、评语随机） | 零风险，立刻提升正确性 |
| **1** | 权重与 Box-Cox 参数用人类评分拟合；补上笔画位置评价 | 收益最大，改动局限在 `param.py` + `rater.py` |
| **2** | 笔画匹配几何项换 DTW + 学习融合权重 + 空匹配节点 | 解决配对错位与多笔/少笔判不准 |
| **3** | 笔段匹配换序列 DTW，绕开硬门限 | 解决短笔画匹配失败 |
| **4** | 压感 / 速度特征 | 硬件已有，教学价值高 |
| **5** | 笔画提取在 CCSE-HW 上跑基准，改先验融合，再考虑换骨干 | 拍照链路目前完全黑盒 |
| **6** | 拐点检测换成学习模型 | 级联风险最高，放最后 |

---

## 参考文献与项目

### 笔画提取 / 实例分割

| 项目 | 链接 | 关键数据 |
| :--- | :--- | :--- |
| ExtractNet（AAAI 2023） | [`MengLi-l1/StrokeExtraction`](https://github.com/MengLi-l1/StrokeExtraction) | CCSEDB mIOUm 0.924；无先验 0.567 |
| CCSE Benchmark | [`lizhaoliu-Lec/CCSE`](https://github.com/lizhaoliu-Lec/CCSE) | CCSE-Kai / CCSE-HW 数据集；Mask R-CNN APmask 44.89 |
| HCS-Net（2026） | 论文 | CCSE-NW mAP50 94.64% / mAP50-95 81.35% |
| YOLOv8n-seg-CAA-BiFPN（2024） | 论文 | CCSE mAP 80.11%，比 Mask R-CNN 高 19.33 点 |
| 自回归有序笔画实例预测（2026） | [arXiv:2609.02251](https://arxiv.org/abs/2609.02251) | 把笔顺纳入实例生成过程 |
| Hi-SAM | 论文 | Total-Text fgIOU 84.86% |

### 轨迹恢复（离线 → 在线）

| 项目 | 链接 | 关键数据 |
| :--- | :--- | :--- |
| PEN-Net（ACCV 2022） | [`ChenZhounan/PEN-Net`](https://github.com/ChenZhounan/PEN-Net) | 中文 AIoU 0.450 / LDTW 3.11 |
| Trajectory Transformer + GRCA（ICPR 2024） | 论文 | 四个基准 SOTA |
| SET/SORT（ICDAR 2023） | 论文 | 子笔画级 Transformer |
| SLD-Vectorization（2025） | [`tanguymagne/SLD-Vectorization`](https://github.com/tanguymagne/SLD-Vectorization) | 交叉分类：合成 95% / 平板 88% / 纸笔 79% |

### 书写质量评测

| 项目 | 链接 | 关键数据 |
| :--- | :--- | :--- |
| CCL 2025 Task 11 | [`xiaoxiaolu5137/Evaluation-of-the-Quality-of-Chinese-Characters`](https://github.com/xiaoxiaolu5137/Evaluation-of-the-Quality-of-Chinese-Characters) | 1500 训练 / 300 测试，三级标注 |
| CCL25 Task 11 系统报告 | [ACL Anthology](https://aclanthology.org/2025.ccl-2.53/) | Qwen2.5-VL + LoRA：评级 0.76 / 评语 0.52 |
| SiamHCC | [`wrchen2001/SiamHCC`](https://github.com/wrchen2001/SiamHCC) | 3000 样本，DenseNet + 自注意力孪生网络 |
| 硬笔书法孪生 Transformer（2024） | [MDPI Applied Sciences](https://www.mdpi.com/2076-3417/14/5/2051) | VGG16+Transformer：MAE 0.076 / PCC 0.681 |
| TabNet 书法美学（2025） | [J-STAGE](https://www.jstage.jst.go.jp/article/transfun/E108.A/3/E108.A_2024SML0003/_article) | 32 个全局形状特征 + 可解释归因 |

### 笔画匹配

| 方法 | 说明 |
| :--- | :--- |
| BWM / 匈牙利算法（Hsieh 等） | 当前方案的理论基础，二分图最优匹配 |
| DTW-A\*（Mouchère 等） | 多笔画 DTW，用 A\* 降低搜索复杂度 |
| 可微匹配（Sinkhorn / Dual-Softmax） | 端到端训练时的标准做法 |

### 数据资源

| 资源 | 链接 | 说明 |
| :--- | :--- | :--- |
| makemeahanzi | [`skishore/makemeahanzi`](https://github.com/skishore/makemeahanzi) | 开源汉字笔画数据，2.7k stars |
| hanzi-writer | [`chanind/hanzi-writer`](https://github.com/chanind/hanzi-writer) | 笔顺动画，5k stars |
| CASIA-OLHWDB | — | 在线手写数据集，RHSEDB 的来源 |
| CCSEDB / RHSEDB | 见 ExtractNet | 笔画提取标注数据 |
