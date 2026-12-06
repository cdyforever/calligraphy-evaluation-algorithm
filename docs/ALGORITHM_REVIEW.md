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
  - [7.3 为什么实例分割对笔画天然不友好](#73-为什么实例分割对笔画天然不友好)
  - [7.4 候选方案的技术机制](#74-候选方案的技术机制)
  - [7.5 候选方案对比](#75-候选方案对比)
  - [7.6 推荐路线](#76-推荐路线)
- [八、被浪费的数据](#八被浪费的数据压感和速度)
- [九、控笔训练](#九控笔训练纯形态学无旋转无缩放)
- [十、工程与可复现性](#十工程与可复现性)
- [值得肯定的设计](#值得肯定的设计)
- [建议的推进顺序](#建议的推进顺序)
- [附录 A：关键参数速查](#附录-a关键参数速查)
- [附录 B：确定性问题清单](#附录-b确定性问题清单)
- [附录 C：死代码与未接入模块](#附录-c死代码与未接入模块)
- [附录 D：数据集与资源](#附录-d数据集与资源)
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

**③ 输入尺寸约束是硬编码的魔法数字**

```python
resize_ratio = min(112 / min(w, h), 144 / max(w, h))
```

`112` 和 `144` 没有任何注释说明来源。这是典型的「调出来能用就留下了」的参数，换一个笔画提取模型就需要重新摸索。

**④ 介质判断是颜色阈值规则**

`black_zone_median > 235` 判空白、`> 160` 判铅笔、蓝区计数 `> 32` 判蓝笔。这些常量绑定特定纸张和笔，换个场景就失效。

**⑤ `second_extract` 的兜底是穷举碰运气**

试三种形态学操作（闭运算、膨胀、腐蚀、开运算），命中即用：

```python
if img_median < 160:   # 深色笔
    dst_imgs = [morphologyEx(CLOSE, 3×3), dilate(3×3)]
else:                  # 铅笔
    dst_imgs = [Trajectory.infer(user_src), erode(3×3), morphologyEx(process_pencil(...), OPEN)]
```

**⑥ 明确的 bug**

`photo_process/trajectory.py` 的 `preprocess` 把图像**除以了两次 255**。

**⑦ 没有任何公开指标**

模型 `stroke_extract_prior.onnx` 没有公开的 AP / mIoU 数据，无法知道它处于什么水平。

**⑧ NMS 策略是「按分数合并」而非标准抑制**

```python
# 遍历掩码（按分数降序），若另一掩码 IoU > 0.5 且其分数 > 0.5，则并入当前掩码
```

标准 NMS 是「丢弃」高 IoU 的低分框，这里是「并集」。这个设计对交叉笔画其实是**合理的**——两笔交叉处确实应该都占该像素。但 `mask_iou` 用的是 `inter / min(area1, area2)`（分母取小者而非并集），会**系统性高估 IoU**，导致本不该合并的掩码被合并。这可能是 `MASK_IOU_THRESH = 0.5` 这个阈值看起来偏低的原因。

### 7.3 为什么实例分割对笔画天然不友好

这是选型时最该先理解的一点。笔画作为分割对象，几乎踩中了通用实例分割框架的所有弱点。iShape 数据集（irregular shape instance segmentation）专门研究了这类「不规则形状」，其结论可以直接迁移到笔画：

| 笔画的特点 | 通用实例分割的假设 | 后果 |
| :--- | :--- | :--- |
| **极度细长**（长宽比可达 10:1 以上） | 假设目标可被 RoI 框住并 resize 到固定尺寸 | Mask R-CNN 的 RoI pooling 在 resize 时丢失细长目标的细节；YOLO-seg 的原型掩码裁剪到 box 时，细长目标边缘锯齿、甚至被截短 |
| **大量包围盒重叠**（交叉笔画） | NMS 假设「高 IoU = 重复检测」 | 交叉笔画的两个实例 IoU 很高，会被 NMS 误删其中一个 |
| **共享同一中心点**（十、井、米等字） | SOLO / SE 等 center-based 方法靠中心点区分实例 | 中心点相同的实例产生歧义，完全无法区分 |
| **实例中心可能落在掩码外**（弧形笔画如弯钩、斜钩） | 假设中心点在掩码内部 | 中心点匹配失败 |
| **外观高度相似**（几十个「横」长得一样） | embedding-based 方法靠外观区分实例 | 判别性不足，容易混淆 |
| **数量不定且很多**（最多 20+ 笔） | 常见数据集实例数有限 | 密集小实例检测困难 |

iShape 的基准结果印证了这一点——在 iShape-Wire（细长线状）子集上，SOLOv2 的 mask mAP 是 **0.0**，Mask R-CNN 平均只有 14.07（跨六个子集）。论文明确指出三个原因：特征图在大 IoU 时歧义、NMS 误删高 IoU 候选、RoI pooling 丢失细长目标。

**这就是为什么「加先验」是必要的**——纯实例分割（CCSE benchmark 里 Mask R-CNN 的 APmask 只有 44.89）在这个任务上天然吃亏。你的方案用模板字做条件，本质上是绕开了「靠外观区分相似笔画」这个最难的环节，方向完全正确。

### 7.4 候选方案的技术机制

**A. 可变形配准 + 语义分割 —— ExtractNet（AAAI 2023）**

三阶段流水线：

1. **SDNet 笔画配准**：把参考笔画（楷体单笔画）通过结构可变形配准网络对齐到目标字上，得到「这一笔大概在哪」的先验；
2. **SegNet 粗分类**：DeepLabv3 骨干，把 32 种基本笔画归并成 **7 大类**（类别内笔画数尽量均衡、形状尽量相似、类内交叉概率尽量低），做多标签语义分割；
3. **ExtractNet 精提取**：五路输入——目标图、参考笔画变换图、参考分割变换图、SegNet 特征、目标数据，用 **STN Block** 进一步把参考信息配准到目标上，输出单通道笔画掩码。

关键设计：**自适应缩放裁剪**消除笔画尺寸差异（小笔画是难点）；损失按笔画面积的倒数加权，提升小笔画的学习权重。

消融数据（CCSEDB）：SegNet 有先验 0.917 / 无先验 0.735；ExtractNet 有先验 0.924 / 无先验 **0.567**。先验对精提取阶段的影响比粗分类更大。

**可直接借鉴的两点：**
- 7 大类归并替代当前 24 类（`CATEGORY_IDX`）。当前 24 类的粒度过细，「横撇 / 横钩」共用索引 7、「竖折 / 竖弯」共用 21……已经是不自觉地在做归并，但没有系统化，且不平衡（「点」类极少、「横折钩」类很多）；
- 面积倒数加权的损失，解决小笔画被忽略的问题。

**B. 超图拓扑 + 双注意力 —— HCS-Net（2026）**

针对三个具体痛点：细笔画丢失、笔画连续性难以保持、交叉处实例归属歧义。

- **ADMS 骨干**：双注意力协调全局与局部特征，保留细粒度细节并适应尺度变化；
- **HTAM 超图拓扑感知**：用**超图**建模笔画间的高阶结构依赖（超边可以连接两个以上的节点，这是普通图做不到的），专门缓解交叉区域的笔画混淆；
- **LSCD 轻量共享卷积检测头**：实现像素级边界定位。

指标：CCSE-NW 上 mAP50 94.64%、mAP50-95 81.35%。

**价值：** 它直接承认了「交叉处归属歧义」是核心难题，并用超图建模笔画间关系——这和第 7.3 节的判断一致。

**C. 自回归有序笔画实例预测（arXiv 2609.02251，2026）**

这是范式上的改变，值得单独理解。

标准 query-based 实例分割（DETR 系）把目标建模为**无序集合**，所以笔顺只能在实例形成之后由额外模型排序。该论文指出这不对：

> 笔顺推理只能作用于已经形成的笔画实例，无法参与实例形成本身。

它把任务重构为自回归有序预测：

```
p(Y | I) = ∏ p(y_t | I, y_<t)
```

第 t 步的笔画以「已写出的前 t-1 笔」为条件直接生成，每一笔输出 `(掩码, 包围盒, 有效性置信度, 起笔点, 收笔点)`。之后第二阶段再恢复笔画内的连续笔尖运动。两阶段独立训练。

**对本项目的意义：** 当前流程是「先实例分割 → `StrokeRank` 用匈牙利算法重排 → 纠正方向 → 合并拆分」，其中 `StrokeRank` 那一层是纯启发式的补丁。**自回归方案把笔顺作为生成过程的内生约束**，理论上能一次性解决 `StrokeRank` 试图解决的所有问题——这比继续调 `more_process` / `lack_process` 的阈值更有前景。

**D. 骨架图 + 交叉点分类 —— SLD-Vectorization（2025）**

完全不同的思路：不用实例分割，走经典矢量化路线，但用神经网络解决最关键的一步。

1. 二值化 → 区域矢量化 → 得到 medial axis（中轴）图；
2. **中轴图修正**：交叉处理论上应是 4 度节点，但中轴化会产生一簇 3 度节点，需要成对合并；
3. **交叉点分类网络**：ResNet50 判断每个 4 度节点是「交叉」还是「相切」，两种相切配置再按切线连续性消歧；
4. 从端点出发遍历，生成单一参数化曲线。

交叉分类准确率：合成数据 95% / 平板 88% / 纸笔 79%。作者承认合成与真实的差距来自曲线本身而非光栅化——浅角度交叉本身就有歧义。

**对本项目的意义：** 它证明「细长对象的顺序恢复」可以用很轻量的分类网络 + 图遍历解决。而当前项目里 `process_skeleton`（`utils.py`）做的正是图遍历剪枝，用的是纯几何启发式（`get_triplet_angle`、`IGNORE_MAX_RATIO`）。**交叉点分类网络可以直接替换掉这部分启发式**，是一个改动范围小、收益明确的中间方案。

**E. 离线→在线轨迹恢复 —— PEN-Net / Trajectory Transformer**

| 方法 | 机制 | 中文指标 |
| :--- | :--- | :--- |
| PEN-Net（ACCV'22） | 双流 parsing encoder 解析字形结构 + 全局 tracing decoder 克服长序列记忆问题 | AIoU 0.450 / LDTW 3.11 |
| Trajectory Transformer + GRCA（ICPR'24） | 空洞卷积提取多尺度部首特征 + Transformer 建模轨迹序列上下文 | 四个基准 SOTA |
| SET / SORT（ICDAR'23） | 子笔画级 Transformer：先 CNN 推骨架 + 切割，再预测子笔画顺序和笔状态 | IRONOFF 识别率 81.06% |

PEN-Net 还提出了两个评测指标值得注意：**AIoU**（消除笔画粗细影响）和 **LDTW**（长度无关的 DTW，解决轨迹点对齐问题）——这是目前该方向最合理的评测口径。

**对评测环节的用处：** 尽管不建议用它替换笔画分割，但 **AIoU / LDTW 这两个指标可以用在当前项目上**，作为「从图像恢复出的轨迹质量」的度量。目前 `StrokeRank` 的成功与否只能用「笔画数对不对」这个粗指标判断，太粗糙了。

**F. SAM 系 —— Hi-SAM / Char-SAM**

- **Hi-SAM**：把 SAM 参数高效微调成文本笔画分割模型，HierText 上 fgIOU 84.86%。但它分的是**拉丁文字的笔画**（文字的笔画/字/行/段层级），不是汉字的笔画实例，任务定义不同；
- **Char-SAM**：把 SAM 变成低成本标注工具，用字形信息作为视觉提示。

**对本项目的实际价值不在推理，而在标注。** 甲骨文识别项目（P³）就用了 SAM 做细粒度分割来**降低标注成本**，代价是「过分割」——需要额外用重组验证筛选。**如果你要扩充笔画分割的训练数据，SAM 是显著降低标注成本的可行路径**（需要人工复核过分割结果）。

### 7.5 候选方案对比

| 方案 | 代表 | 公开指标 | 优势 | 劣势 | 适配本项目 |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **当前：先验 + Mask R-CNN** | — | 无 | 已在生产运行 | 先验融合粗糙、无基准 | — |
| **可变形配准 + 语义分割** | ExtractNet（AAAI'23） | CCSEDB mIOUm 0.924；RHSEDB 0.917 | 先验配准可学习；含手写数据集 RHSEDB（基于 CASIA-OLHWDB，28080 样本 / 17 人） | 需重新训练；两阶段 | ⭐⭐⭐⭐⭐ |
| **纯实例分割** | CCSE benchmark（`lizhaoliu-Lec/CCSE`） | CCSE-Kai APmask 44.89 / CCSE-HW | 有公开数据集与基准，可直接比较 | **无先验**，交叉笔画易错 | ⭐⭐⭐ |
| **YOLOv8n-seg + CAA + BiFPN** | Mo & Wei 2024 | CCSE-Kai/HW mAP 80.11%，比 Mask R-CNN 高 **19.33** 点 | 一阶段、速度快 | 同上无先验；细长掩码锯齿 | ⭐⭐⭐⭐ |
| **超图拓扑 + 双注意力** | HCS-Net（2026） | CCSE-NW mAP50 94.64% / mAP50-95 81.35% | 显式建模笔画间高阶关系，缓解交叉处混淆 | 需训练；实现复杂 | ⭐⭐⭐ |
| **自回归有序笔画实例预测** | arXiv 2609.02251（2026） | 无公开中文数字 | **把笔顺纳入实例生成过程**，而非先分割再排序 | 全新范式，需重训 | ⭐⭐⭐⭐ |
| **离线→在线轨迹恢复** | PEN-Net（ACCV'22） | 中文 AIoU 0.450 / LDTW 3.11 | 直接输出带笔顺的轨迹，跳过实例分割 | 端到端黑盒，**丢失笔画级可解释性** | ⭐⭐ |
| **SAM / Hi-SAM 微调** | Hi-SAM | Total-Text fgIOU 84.86% | 预训练强、**降低标注成本** | 面向拉丁文字笔画，非汉字笔画实例 | ⭐⭐ |
| **骨架图 + 交叉点分类** | SLD-Vectorization（2025） | 交叉分类合成 95% / 平板 88% / 纸笔 79% | 轻量、可解释、适合细长对象 | 无笔画语义先验 | ⭐⭐⭐ |

### 7.6 推荐路线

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

## 附录 A：关键参数速查

以下参数全部来自源码，**均无来源注释或标定说明**，改动的风险需要靠基准集验证。

### 评分权重（`functions/eval/param.py`）

| 参数 | 值 | 作用 |
| :--- | :---: | :--- |
| `ENSEMBLE_COEF` | 0.10 | 总分：整体 |
| `STRUCTURE_COEF` | 0.40 | 总分：结构 |
| `STROKE_COEF` | 0.30 | 总分：笔画 |
| `STROKE_NUM_COEF` | 0.10 | 总分：笔画数（实际恒为 1） |
| `STROKE_ORDER_COEF` | 0.10 | 总分：笔顺 |
| `COMP_RElATION_COEF` | 0.45 | 结构：部件关系 |
| `COMP_CONTOUR_COEF` | 0.25 | 结构：部件轮廓 |
| `STROKE_REL_COEF` | 0.30 | 结构：笔画关系 |
| `SHAPE_COEF` / `DIS_COEF` / `OVERLAP_COEF` | 0.4 / 0.3 / 0.6 | 轮廓分内部 |
| `SEG_LEN_COEF` / `SEG_CURV_COEF` / `SEG_RADIAN_COEF` | 0.3 / 0.4 / 0.3 | 笔段分内部 |
| `STROKE_LEN_COEF` / `STROKE_TREND_COEF` | 0.2 / 0.4 | 笔画分内部（`STROKE_MV_COEF = 0.4` 未使用） |
| `STROKE_TIP_DISCOUNT_COEF` | 0.025 | 起/落笔多余或缺失各扣 2.5% |
| `PEAK_INCLINE_FACTOR` / `PEAK_FLATTEN_FACTOR` | 0.375 / 1.25 | Box-Cox 后曲线整形 |

### 缺陷放大因子

| 参数 | 值 | 说明 |
| :--- | :---: | :--- |
| `DEFECT_DIM_FACTOR` | 0.3 | 维度 |
| `DEFECT_OBJ_FACTOR` | 0.25 | 部件 |
| `DEFECT_REL_FACTOR` | 0.25 | 部件关系 |
| `DEFECT_STR_FACTOR` | 0.25 | 笔画 |
| `DEFECT_SEG_FACTOR` | 0.25 | 笔段 |
| `DEFECT_ITS_FACTOR` | **2.00** | 笔画间距（唯一 > 1） |
| `BASE_DIM` / `BASE_OBJ` / `BASE_REL` / `BASE_SEG` / `BASE_ITS` | 1 | 平均化基数 |
| `BASE_STR` | **1.5** | 笔画层平均化最强 |

### 评测阈值（`functions/eval/param.py`）

| 参数 | 值 | 作用 |
| :--- | :---: | :--- |
| `CONTOUR_DIST_T` | 0.075 | 轮廓中心偏移（方向自适应阈值基数） |
| `CONTOUR_DELTA_LEN_T` | 0.12 | 轮廓高/宽相对差 |
| `CONTOUR_DELTA_AREA_T` | 0.10 | 轮廓面积相对差 |
| `STRUCT_ADJ_RADIAN_T` | 0.4 | 相邻结构部件连线旋转 |
| `STRUCT_EC_RADIAN_T` | 2.0 | 包围结构**不评价**连线方向（阈值极大，永不触发） |
| `STROKE_DELTA_INTER_DIST_T` | 0.14 | 笔画间**绝对**距离差 |
| `OVERLAP_THRESH` | 0.2 | 凸包 IoU 缺失 |
| `STROKE_DELTA_LEN_T` | 0.15 | 笔画长度相对差 |
| `STROKE_RADIAN_T` | 0.06 | 笔段角度偏差 |
| `STROKE_MIS_DIRECT_RADIAN_T` | 0.25 | 笔段方向错误 |
| `SEG_DELTA_LEN_T` | 0.15 | 笔段长度比例相对差 |
| `CURV_FIT_T` | 0.18 | 弯曲度一致性（小于则一致） |
| `CURV_STATUS_T` | 0.01 | 弯曲状态 |
| `STROKE_POS_*` | 0.2 / 0.25 / 0.125 | **已注释，未启用** |

### 笔段匹配（`functions/algorithm/param.py`）

| 参数 | 值 | 作用 |
| :--- | :---: | :--- |
| `SEG_MATCH_DOT_LEN` | 0.275 | 短笔画（点）长度上限 |
| `SEG_MATCH_MAJOR_LEN` | 0.6 | 主笔段长度下限 |
| `SEG_MATCH_RADI` | 0.225 | 同方向夹角上限 |
| `SEG_MATCH_DELTA_RATIO` | 0.25 | 长度比例差阈值 |

### 拐点检测（`functions/algorithm/param.py`）

| 参数 | 值 |
| :--- | :---: |
| `CORNER_B_SPLINE_K` | 2 |
| `CORNER_GAPS_RAD_T` | `((0.05, 0.75), (0.16, 0.7))` |
| `CORNER_GAP_WAVE` | 0.2 |
| `CORNER_EPS` | 0.035 |
| `CORNER_R_GAP2EPS` | 0.7 |
| `CORNER_R_CANDI` | 1.75 |
| `CORNER_R_FUSE` | 1.42 |
| `CORNER_NPU` | 25 |

### 轨迹预处理（`functions/algorithm/param.py` + `functions/preprocess/param.py`）

| 参数 | 值 | 作用 |
| :--- | :---: | :--- |
| `JOINT_DIS` | 0.008 | 断笔合并距离阈值 |
| `JOINT_PRESS` | 0.2 | 断笔合并压力阈值 |
| `JOINT_PRESS_DIFF` | 0.5 | 断笔合并压力差阈值 |
| `MIN_PRESS_THRESH` | 0.1 | 提笔拖尾切分 |
| `MIN_TRACK_AREA` | 0.01 | 误触丢弃面积 |
| `COVER_RATIO` | 0.85 | 填涂笔画覆盖率 |
| `BURR_PRESS` | 1.25 / 31 | 首尾毛刺压力阈值 |
| `NPU` | 32 | 单位长度重采样点数 |
| `SG_WINDOW` / `SG_RANK` | 7 / 2 | Savitzky-Golay 平滑 |
| `DEFAULT_IMG_SIZE` | (128, 128) | 笔画渲染尺寸 |
| `INIT_IMG_RES` | 1024 | 高质量渲染初始分辨率 |

### 笔画提取（`functions/algorithm/stroke_extract/param.py`）

| 参数 | 值 | 作用 |
| :--- | :---: | :--- |
| `MODEL_SCORE_THRESH` | 0.1 | 实例分数阈值（偏低） |
| `VALID_CHAR_THRESH` | 0.3 | 字形校验余弦阈值 |
| `MASK_SIZE` | 224 | 掩码画布 |
| `MASK_IOU_THRESH` | 0.5 | 掩码合并阈值 |
| `MASK_MIN_AREA` | 4 | 掩码最小面积 |
| `JOIN_MIN_STROKE_LENGTH` | 7 | 短于则丢弃 |
| `JOIN_MASK_IOU_VALUE` | 0.45 | 掩码 IoU 合并 |
| `MAX_CON_DIS` | 0.07 | 首尾距离合并 |
| `HARD_STROKE_MAX_DIS` | 0.15 | 硬合并首尾距离 |
| `HARD_STROKE_JOIN_MIN_SIMI` | 0.7 | 硬合并特征相似度 |
| `IGNORE_LENGTH` / `IGNORE_MAX_RATIO` | 4 / 0.33 | 骨架分支剪枝 |
| `SAMPLE_OPP_MIN` / `MAX` | 4 / 8 | 方向判定重采样点数 |
| `STROKE_MIN_WIDTH` | 3.0 | 最小笔画宽度 |

### 拍照链路（`functions/algorithm/photo_process/param.py`）

| 参数 | 值 | 作用 |
| :--- | :---: | :--- |
| `IMAGE_SIZE` | 224 | 单格透视变换目标尺寸 |
| `VALID_UPPER` | 235 | 空白格判定 |
| `PENCIL_GRAY` | 160 | 铅笔判定 |
| `RED_GAIN*` / `RED_THRESH` | 30 / 20 / 16 / 25 / 165 | 红格线擦除 |
| `MIDDLE_LINE_MAX_WIDTH` | 6 | 米字格中线 |
| `NOISE_MAX_AREA` | 16 | 噪点丢弃 |
| `MIN_VALID_PIXEL` | 128 | 有效墨迹像素下限 |
| `H_W_RATIO_MIN` / `MAX` | 1/15 / 1/3 | 版面块宽高比 |

### 控笔训练（`functions/algorithm/trace_control.py`）

| 参数 | 值 | 状态 |
| :--- | :---: | :--- |
| `MOVE_HINGE` | 2 | 平移搜索步长（像素） |
| `MAX_MOVE_DIS_RATIO` | 0.04 | 最大平移比例 |
| `DILATE_RATIO` | 0.05 | 膨胀比例 |
| `KERNEL_MAT_IOU_RATIO` | 0.3 | **声明未使用** |
| `KERNEL_TRACE_IOU_RATIO` | 0.7 | **声明未使用** |

### 批量汇总（`functions/eval/summarizer.py`）

| 参数 | 值 | 作用 |
| :--- | :---: | :--- |
| `N_TOP` | 5 | 每类取前几条 |
| `N_MIN` | 3 | 共性问题最小样本数 |
| 雷达阈值（笔画数/笔顺） | `[1, 0.90, 0]` | 三档 |
| 雷达阈值（整体/结构/笔画） | `[1, 0.8, 0.6, 0]` | 四档 |
| `n_sent` | 2 | 负向评语最多几条 |

---

## 附录 B：确定性问题清单

以下问题不需要任何算法决策，可以直接修。按确定性程度排序：

| # | 位置 | 问题 | 影响 |
| :-: | :--- | :--- | :--- |
| 1 | `match_segments.py:155` | `get_ratio_mse` 用 `np.nanmin` 而非 mean | 笔段匹配排序错误：两段离谱 + 一段巧合优于三段小偏差 |
| 2 | `eval/rater.py` | `EnsembleContourScore` / `SingleComponentContourScore` 的 `self.statis` 在 `super().__init__()` 之后赋值 | `COMPONENTS_STATIS` 完全不生效，部件与整字共用 `ENSEMBLE_STATIS` |
| 3 | `eval/language/corpus_elem.py` | `DescribeElement.__init__` 用 `random.randint` 选模板 | 同输入不同评语，无法回归测试、无法 A/B |
| 4 | `eval/commentator.py:387` | `ratio_idxes = _find_top_idxes(rotat_attn, ...)` 应为 `ratio_attn` | 笔段长度比例的评论点选取错误 |
| 5 | `photo_process/trajectory.py` | `preprocess` 把图像除以两次 255 | 铅笔照片兜底路径失效 |
| 6 | `functions/eval/rater.py` | `score_to_rank` 未覆盖 `score <= 0.30` | `num_star` 返回 `None` 而非 0 |
| 7 | `core.py:149` | `result = eval(str(result))` 强制可序列化 | 安全风险（代码执行）；脆弱 |
| 8 | `resource/__init__.py` | `List` / `Dict` 字段用 `eval()` 解析 DB 字符串 | 安全风险；`except TypeError` 抓不到 `NameError` |
| 9 | `config.py` | 明文数据库密码 + 公网 IP，导入即连接 | 凭据泄露 |
| 10 | `stroke_extract/match_tracks.py` | `_get_center` 返回 `np.array(y_mean, x_mean)`（第二参数被当作 dtype） | 返回 0 维数组而非二维向量 |
| 11 | `radical_feature/radical_feature.py` | `get_radical_shape_similarity` 用 `np.int`（NumPy ≥1.24 已移除） | 若被调用会抛 `AttributeError`（当前未被调用） |
| 12 | `eval/label.py` vs `eval/param.py` | `SEG_NUM_FOR_STROKE['横折折撇'] = 3` 但系数列表长度为 4 | 段数与系数不一致 |
| 13 | `eval/param.py` / `eval/label.py` | `SEG_MULTI_COEFF` 与 `SEG_CURVATURE_TOLERANCE_COEF_FOR_STROKE` 内容完全重复 | 维护陷阱 |
| 14 | `scripts/check_wd_script.py` 等 | 引用已改名接口 `EvaluateSingleNormWriting`、`ParseSingleNormWriting`、`EvaluatePageWriting` | 三个脚本无法运行 |
| 15 | `scripts/transfer_db_schema_version.py` | 依赖仓库外的 `user_writing_conn` 包 | 无法独立运行 |
| 16 | `check_wd_script.py` | 调用 `self.track_drawer.add_writing_grid(mat)`，`TrackDrawer` 无此方法 | 运行即报错 |
| 17 | `requirements.txt` | 缺少 `aiohttp`（`core.py` 需要） | 安装后导入失败 |
| 18 | `custom_type/page.py` | `PunctuationAlignment['‘'] = ' top'`（含前导空格） | 该标点永远匹配不上 `'top'` |
| 19 | `preprocess/utils.py` | `cluster_strokes_to_cchar` 默认 `eps_ratio=0.25`，`ParseWriting.__init__` 默认 `0.225` | 同一功能两个默认值 |
| 20 | `stroke_extract/param.py` | `SAMPLE_THREE_PTS = 20` 重复定义两次 | 无害但易误改 |

---

## 附录 C：死代码与未接入模块

| 模块 / 符号 | 状态 |
| :--- | :--- |
| `algorithm/ocr_paddle/` 整包 | 无任何调用方；模型 `ppocr_qp.onnx` 未发布 |
| `StrokeExtract`（非 `WithPrior`） | `core.py:32` 已注释；模型 `stroke_extract.onnx` 未发布 |
| `stroke_extract/test_comment.py` | 无调用方，自述「测试用」 |
| `radical_feature/` | `algorithm/__init__.py` 导出但无调用；`write_std_char.py` 写入的 `radical_data` 为 `"[]"`，即便接入也会短路 |
| `GetStrokesRelation._get_direlat_type` / `_is_*` 系列 | 依赖从未构建的 `digraph`，全部不可达 |
| `match_strokes/match.py::_cosine_metric` | 定义后从未调用 |
| `match_strokes/match.py::hausdorff_sd` | 构造后从未使用 |
| `match_strokes/match.py::analyze_photo_match_result` | 无调用方 |
| `stroke_match_model.py::_pad` | `infer` 未调用（调用方需自行保证尺寸） |
| `GetStrokeCurvature.bins` / `min_len` | 声明后从未读取 |
| `check_char_validity.py::_verify_strokes_num` | 未使用 |
| `filter_noise.py::_is_connectable` | 未使用 |
| `trace_control.py::_get_center` | 未使用 |
| `photo_process/box_analyze.py::_get_standard_blocks` / `warp_img` | 未调用；`analyze_blocks` 留有「算法需要验证」注释 |
| `photo_process/textline_analyze.py::find_block_forward/backward` | 调用处已注释 |
| `photo_process/qr_detector.py::enhance_qrzone` / `draw` | 未使用；docstring 仍提 pyzbar（已被 WeChatQRCode 替代） |
| `photo_process/util.py` | `line_area`、`lines_sort_*`、`lines_top_down_refrain`、`lines_contour_inter`、`blocks_argsort_x`、`user_houghline`、`bright_image`、`contour_to_convex`、`rotate_rect_refine`、`lines_near_v`、`nms_lines` 均无调用 |
| `eval/language/corpus_elem.py` | `NegativePero`、`PositiveStrokeRelationPero`、`ListenText` 从未被 Corpus 引用 |
| `eval/label.py::SEG_MULTI_COEFF` | 与 param.py 重复，未被 eval 引用 |
| `functions/utils/label_tools.py` | 只有 docstring，无实现 |
| `custom_type/page.py::to_dmnt` / `to_dms` | 空实现（`pass`） |

---

## 附录 D：数据集与资源

### 笔画提取训练数据

| 数据集 | 规模 | 来源 | 获取 |
| :--- | :--- | :--- | :--- |
| **CCSEDB** | 5000 字 | 书法 + 印刷楷体 + 书法字，笔画数与结构平衡采样；参考数据用楷体单笔画 | ExtractNet 仓库 |
| **RHSEDB** | 28080 条 / 17 人 | 基于 CASIA-OLHWDB 构造，轨迹图线宽归一化到 6px、尺寸 256px；参考数据用楷体骨架 | ExtractNet 仓库 |
| **CCSE-Kai** | 大规模 | 楷体笔画实例分割标注 | `lizhaoliu-Lec/CCSE` |
| **CCSE-HW** | 大规模 | **手写**笔画实例分割标注 | `lizhaoliu-Lec/CCSE` |
| **CCSE-NW** | — | HCS-Net 自建 | 论文 |

**关键判断：** 本项目是**硬笔手写**场景，最贴近的公开数据集是 **RHSEDB** 和 **CCSE-HW**（均基于真实手写）。CCSEDB 和 CCSE-Kai 是楷体/书法，风格差距较大。

### 标准字数据

| 资源 | 说明 |
| :--- | :--- |
| [`skishore/makemeahanzi`](https://github.com/skishore/makemeahanzi) | 开源汉字笔画数据（2.7k stars），含笔顺与笔画轮廓 |
| [`chanind/hanzi-writer`](https://github.com/chanind/hanzi-writer) | 笔顺动画与练习（5k stars），数据源自 makemeahanzi |
| SVG-Strokes（2025） | 907,267 样本，楷书 744,810 + 行书 162,457，按笔画分割并按笔顺排列 |

### 书写质量评测数据

| 数据集 | 规模 | 标注 |
| :--- | :--- | :--- |
| CCL 2025 Task 11 子任务一 | 1500 训练 / 300 测试 | 三级（优秀 / 中等 / 不合格），书法教师标注，224×224 |
| CCL 2025 Task 11 子任务二 | 700 条（600 训练 / 100 测试） | 结构与笔画形态两维度的教师评语 |
| SiamHCC 数据集 | 3000 样本 | 书写质量评分 |
| 硬笔书法孪生 Transformer | 4800 样本 / 6 字 / 100 人 | 10 位评审员打分，共 1200 个人工分数 |

**CCL 2025 的三级标准值得直接引用**——它把「结构比例、重心、匀称度、点画形态、轻重变化」写成了明确条款，正好对应本项目的评测维度，可以作为权重校准的目标定义。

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
| iShape / ASIS | [ishape.github.io](http://ishape.github.io) | 不规则形状实例分割基准；SOLOv2 在 Wire 子集 mAP 0.0，Mask R-CNN 六子集均值 14.07 |

### 轨迹恢复（离线 → 在线）

| 项目 | 链接 | 关键数据 |
| :--- | :--- | :--- |
| PEN-Net（ACCV 2022） | [`ChenZhounan/PEN-Net`](https://github.com/ChenZhounan/PEN-Net) | 中文 AIoU 0.450 / LDTW 3.11；提出 AIoU 与 LDTW 两个指标 |
| Trajectory Transformer + GRCA（ICPR 2024） | 论文 | 四个基准 SOTA |
| SET/SORT（ICDAR 2023） | 论文 | 子笔画级 Transformer；IRONOFF 识别率 81.06% |
| SLD-Vectorization（2025） | [`tanguymagne/SLD-Vectorization`](https://github.com/tanguymagne/SLD-Vectorization) | 交叉分类：合成 95% / 平板 88% / 纸笔 79% |
| 书写顺序恢复（2024） | [arXiv:2406.03194](https://arxiv.org/abs/2406.03194) | 复杂长手写的顺序恢复与评测 |

### 书写质量评测

| 项目 | 链接 | 关键数据 |
| :--- | :--- | :--- |
| CCL 2025 Task 11 | [`xiaoxiaolu5137/Evaluation-of-the-Quality-of-Chinese-Characters`](https://github.com/xiaoxiaolu5137/Evaluation-of-the-Quality-of-Chinese-Characters) | 1500 训练 / 300 测试，三级标注 |
| CCL25 Task 11 系统报告 | [ACL Anthology](https://aclanthology.org/2025.ccl-2.53/) | Qwen2.5-VL + LoRA：评级 0.76 / 评语 0.52 |
| CCL25 Task 11 任务概述 | [ACL Anthology](https://aclanthology.org/2025.ccl-2.54/) | 任务定义与数据集说明 |
| SiamHCC | [`wrchen2001/SiamHCC`](https://github.com/wrchen2001/SiamHCC) | 3000 样本，DenseNet + 自注意力孪生网络 |
| 硬笔书法孪生 Transformer（2024） | [MDPI Applied Sciences](https://www.mdpi.com/2076-3417/14/5/2051) | VGG16+Transformer：MAE 0.076 / PCC 0.681 |
| TabNet 书法美学（2025） | [J-STAGE](https://www.jstage.jst.go.jp/article/transfun/E108.A/3/E108.A_2024SML0003/_article) | 32 个全局形状特征 + 可解释归因 |
| 深度笔画提取的书法评测（2023） | [doi:10.23977/acss.2023.071014](https://doi.org/10.23977/acss.2023.071014) | 整字 / 部件 / 单笔画三级评测，BiConvExtractNet |
| SSRSE 单笔画区域相似度（2024） | [doi:10.1117/12.3049017](https://doi.org/10.1117/12.3049017) | 起笔 / 行笔 / 转折 / 收笔四区域 + Hu 不变矩 |

### 笔画匹配

| 方法 | 说明 |
| :--- | :--- |
| BWM / 匈牙利算法（Hsieh 等） | 当前方案的理论基础，二分图最优匹配 |
| DTW-A\*（Mouchère 等） | 多笔画 DTW，用 A\* 降低搜索复杂度 |
| 原型对齐（Alon 等，ICDAR'05） | 用 DTW / 匈牙利对齐到少量原型做识别 |
| 可微匹配（Sinkhorn / Dual-Softmax） | 端到端训练时的标准做法 |

### 数据资源

| 资源 | 链接 | 说明 |
| :--- | :--- | :--- |
| makemeahanzi | [`skishore/makemeahanzi`](https://github.com/skishore/makemeahanzi) | 开源汉字笔画数据，2.7k stars |
| hanzi-writer | [`chanind/hanzi-writer`](https://github.com/chanind/hanzi-writer) | 笔顺动画，5k stars |
| CASIA-OLHWDB | — | 在线手写数据集，RHSEDB 的来源 |
| CCSEDB / RHSEDB | 见 ExtractNet | 笔画提取标注数据 |
| SVG-Strokes | 见 LVGM 论文 | 907,267 样本矢量笔画数据 |
