# HerbConsensus · 中药处方 Top-5 推荐

给定一条记录的症状集合，从 805 味候选中药中选出 5 味。`consensus` 的历史平台 **F1@5 为 0.2130243412211652**。分数来自比赛提交记录，本地脚本可以核对提交文件和离线实验，无法读取隐藏测试标签或重新计算平台分数。

方法把两种信号结合起来。语义双塔从课程训练交互学习症状与药物的关联。公开药品说明书提供另一组关联统计。遇到课程训练集中少见、测试输入中更常见的症状组合时，模型检查说明书是否也有足够支持，再决定是否提高外部统计的权重。多症状和单症状使用不同的规则。

**先选复现路径**

| 目的 | 起点 | 执行 | 产物 |
|---|---|---|---|
| 本机核对最高分提交 | 已备好的私有 `data/` | `python -m herb predict --check` | `outputs/reference/consensus/submission.csv` |
| 本机重做对照实验 | 同上 | `python -m herb validate` | `outputs/reference/validation.json` |
| 仅检查公开代码 | 纯源码包和基础依赖 | `python -m unittest discover -s tests -v` | 8 个合成数据测试 |
| 从课程数据重训 | 授权课程包、BGE 权重、外部语料 | 按第 3 节准备数据、训练并指定 `--source full` | `runs/full/` 和 `outputs/full/` |
| 整理待发布源码 | 当前项目 | `python package.py` | `outputs/HerbConsensus-source.zip` |

本项目用于算法课程实验。输出仅为竞赛物品编号，不用于临床诊断、处方或用药决策。

## 1. 项目结构与环境

在包含本 README 的目录执行命令。代码通过自身所在位置定位文件，运行时不导入原实验脚本，不需要原项目的目录层级。

```text
HerbConsensus/
├── README.md
├── requirements.txt          # 排序、验证和单元测试
├── requirements-train.txt    # 另含 DuckDB、PyTorch 和 Transformers
├── reproduction.json         # 输入指纹、历史平台分数、提交指纹、验证摘要
├── verify.py                 # 仅用 Python 标准库核验输入
├── package.py                # 按白名单打包源码
├── herb/
│   ├── __main__.py           # 命令行入口
│   ├── data.py               # 校验词表、记录、交互和 ID 顺序，导出 CSV
│   ├── training.py           # BGE 编码、双塔、教师和学生模型
│   ├── leaflets.py           # 提取说明书、成分分组和去重
│   ├── ranking.py            # 分布估计、邻域池化、三套门控规则
│   ├── pipeline.py           # 分层融合、预测、校验和评估入口
│   └── validation.py         # F1@5、最长子集对齐和分组交叉验证
├── tests/test_core.py
├── data/                     # 私有，纯源码包不含此目录
├── models/                   # 可选的本地编码器权重
├── runs/                     # 重训产生的 logits，与参考缓存分开
└── outputs/                  # 提交、验证报告和源码压缩包
```

整理时在 Windows、Python 3.14.5、NumPy 2.4.5、SciPy 1.17.1、scikit-learn 1.8.0 上核验。训练测试使用 PyTorch 2.14.1+cu130 的 CPU 路径，未使用 GPU。依赖文件固定直接依赖版本，PyTorch 的构建后缀由安装源决定。建议单独建环境。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m herb --help
python -m unittest discover -s tests -v
```

Linux 或 macOS 用 `source .venv/bin/activate` 激活。PowerShell 如无法运行激活脚本，可直接用 `.\.venv\Scripts\python.exe` 替换命令中的 `python`。只做快速复现无需安装 PyTorch、DuckDB 或下载任何模型。

## 2. 用私有缓存复现最佳提交

本机整理版已放好必要文件。公开源码包不包含这些缓存，首次从源码运行可直接跳到第 3 节。

```powershell
python verify.py quick
python -m herb predict --source reference --check
python -m herb validate --source reference
```

`reference` 是默认来源。程序读取课程 CSV、`data/leaflets.npz` 以及三组模型的原始分数，重新进行标准化、融合、来源分类、邻域统计、门控和 Top-5 排序。额外的 `holdout.npz` 仅用于验证。之前的提交 CSV 不参与推理。

| 缓存文件，位于 `data/reference/` | 内容 | 原实验产物，便于追溯 |
|---|---|---|
| `champ3.npz` | 3 个监督模型平均分 | `result_champ500/test_logits.npz` |
| `extra5.npz` | 另外 5 个监督模型平均分 | `results/champ500_extra5.npz` |
| `student.npz` | 3 个伪标签学生平均分 | `result_pseudo/test_logits.npz` |
| `holdout.npz` | 训练集留出 10% 的预测 | `results/champ90_val_logits.npz` |

每个 NPZ 有 `uids` 和 `logits` 两个数组。前三个分数矩阵形状均为 `(6753, 805)`，留出矩阵为 `(2701, 805)`。加载时检查用户顺序、维度和有限值。缓存是模型对所有候选的输出，不能用于还原训练权重。

每次预测生成 `literal`、`selective_multi`、`consensus` 三个子目录及 `predictions.json`。`--check` 逐一比对 [reproduction.json](reproduction.json) 中的 SHA-256，任一不一致即以非零状态退出。最佳提交的预期值如下。

```text
fd2097cccb087f99d4fb6ffeb5e7b89dbc4a2c74ef99362be608fbae5378695f
```

CSV 包含表头 `user_id,item_ids` 和 6,753 条记录，按用户编号升序排列。每行有 5 个互异的合法整数，采用紧凑 JSON、UTF-8 BOM 和 CRLF。请直接使用程序输出，电子表格重新保存可能改变字节。`python verify.py` 可进一步核对全部 15 个本地输入，`verify.py quick` 只核对快速预测和验证所用输入。

## 3. 从课程包开始训练

### 3.1 准备输入

安装完整依赖，按下图复制课程包中的五张表和两个 512 维特征文件，保留文件名。课程原包的 `data/` 对应这里的 `data/course/`，其 `features/` 对应这里的 `data/features/`。

```powershell
python -m pip install -r requirements-train.txt
```

```text
data/
├── course/
│   ├── items.csv                 # item_id,herb_name
│   ├── symptoms.csv              # symptom_id,symptom_name
│   ├── user_features.csv         # user_id,symptom_ids，含全部记录
│   ├── train_interactions.csv    # user_id,item_id，只含训练正例
│   └── test.csv                  # user_id,symptom_ids，无测试标签
├── features/
│   ├── herb_bge.npz              # 课程提供
│   ├── symptom_bge.npz           # 课程提供
│   ├── bge_large_herb.npz        # encode 产生
│   └── bge_large_symptom.npz     # encode 产生
├── external/metadata.parquet     # 外部数据快照
└── leaflets.npz                  # prepare 产生
```

```powershell
python verify.py course
```

本项目按该比赛的输入规模校验。共 33,765 条记录，训练 27,012 条，测试 6,753 条，症状词表 390 项，药物词表 805 项。两份词表均从 0 连续编号。记录是一次处方样本，`user_id` 只用于对齐、切分与输出。

### 3.2 生成名称向量

课程提供的 512 维向量来自 `BAAI/bge-small-zh-v1.5`。1024 维向量按原实验使用 [BAAI/bge-large-zh-v1.5](https://huggingface.co/BAAI/bge-large-zh-v1.5)。已有两份大向量的本机目录可以跳过编码。需要重建时，以下两种方式任选其一。

```powershell
# 从模型仓库加载，首次运行需要联网
python -m herb encode

# 或使用事先下载的本地模型
python verify.py model --model models/bge-large-zh-v1.5
python -m herb encode --model models/bge-large-zh-v1.5
```

原实验权重文件 `model.safetensors` 的 SHA-256 为 `74541fa3bddf35c2ed35a7c21542776fb830cde7d372dbe05ca42aa70f2bf904`。其余配置与分词器指纹见 `reproduction.json`。编码时直接输入词表名称，每批 64 个，最大长度 32，取最后一层 CLS 并做 L2 归一化。`encode` 默认覆盖 `data/features/` 下的两份大向量，若只想比较可附加 `--output runs/encoded`。

### 3.3 处理外部说明书

使用 [szk123/chip-2025](https://huggingface.co/datasets/szk123/chip-2025) 的 [default/train 第 0 个 Parquet 文件](https://huggingface.co/api/datasets/szk123/chip-2025/parquet/default/train/0.parquet)。本地已有快照时运行第一条，缺少文件时用第二条自动下载并处理。

```powershell
python -m herb prepare
# 或
python -m herb prepare --download
```

原文件共 59,482,551 字节，SHA-256 为 `76b84d1e3f90752bf92db9f59bdda2f74abf58029e80964a7d8f55180495bcd3`。远端自动转换文件可能更新。程序会拒绝不匹配的版本，复现实验请保留经授权的原快照。外部数据与模型的在线地址用于说明来源，本次验证使用本地文件。

DuckDB 筛选指令以“请给出以下药品的用药说明”开头的 114,197 条样本。提取“成份/成分”和“适应症”，截去辅料等内容，按文本对去重。药名采用长词优先匹配和少量别名映射。每个配方保留 2 至 40 个不同的已识别药物编号，相同成分集合的症状取并集。最终排序只使用症状原词的子串匹配。

最终得到 3,503 个配方，覆盖 205 个症状和 691 味药。`leaflets.npz` 保存二值矩阵 `x`、`y` 和验证分组 `groups`、原快照指纹 `sha256`。扩展症状别名得到的 4,031 个配方只用于复原历史交叉验证的分组边界。

### 3.4 跑通、训练、预测

```powershell
python verify.py training

# 快速检查所有分支、所有种子，每个模型只训练 1 轮
python -m herb train --smoke
python -m herb predict --source smoke

# 正式训练和评估
python -m herb train
python -m herb predict --source full
python -m herb validate --source full
```

**重训后要指定 `--source full`**，否则会读取私有参考缓存。`smoke` 的分数仅供检查流程，预期会显示 `match=False`。完整训练的模型分数保存到 `runs/full/`，需要严格核对字节时再运行 `python -m herb predict --source full --check`。

默认训练共 13 次，含 8 个监督模型、1 个教师、3 个学生和 1 个验证模型。可以单独执行 `python -m herb train --branch champ3`，其余分支名为 `extra5`、`student`、`holdout`。`student` 会先训练教师。预测需要前三个分支，验证还需要 `holdout`。每个分支完成后保存平均 logits，重复执行同一分支会覆盖该分支缓存，没有逐轮断点。正式训练计算量较大，建议先做一轮检查。

## 4. 方法细节

### 4.1 目标与输入

对记录 $u$，真实药物集合为 $G_u$，预测集合为 $P_u$，且 $|P_u|=5$。平台按记录取平均。

$$
\mathrm{F1@5}=\frac{1}{N}\sum_{u=1}^N\frac{2|G_u\cap P_u|}{5+|G_u|}.
$$

预测集合内的顺序不影响这个指标。训练保留完整药物集合。测试输入中 4,428 条只有一个症状，2,325 条有多个症状。将每条记录的症状编号排序后共有 1,663 个不同组合。推理按组合取首条神经分数并计算一次排序，再按映射还原全部用户。统计训练及测试分布时仍保留每条记录的出现次数。

### 4.2 语义双塔与伪标签

输入使用冻结的 512 维和 1024 维名称向量。症状 ID 整体加 1，为填充位保留 0。对每条记录中的有效症状取平均向量。症状塔和药物塔各用一个独立的 `1536 → 256 → ReLU → 32` 网络，两端表示的点积构成 805 个 logits。

每个模型用 `BCEWithLogitsLoss` 训练完整多标签目标。优化器为 Adam，学习率 0.001，批大小 256。训练在 CPU 上采用 4 线程，固定 Python、NumPy、PyTorch 种子，启用确定性算法。每轮用同一个 NumPy 随机数生成器产生新的训练排列。

| 分支 | 输入拼接顺序 | 种子 | 轮数 | 数据 |
|---|---|---|---:|---|
| A · champ3 | small + large | 2026, 7, 123 | 500 | 全训练集 |
| B · extra5 | large + small | 11, 42, 99, 777, 1234 | 500 | 全训练集 |
| 教师 | large + small | 2026 | 300 | 全训练集 |
| C · student | large + small | 2026, 7, 123 | 300 | 训练集加测试输入的伪标签 |
| holdout | large + small | 2026 | 300 | 训练集随机留出 10% 后的其余样本 |

拼接顺序沿用每组历史实现。同一个随机初始化对应的特征位置会随顺序改变。教师对测试输入产生分数，按稳定降序取前 3 味作为硬伪标签。学生重新初始化，用 27,012 条真实训练样本和 6,753 条伪标注样本训练，两类样本按相同权重进入损失。模型没有读取测试处方。

### 4.3 分层融合

A、B、C 分别为组内按种子顺序平均的 float32 logits。`Z` 表示对单条记录的 805 个候选在 float64 下做标准化，分母为总体标准差加 $10^{-12}$。

$$
H=\frac{3Z(A)+5Z(B)}{8},\qquad
P=\frac{Z(A)+Z(C)}{2},\qquad
E=\frac{Z(H)+Z(P)}{2}.
$$

$H$ 对应 `champ8`，$P$ 对应 `pseudo_blend`，$E$ 对应 `e2_b`。A 在两个子集成中都出现。因为中间再次标准化，直接将三组 logits 做一次加权平均会改变结果。进入门控前再按行标准化，标准差下限为 $10^{-8}$，并对分数做单调变换。

$$
S=\sigma\left(3.5\left(Z_{\rm rank}(E)-2.15\right)-1.55\right).
$$

这里 $S$ 是用于融合的有界分数，没有按真实处方概率校准。

### 4.4 从说明书估计药物得分

设 $q$ 是待预测症状集合，$x_i$ 和 $y_i$ 是第 $i$ 个外部配方的症状集合及药物指示向量。令 $m_i=|q\cap x_i|$，$J_i=|q\cap x_i|/|q\cup x_i|$。构造效用向量和相似度核。

$$
U_i=\frac{11y_i}{5+\lVert y_i\rVert_1},\qquad K_i=J_i^2m_i^2.
$$

分母沿用 F1@5 对真实集合大小的依赖，常数 11 用于调整与神经分数融合时的量级。相似度核同时考虑重合比例和共同症状数。

对症状 $j$，记外部支持数为 $n_j$。该症状的药物均值使用 6 个全局均值作为平滑项。再对查询中的各症状按 $w_j=n_j/(n_j+25)$ 加权，得到先验 $B_q$。局部得分用先验平滑。

$$
L_\alpha(q)=\frac{\sum_i K_i U_i+\alpha B_q}{\sum_i K_i+\alpha}.
$$

$\alpha$ 越小，相似配方的影响越强。若外部语料完全不覆盖查询症状，外部权重退回 0，最终使用神经分数。

### 4.5 Consensus 怎样决定外部权重

最终药物得分为 $S+g_q(L_\alpha-S)$。同一条记录的全部药物共用一个门控权重 $g_q$。实现见 [ranking.py](herb/ranking.py) 中的 `Model.scores`。先估计三个信号。

1. **症状频率变化**。按样本数将训练计数缩放到测试规模，对训练和测试的每个症状计数各加 4 后求测试与训练之比。一个查询的 `signal` 取其中最大比率与几何平均比率乘积的平方根。
2. **来源分类**。使用症状二值向量拟合逻辑回归，区分课程训练输入和说明书。按症状数分层，5 个及以上合并，在层内平衡两种来源的总权重。设 `C=0.25`，预测时从 logit 中减去 $\log 3$，得到偏向课程数据的来源分数 `post`。
3. **相似记录密度**。分别对训练、测试和外部记录累加 Jaccard 相似度的四次方，得到 $D_{\rm tr}$、$D_{\rm te}$ 和 $D_{\rm ext}$。重复出现的课程记录按次数计入。测试侧只使用公开的症状输入。

`literal` 的基础权重 $g_0$ 综合频率、来源分类、外部覆盖度及训练与外部的邻域密度。`consensus` 保留这部分，再判断是否加大迁移力度。设 $H_d=3D_{\rm tr}N_{\rm ext}/N_{\rm tr}$，其中 $N$ 表示对应来源的样本数。

$$
r=\frac{D_{\rm ext}+3\,\mathrm{post}}{0.72H_d+D_{\rm ext}+3},
\qquad
\ell=\frac{D_{\rm te}+4\,\mathrm{signal}}{D_{\rm tr}N_{\rm te}/N_{\rm tr}+4}.
$$

$r$ 表示外部相对支持，$\ell$ 表示测试邻域相对于训练邻域的频率提升。令 $a=\mathrm{clip}(1-0.78/\ell,0,0.97)$，再计算

$$
c=\sqrt{\mathrm{clip}(ra,0,1)}\sqrt{\frac{D_{\rm ext}}{D_{\rm ext}+3}}.
$$

| 情况 | 最终门控 $g_q$ | 平滑系数 $\alpha$ |
|---|---|---:|
| `literal`，全部查询 | $g_0$ | 8 |
| `selective_multi` 和 `consensus`，多症状 | $g_0+(1-g_0)c\min(1,2r)$ | 3 |
| `consensus`，单症状且 $r>0.50$、$\ell>1.35$ 同时成立 | $g_0+(1-g_0)c$ | 8 |
| 其余单症状 | $g_0$ | 8 |

单个高频症状可能对应许多记录。对它提高外部权重时同时要求两项证据，可以限制一次误判的影响范围。多症状查询能利用共同出现的症状区分相近配方，因此采用更小的平滑系数。阈值是实验设定，迁移到其他数据时需重新验证。

## 5. 实验结果与报告写法

### 5.1 平台记录

| 方案 | 历史平台 F1@5 | 相对 literal 的集合变化 |
|---|---:|---:|
| 课程参考基线 | 0.17426949091878802 | — |
| 语义与伪标签融合 e2_b | 0.19261875641523835 | — |
| density | 0.20348231613868917 | — |
| literal | 0.20743238438365294 | 0 |
| selective_multi | 0.21225618492766965 | 897 条 |
| **consensus** | **0.2130243412211652** | **1,153 条** |

前 3 行提供历史背景。本仓库导出末 3 行的 CSV。相对课程参考基线，最佳分数绝对增加 0.038755，相对提高约 22.24%。

固定神经分数和外部特征后，先只调整多症状的门控与池化，比分提升 **0.004824**。再加入有条件的单症状门控，额外改变 **256 条**记录，提升 **0.000768**。合计涉及 **544 个不同症状组合**，比 `literal` 提升 **0.005592**。这里按无序 Top-5 集合统计变化，仅交换输出顺序不计入。两个改动的差值反映这组实验的顺序比较，不能据此单独归因于某一个超参数。

### 5.2 两种离线验证

所有数字均为相对 `literal` 的平均 F1@5 **差值**。详细分折结果见运行生成的 `outputs/reference/validation.json`。`official` 指课程训练集的本地留出评估。

| 方案 | 说明书总体 | 完全匹配 | 部分匹配 | 正增益折数 | 课程随机留出 |
|---|---:|---:|---:|---:|---:|
| selective_multi | +0.004775 | +0.005231 | +0.003584 | 29/30 | +0.000124 |
| consensus | +0.008565 | +0.009953 | +0.004941 | 30/30 | −0.000827 |

**说明书分组验证**。先在扩展候选配方上将药物集合 Jaccard 相似度至少 0.70 的配方连边，用连通分量分组，再筛回字面匹配的配方，保留 3,048 个组。用 `GroupKFold` 做 5 折，按 `20261214, 31415, 1729, 89, 103, 515` 六个种子重复。每折只用其余组拟合外部统计和来源分类器。

神经缓存只覆盖公开测试症状组合，因此每条说明书记录对齐到其包含的最长测试症状子集，同长度候选按固定种子打破平局。3,503 条中，2,525 条完全匹配，967 条部分匹配，11 条无可用子集，后者不计分。每轮在可用记录上汇总折外差值，再对六轮求平均。这里的 `rare` 指对应组合在公开测试输入中出现少于 50 次。

**课程训练集留出**。对排序后的训练 ID 用种子 2026 打乱，留出 2,701 条，其余 24,311 条训练单个双塔模型。验证时仍使用公开测试症状估计频率变化。单症状子集差值 −0.001344，多症状子集 +0.000424，整体略降。

**报告中应同时说明两种结果**。分组验证衡量外部配方之间的迁移，课程随机留出偏向训练分布，且使用单个神经模型。两者的评估对象与平台不同。重复 30 折共享数据，不可视作 30 次独立试验。筛选模型时参考了多轮平台反馈，不能将最优历史分数当作独立泛化估计。使用测试输入分布与伪标签属于传导式学习，若部署环境只有单条新输入或其他比赛限制测试输入使用方式，需要重新设计和评估。

### 5.3 本次整理的核验范围

- 在本地快照重新生成说明书特征，重新编码 805 个药名和 390 个症状名。两份 1024 维向量文件与实验存档逐字节一致。
- 用三组存档分数重建完整 `e2_b`，与原矩阵逐元素相等。三份新提交均匹配历史 SHA-256。
- 重跑六轮分组验证及课程留出评估，保留方案对应的 207 个差值与原验证记录逐项一致。
- 所有种子和分支均跑过一轮训练及导出检查。本次整理未从零跑完全部 300/500 轮。更换 CPU、线程数、数学库或 PyTorch 构建可能引入浮点差异，尤其会影响第 5、6 名接近时的选择。

## 6. 常见问题与发布

| 现象 | 检查方法 |
|---|---|
| 找不到 `data/reference/*.npz` | 纯源码包没有私有分数。训练完成后加 `--source full` |
| 无法导入 DuckDB 或 Transformers | 在执行命令的同一 Python 环境安装 `requirements-train.txt` |
| `verify.py` 显示 `DIFF` | 先检查下载版本和文件名。指纹按整个文件计算，重新封装 NPZ 或改变 CSV 换行也可能造成不一致 |
| 正式重训后的哈希不同 | 核对 `verify.py training`、拼接顺序、依赖、线程数和种子，再看 `predictions.json`。保存差异供分析，避免手工改动 CSV |
| 需要追溯历史实现 | `exp22/32/39/46/48` 对应名称编码和双塔，`exp49` 对应融合，`exp63/76/77/78/80/81` 对应数据组织、说明书与排序验证 |

```powershell
python -m unittest discover -s tests -v
python package.py
python -m zipfile -l outputs/HerbConsensus-source.zip
```

`package.py` 只收录列出的源码、README、依赖、测试、校验清单和忽略规则。新增源码时同步更新 `FILES`。本机项目含课程原始数据和预测缓存，**不要直接上传整个工作目录**。`.gitignore` 默认排除 `data/`、`models/`、`runs/`、`outputs/`、环境和常见模型文件。

按照课程对代码和预测文件共享的要求安排公开时间。发布前确认本人代码的授权范围、课程资料的分发条件和第三方数据、模型的使用条款，再选择合适的代码许可证。源码包未代为指定许可证。外部语料仅用于提取公开说明书统计，没有按测试用户编号查找原处方或导入隐藏答案。第三方数据可能存在重复、漏匹配和来源偏差，无法仅凭此流程证明所有外部配方与课程样本完全独立。
