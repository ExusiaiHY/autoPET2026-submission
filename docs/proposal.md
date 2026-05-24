# autoPET V Challenge 项目企划书

> 最后更新: 2026-04-12 | 截止日期: 2026-09-01 23:59 (UTC+1)
>
> 官方 Task 页面: <https://autopet-v.grand-challenge.org/task/>

---

## 1. Challenge 概述

### 1.1 背景

autoPET V 是 MICCAI 2026 的 Grand Challenge，延续 autoPET 系列（I~IV）的发展脉络。前几届分别聚焦于全自动分割、跨域泛化、多示踪剂泛化、人机交互。第五届 (**autoPET V**) 正式将 **交互式全身 PET/CT 病灶分割** 作为核心赛道。

### 1.2 核心任务定义

autoPET V 定义了一个统一任务: **Interactive Lesion Segmentation in Whole-Body PET/CT**。

与前几届的静态全自动分割不同，本届的核心是 **adaptive human-AI interaction** (自适应人机交互)。

算法需要完成两件事:

1. **初始分割** — 生成示踪剂 avid 肿瘤病灶的自动分割
2. **迭代优化** — 基于稀疏修正输入 (sparse corrective scribbles)，在推理阶段逐步改进分割，**不允许重新训练或更新参数**

Challenge 明确评估的是: **算法在收到最少量人工指导时，能多快、多可靠地改进预测** — 这反映了真实临床工作流。

### 1.3 三个核心目标

| 目标 | 说明 |
|------|------|
| **Accurate** | 高质量病灶分割 |
| **Robust** | 跨示踪剂、跨中心、跨采集条件泛化 |
| **Adaptive** | 高效利用人工修正输入 |

### 1.4 允许的方法范围

官方明确允许:

- 所有公开可用的数据和预训练模型 (包括 foundation models)
- 新颖模型架构
- 交互感知 (interaction-aware) 或 prompt-based 方法
- 以数据为中心的方案 (前/后处理)

### 1.5 输入/输出格式

| 方向 | 内容 | 格式 |
|------|------|------|
| 输入 | CT image | `.mha` |
| 输入 | PET image | `.mha` |
| 输入 | Foreground & background lesion clicks | `.json` |
| 输出 | Lesion segmentation mask | `.mha` |

**关键**: 输入的交互信息是 **原始 click 坐标 (JSON)**，不是预编码的 heatmap。如何将 click 坐标编码为模型可用的表示 (Gaussian heatmap / distance map / sparse mask / ...) 是**算法自身的设计决策**。

### 1.6 交互式分割协议

```text
Step 0: 算法接收 CT + PET + (无 clicks)      → 输出初始分割 Pred_0
Step 1: 算法接收 CT + PET + Clicks_1          → 输出更新分割 Pred_1
Step 2: 算法接收 CT + PET + Clicks_1 + Clicks_2 → 输出更新分割 Pred_2
  ...
Step N: 算法接收 CT + PET + Clicks_1..N       → 输出最终分割 Pred_N
```

每一步的修正 scribbles 针对前一步预测的误差区域:

- **False-positive regions** (过分割) → 提供 background clicks
- **False-negative regions** (漏检病灶) → 提供 foreground clicks

所有之前的 clicks 在后续步骤中累积提供。推理全程**不更新模型参数**。

### 1.7 两种评估模式

每个提交自动参与两个类别的评估:

| 类别 | Scribble 来源 | 交互步数 | 特点 |
|------|---------------|----------|------|
| **Category 1: Simulated** | 基于预测误差自动生成 | 固定 | 标准化、可复现 |
| **Category 2: Clinician-Driven** | 真实临床专家标注 | 可变 | 反映临床实用性 |

---

## 2. 评估指标

### 2.1 核心指标

| 指标 | 类型 | 权重 | 说明 |
|------|------|------|------|
| **AUC-Dice** | 体素级 | **50%** | 各交互步骤 Dice Score 的曲线下面积 |
| **AUC-DMM** | 实例级 | **50%** | 各交互步骤 Detection-Matching Metric 的曲线下面积 |

### 2.2 指标详解

**Dice Score (DSC)**
- 预测与真值的体素级重叠度量
- DSC = 2|P ∩ G| / (|P| + |G|)
- 范围 [0, 1]，1 为完美匹配

**Detection-Matching Metric (DMM)**
- 实例级检测性能，基于连通分量的 IoU 匹配
- 衡量算法是否能正确检测到每个独立病灶
- 同时惩罚漏检 (FN) 和误检 (FP)

**辅助指标** (不直接参与排名但重要)
- **FPV (False Positive Volume)**: 与真值无重叠的假阳性连通分量体积
- **FNV (False Negative Volume)**: 与预测无重叠的真值连通分量体积

### 2.3 AUC 计算

对每个交互步骤的指标值，使用梯形法则计算曲线下面积：
- X 轴: 交互步骤 (0, 1, 2, ..., N)
- Y 轴: 对应指标值 (Dice 或 DMM)
- AUC 归一化到 [0, 1]

**这意味着**: 不仅最终分割质量重要，每一步的改进效率同样重要。一个从 Step 0 就表现优秀的算法，即使最终分数相同，AUC 也会更高。

### 2.4 排名公式

```
Final Score = 0.5 × AUC-Dice + 0.5 × AUC-DMM
```

---

## 3. 数据集

### 3.1 主训练数据 (必选)

| 数据集 | 研究数 | 患者数 | 示踪剂 | 格式 | 大小 |
|--------|--------|--------|--------|------|------|
| FDG-PET-CT-Lesions | 1,014 | 900 | FDG | NIfTI (nnUNet) | ~80GB |
| PSMA-PET-CT-Lesions | 597 | 378 | PSMA | NIfTI (nnUNet) | ~40GB |
| **合计** | **1,611** | **1,278** | — | — | **~120GB** |

**FDG 数据集特征**: 黑色素瘤、淋巴瘤、肺癌。501 阳性 + 513 阴性对照。单一扫描仪 (Siemens Biograph mCT)。

**PSMA 数据集特征**: 前列腺癌。三种扫描仪 (Siemens Biograph 64-4R, mCT Flow 20, GE Discovery 690)。患者平均年龄 71±8。

### 3.2 辅助数据 (可选)

| 数据集 | 研究数 | 说明 | 大小 |
|--------|--------|------|------|
| DeepPSMA | 100 | 多中心 PSMA PET/CT | ~22GB |
| Longitudinal CT | 300 | 两个时间点 CT (基线+随访) | ~54GB |

### 3.3 测试集

| 测试集 | 数量 | 来源 | 用途 |
|--------|------|------|------|
| Preliminary | 未公布 | 多中心 | 自我评估 (5月4日起) |
| Final | 200 studies | 4个国际中心 | 最终排名 (7月1日起) |

### 3.4 当前数据下载状态

| 数据集 | 下载来源 | 状态 | 本地位置 |
|--------|----------|------|----------|
| PSMA+FDG (nnUNet) | fdat | psma-fdg-pet-ct-lesions.zip (113GB) 已下载 | data/downloads/fdat/ |
| FDG 单独 | fdat | fdg-pet-ct-lesions.zip (283GB) 已下载 | data/downloads/fdat/ |
| Longitudinal CT | fdat | Longitudinal_CT_v2.zip (48GB) 已下载 | data/downloads/fdat/ |
| DeepPSMA | Zenodo | 5 个 zip (共~22GB) 已下载，部分解压 | data/downloads/deeppsma/ |
| PSMA (DICOM) | TCIA | 352/597 studies (33GB) 部分下载 | data/raw/psma-pet-ct-lesions/ |

**优先行动**: 解压 `psma-fdg-pet-ct-lesions.zip`，这是官方推荐的 nnUNet 格式数据，包含 FDG + PSMA 全部训练数据。

---

## 4. 技术方案

### 4.1 整体架构

```text
  ┌──────────────────────────────────────────────────────────┐
  │                    推理时交互循环                          │
  │                                                          │
  │  CT (.mha) ──┐                                           │
  │  PET (.mha) ─┤                                           │
  │              ▼                                           │
  │     ┌─────────────────┐                                  │
  │     │  Click Encoder  │ ← JSON 坐标 → 空间表示           │
  │     │  (我们的设计)    │   (Gaussian / distance / mask)   │
  │     └────────┬────────┘                                  │
  │              ▼                                           │
  │     ┌─────────────────┐                                  │
  │     │  Segmentation   │ ← 骨干网络 (nnUNet / SAM2 等)    │
  │     │  Network        │   输入: 影像 + 编码后的 clicks    │
  │     └────────┬────────┘                                  │
  │              │                                           │
  │              ▼ Pred_k                                    │
  │     ┌─────────────────┐                                  │
  │     │  误差 → 新 clicks│ ← Category 1: 自动模拟           │
  │     │  (由平台提供)    │   Category 2: 临床医生标注       │
  │     └────────┬────────┘                                  │
  │              │ 累积所有 clicks                            │
  │              └──────→ 回到 Click Encoder (下一步)         │
  │                                                          │
  │  全程不更新模型参数                                       │
  └──────────────────────────────────────────────────────────┘
```

### 4.2 关键设计决策: Click 编码策略

官方输入是 **JSON 格式的 click 坐标**，算法自行决定如何编码。这是核心设计点:

| 编码方案 | 表示形式 | 优势 | 劣势 |
|----------|----------|------|------|
| **3D Gaussian heatmap** | 每个 click 生成 Gaussian blob，累积为 FG/BG 两个通道 | autoPET IV 验证过；空间连续 | 需要调 sigma；远距离信息弱 |
| **Distance transform** | 到最近 click 的欧氏距离图 | 全局空间感知；无超参 | 不区分单个 click 的重要性 |
| **Binary sparse mask** | click 位置 + dilation 生成二值 mask | 最简单直接 | 空间信息稀疏 |
| **Learned encoding** | 将坐标通过小型 MLP/positional encoding 映射 | 最灵活；可端到端训练 | 复杂度高；需要更多数据 |

**推荐策略**: Gaussian heatmap 作为 baseline，distance transform 作为对比实验。

### 4.3 技术选型

| 组件 | 方案 | 理由 |
|------|------|------|
| **骨干网络** | nnUNetv2 (3D full resolution) | 医学图像分割 SOTA 基线，自动配置 |
| **Click 编码** | 3D Gaussian heatmap → 额外输入通道 | 简单有效，可与任意骨干网络组合 |
| **候选: prompt-based** | SAM2 / MedSAM | 原生支持 click/point prompt |
| **候选: scribble 专用** | ScribblePrompt | 专为稀疏标注交互设计 |
| **训练框架** | PyTorch Lightning | 训练管理、多 GPU |
| **医学图像处理** | MONAI + SimpleITK + nibabel | 预处理、增强、IO |
| **实验追踪** | Weights & Biases | 可视化训练过程 |
| **提交** | Docker (nvidia/cuda base) | Challenge 要求 |

### 4.4 方案路线 (确定: A 保底 + B 冲刺)

> 模型对比详见 [docs/model_comparison.md](model_comparison.md)

#### Phase 1 — autoPET-interactive 为基座 (Week 1-3, 保底)

基于 autoPET IV 冠军方案: [MIC-DKFZ/autoPET-interactive](https://github.com/MIC-DKFZ/autoPET-interactive)

- **架构**: nnUNet ResEncL + EDT (Euclidean Distance Transform) click 编码
- **关键**: EDT 编码已被系统实验证明**一致优于 Gaussian kernel** (无需重新验证)
- 直接复用: 网络架构、EDT 编码、在线交互模拟、训练策略
- 适配 autoPET V: JSON click 输入格式、click 模拟策略改进、DMM 后处理
- 扩充数据: DeepPSMA + Longitudinal CT

#### Phase 2 — VISTA3D 双分支微调 (Week 4-8, 冲刺)

基于 CVPR 2025 Foundation Model: [Project-MONAI/VISTA](https://github.com/Project-MONAI/VISTA/tree/main/vista3d)

- **架构**: 共享 SegResNet Encoder + Auto Branch (Step 0) + Interactive Branch (Step 1+)
- 在 PET/CT 数据上 fine-tune，集成 EDT click 编码
- 利用 11,454 CT 预训练权重作为初始化
- 双分支天然匹配 "自动分割 + 交互优化" 的任务结构

#### Phase 3 — 择优精调 (Week 9+)

- 在初步测试集上对比 Phase 1 vs Phase 2 分数
- All-in 最优方案，或 ensemble 两者
- 针对 Category 2 (可变步数) 专项优化

### 4.5 关键技术点

#### Click 模拟器 (训练时)

训练时需要模拟交互过程。基于当前预测的误差区域生成 clicks:

```python
def simulate_clicks(pred, gt, num_fg=3, num_bg=3):
    """模拟一轮交互的 click 生成"""
    fn_region = gt & ~pred   # 漏检区域 → 采样 foreground clicks
    fp_region = pred & ~gt   # 过分割区域 → 采样 background clicks

    fg_clicks = sample_points_from_region(fn_region, n=num_fg)
    bg_clicks = sample_points_from_region(fp_region, n=num_bg)
    return fg_clicks, bg_clicks  # List of (x, y, z) coordinates

def encode_clicks_gaussian(clicks, volume_shape, sigma=5.0):
    """将 click 坐标编码为 3D Gaussian heatmap"""
    heatmap = np.zeros(volume_shape, dtype=np.float32)
    for (x, y, z) in clicks:
        heatmap += gaussian_3d(volume_shape, center=(x, y, z), sigma=sigma)
    return np.clip(heatmap, 0, 1)
```

#### 训练策略

- **随机交互步数**: 每个样本随机选择 k ∈ [0, N]，模拟 k 步后的状态
- **累积 clicks**: 当 k > 0 时，先用当前模型跑 k 轮前向，逐步累积 clicks
- **Loss**: Dice + Cross Entropy，对所有步骤的预测都计算 loss
- **关键**: Step 0 (无 clicks) 的性能直接影响 AUC，因此初始自动分割质量也很重要

---

## 5. 工作环境

### 5.1 硬件需求

| 资源 | 最低要求 | 推荐配置 |
|------|----------|----------|
| **GPU** | 1× 16GB VRAM (RTX 4080) | 1× 24GB+ (RTX 4090 / A6000) |
| **CPU** | 8 cores | 16+ cores |
| **RAM** | 32GB | 64GB+ |
| **存储 (数据)** | 200GB (外接硬盘) | 500GB+ SSD (已有 data 028) |
| **存储 (训练)** | 50GB (本机) | 100GB+ SSD |

### 5.2 软件环境

```
Python >= 3.10
PyTorch >= 2.0 + CUDA 11.8+
MONAI >= 1.3
nnUNetv2
SimpleITK >= 2.3
nibabel >= 5.0
PyTorch Lightning >= 2.0
wandb
Docker + NVIDIA Container Toolkit
```

### 5.3 当前项目架构

```
autoPET2026/                          # 本机 (macOS)
├── data/
│   ├── raw       → [symlink] /Volumes/data 028/.../raw
│   ├── downloads → [symlink] /Volumes/data 028/.../downloads
│   ├── processed → [symlink] /Volumes/data 028/.../processed
│   └── pretrained→ [symlink] /Volumes/data 028/.../pretrained
├── src/
│   ├── data/dataset.py               ✅ 已实现
│   ├── models/                       ❌ 待实现
│   ├── training/                     ❌ 待实现
│   ├── inference/                    ❌ 待实现
│   └── utils/metrics.py             ✅ 已实现
├── configs/default.yaml              ✅ 已配置
├── notebooks/01_data_exploration.ipynb ✅ 模板就绪
├── docs/                             ✅ 本文档
├── logs/
├── outputs/
└── submissions/
```

### 5.4 GPU 训练环境选项

本机 macOS 不适合大规模训练，需要选择 GPU 训练环境：

| 选项 | 费用 | GPU | 说明 |
|------|------|-----|------|
| **本地工作站** | 一次性 | 自有 GPU | 需自行配置 |
| **AutoDL** | ~2-5 元/时 | A100/4090 | 国内云 GPU |
| **Google Colab Pro** | ~$10/月 | T4/A100 | 使用受限 |
| **Lambda Cloud** | ~$1.5/hr | A100 40GB | 按需付费 |
| **学校/实验室** | 免费 | 视情况 | 如有资源 |

---

## 6. 详细时间线与任务拆分

### 总览

```
4月                    5月                    6月                  7月              8月              9月
├──Phase 1──┤├─────Phase 2─────┤├───Phase 3────┤├──Phase 4──┤├──Phase 5──┤├─P6─┤
  数据准备      基线模型开发        交互式分割       集成优化      Docker/测试   最终
  环境搭建      nnUNet 训练        核心开发          精调          提交验证      提交
              ↑                  ↑               ↑                          ↑
           05-04             07-01           07-01                      09-01
           初步测试开放       最终测试开放    最终测试开放                 截止
```

---

### Phase 1: 数据准备与环境搭建 (4/13 — 4/27, 15天)

> 目标: 数据就绪、环境可用、autoPET-interactive 代码跑通

| # | 任务 | 时间 | 天数 | 产出 |
|---|------|------|------|------|
| 1.1 | 解压 psma-fdg-pet-ct-lesions.zip | 4/13-4/14 | 2 | nnUNet 格式训练数据就绪 |
| 1.2 | 解压 DeepPSMA zip 文件 | 4/14-4/15 | 1 | 辅助数据就绪 |
| 1.3 | 验证数据完整性 | 4/15-4/16 | 1 | 数据验证报告 |
| 1.4 | 数据探索 notebook | 4/16-4/18 | 2 | 完成 01_data_exploration.ipynb |
| 1.5 | 配置 GPU 训练环境 | 4/14-4/16 | 2 | 可用的 GPU 环境 |
| 1.6 | Clone autoPET-interactive, 安装依赖 | 4/16-4/18 | 2 | 代码可运行 |
| 1.7 | 阅读理解 autoPET-interactive 代码 | 4/18-4/21 | 3 | 代码理解笔记 |
| 1.8 | 适配数据格式 (V 的 JSON click 输入) | 4/21-4/24 | 3 | 数据管道适配完成 |
| 1.9 | 关注 4/20 数据重发布公告 | 4/20 | — | 确认格式变化 |

**Phase 1 Milestone**: 数据就绪 + autoPET-interactive 代码理解并适配

---

### Phase 2: Track A — autoPET-interactive 基线 (4/28 — 5/25, 28天)

> 目标: 基于冠军方案快速出第一个可提交版本

| # | 任务 | 时间 | 天数 | 产出 |
|---|------|------|------|------|
| 2.1 | nnUNet 数据格式转换 + fingerprint | 4/28-5/1 | 3 | nnUNet plans 就绪 |
| 2.2 | 训练 nnUNet ResEncL + EDT (复现冠军) | 5/1-5/10 | 9 | 基线 checkpoint |
| 2.3 | 扩充训练数据 (DeepPSMA + Longitudinal) | 5/10-5/13 | 3 | 扩充数据集 |
| 2.4 | 改进 click 模拟策略 | 5/13-5/16 | 3 | 更好的在线模拟 |
| 2.5 | 本地评估 (Dice/DMM/AUC) | 5/16-5/18 | 2 | 评估报告 |
| 2.6 | 推理 pipeline + Docker 初版 | 5/18-5/22 | 4 | Docker v1 |
| 2.7 | 提交初步测试集 | 5/22-5/25 | 3 | **首个官方分数** |

**Phase 2 Milestone**: 初步测试集提交成功，Track A 基线分数到手

**关键节点**: 5/4 初步测试集开放

---

### Phase 3: Track B — VISTA3D 冲刺 (5/26 — 6/29, 35天)

> 目标: 探索 VISTA3D 能否超越 Track A

| # | 任务 | 时间 | 天数 | 产出 |
|---|------|------|------|------|
| 3.1 | Clone VISTA3D, 理解双分支架构 | 5/26-5/30 | 4 | 代码理解笔记 |
| 3.2 | PET/CT 数据适配 + EDT click 集成 | 5/30-6/5 | 6 | 适配后的 VISTA3D |
| 3.3 | Fine-tune auto branch (Step 0) | 6/5-6/12 | 7 | Step 0 自动分割模型 |
| 3.4 | Fine-tune interactive branch (Step 1+) | 6/12-6/19 | 7 | 交互优化模型 |
| 3.5 | 端到端评估 + 与 Track A 对比 | 6/19-6/23 | 4 | 对比评估报告 |
| 3.6 | **决策点**: 选定最终方案 | 6/23 | 1 | Track A / B / Ensemble |
| 3.7 | 基于决策深度优化选定方案 | 6/23-6/29 | 6 | 优化版模型 |

**Phase 3 Milestone**: Track A vs B 对比完成，最终路线确定

---

### Phase 4: 精调与最终测试 (6/30 — 7/27, 28天)

> 目标: 模型性能最大化

| # | 任务 | 时间 | 天数 | 产出 |
|---|------|------|------|------|
| 4.1 | 后处理优化 (连通分量/DMM 专项) | 6/30-7/5 | 5 | src/inference/postprocess.py |
| 4.2 | Ensemble 策略 (如两条 track 都有效) | 7/5-7/9 | 4 | ensemble 配置 |
| 4.3 | Category 2 (可变步数) 鲁棒性优化 | 7/9-7/13 | 4 | 适配可变步数 |
| 4.4 | 超参数搜索与精调 | 7/13-7/19 | 6 | 最优配置 |
| 4.5 | 提交最终测试集 | 7/19-7/21 | 2 | **最终测试集分数** |
| 4.6 | 基于反馈迭代改进 | 7/21-7/27 | 6 | 改进版模型 |

**Phase 4 Milestone**: 最终测试集分数达到预期

**关键节点**: 7/1 最终测试集开放

---

### Phase 5: Docker 化与提交验证 (7/28 — 8/24, 28天)

> 目标: 稳定可靠的 Docker 提交，通过所有验证

| # | 任务 | 时间 | 天数 | 产出 |
|---|------|------|------|------|
| 5.1 | Docker 容器生产版开发 | 7/28-8/1 | 4 | Dockerfile + 构建脚本 |
| 5.2 | 容器内推理速度与内存优化 | 8/1-8/5 | 4 | 优化后的推理代码 |
| 5.3 | 本地 Docker 全流程测试 | 8/5-8/8 | 3 | 测试通过报告 |
| 5.4 | 边界情况测试 (空掩码/大体积/多病灶) | 8/8-8/11 | 3 | edge case 测试报告 |
| 5.5 | 提交到 Grand Challenge 平台验证 | 8/11-8/14 | 3 | 平台验证通过 |
| 5.6 | 最终模型重训练 (全量数据) | 8/14-8/21 | 7 | 最终模型权重 |
| 5.7 | 最终 Docker 打包与提交 | 8/21-8/24 | 3 | 最终提交版本 |

**Phase 5 Milestone**: Docker 容器在平台上验证通过

---

### Phase 6: 论文与最终提交 (8/25 — 9/1, 7天)

> 目标: 完成所有提交要求

| # | 任务 | 时间 | 天数 | 产出 |
|---|------|------|------|------|
| 6.1 | 撰写方法描述论文 (ArXiv) | 8/25-8/28 | 3 | ArXiv 预印本 |
| 6.2 | 代码整理与开源 | 8/28-8/30 | 2 | GitHub 公开仓库 |
| 6.3 | 最终提交确认 | 8/30-9/1 | 1 | 确认提交状态 |

**Phase 6 Milestone**: 所有提交材料就绪

**截止: 2026-09-01 23:59 (UTC+1)**

---

## 7. 风险与应对

| 风险 | 影响 | 可能性 | 应对措施 |
|------|------|--------|----------|
| GPU 资源不足 | 训练时间延长 | 中 | 使用云 GPU；优化 batch size；mixed precision |
| nnUNet 训练时间过长 | 延误 Phase 2 | 中 | 减少 fold 数 (5→3)；缩减 epoch |
| 交互式方案效果不佳 | 无法超越基线 | 低 | 保底提交 4-channel nnUNet 基线 |
| Docker 平台兼容性问题 | 提交失败 | 中 | 提前测试；参考往届模板 |
| 数据损坏/不完整 | 训练受阻 | 低 | 已有多份下载；可从源头重新获取 |
| 4/20 数据重新发布后格式变化 | 需要重新预处理 | 中 | 密切关注公告；保持 pipeline 灵活 |

---

## 8. Challenge 规则摘要

来源: <https://autopet-v.grand-challenge.org/rules/>

### 提交要求

- **Docker 容器** — 必须使用官方提供的模板 Docker 容器提交
- **方法描述论文** — 必须使用 **Springer LNCS 格式**，上传到 ArXiv 等预印本平台，链接到最终提交
- **开源** — 代码和训练模型权重必须公开发布 (GitHub 等)，使用许可开源协议 (Apache 2.0 / MIT / GPLv3 / AGPLv3 / MPL 2.0 / BSL 1.0 / Unlicense)
- **双类别参与** — 所有提交自动参与两个评估类别 (Simulated + Clinician-Driven)

### 论文必须包含的内容 (获奖资格要求)

1. Data — 使用的训练和验证数据
2. Data pre-processing and augmentation — 预处理和增强方法
3. Algorithm/model — 算法和模型描述
4. Data post-processing — 后处理方法
5. Training and test parameters — 训练和测试参数
6. Link to public code repository — 公开代码仓库链接
7. Filled out Table 1 — 模板中的标准表格

### 数据与模型

- 训练数据采用 CC-BY-NC 4.0 许可，使用时需在论文中正确引用
- 所有公开数据和预训练模型 (包括 foundation models) 均允许使用
- 官方 baseline 保留排名位置但不获奖金
- 重新提交 baseline 仅在提供数据中心方案 (前/后处理改进) 时具有获奖资格

### 赛后发表

- 组织者将邀请表现最好的团队共同撰写同行评审 journal summary paper
- ArXiv 论文的**第一作者和最后作者**有资格成为 summary paper 的作者
- 参赛者可自行发表论文，无 embargo 时间，但被选中的团队需与组织者协调避免重叠
- 论文中需正确引用 Challenge 和数据集

### 禁止事项

- 组织者所属机构的研究人员不得参赛

---

## 9. 关键资源

### 9.1 官方资源
- Challenge 官网: https://autopet-v.grand-challenge.org/
- 评估脚本: https://github.com/lab-midas/autoPETV
- fdat 数据: https://fdat.uni-tuebingen.de/records/0zs4c-89f12
- Challenge 论坛: https://autopet-v.grand-challenge.org/forum/topics/
- 联系邮箱: autopetchallenge@gmail.com

### 9.2 核心模型代码 (确定使用)
- **Track A: autoPET-interactive**: https://github.com/MIC-DKFZ/autoPET-interactive (autoPET IV 冠军)
- **Track B: VISTA3D**: https://github.com/Project-MONAI/VISTA/tree/main/vista3d (CVPR 2025)
- nnUNet 官方: https://github.com/MIC-DKFZ/nnUNet

### 9.3 参考模型 (参考借鉴)
- SW-FastEdit (PET 滑动窗口): https://arxiv.org/abs/2311.14482
- MedSAM2: https://github.com/bowang-lab/MedSAM2
- SAM-Med3D: https://github.com/uni-medical/SAM-Med3D
- ScribblePrompt (scribble 模拟): https://github.com/halleewong/ScribblePrompt

### 9.4 关键论文
- autoPET-interactive: [Towards Interactive Lesion Segmentation in Whole-Body PET/CT](https://arxiv.org/abs/2508.21680)
- VISTA3D: [A Unified Segmentation Foundation Model](https://arxiv.org/abs/2406.05285) (CVPR 2025)
- autoPET IV Challenge Report: https://arxiv.org/abs/2509.02402
- nnUNet: Isensee et al., Nature Methods 2021
- ScribblePrompt: Wong et al., ECCV 2024

---

## 10. 近期优先行动 (本周)

1. **解压数据** — 将 `psma-fdg-pet-ct-lesions.zip` (113GB) 解压到 `data/processed/nnunet/`
2. **数据验证** — 检查文件结构、数量、格式是否符合 nnUNet 要求
3. **数据探索** — 运行 notebook 查看 CT/PET/标签的分布和特征
4. **GPU 环境** — 确定训练平台并配置环境
5. **关注 4/20 公告** — QIBA 对齐数据重新发布可能影响数据格式
