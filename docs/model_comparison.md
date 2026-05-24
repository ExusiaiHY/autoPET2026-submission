# 开源模型详细对比分析

> 基于 autoPET V 任务需求: 交互式 PET/CT 病灶分割 (click-based, 推理时不更新参数)

---

## 1. 直接相关: autoPET IV 获胜方案

### 1.1 autoPET-interactive (MIC-DKFZ) — autoPET IV Task 1 冠军方案

- **GitHub**: <https://github.com/MIC-DKFZ/autoPET-interactive>
- **论文**: [Towards Interactive Lesion Segmentation in Whole-Body PET/CT with Promptable Models](https://arxiv.org/abs/2508.21680) (2025.08)
- **License**: Apache 2.0

**架构**: nnUNet ResEncL (基于 autoPET III 冠军方案扩展)

**核心发现**:

| 对比项 | Gaussian Kernel | Euclidean Distance Transform (EDT) |
|--------|-----------------|-------------------------------------|
| 编码方式 | click → 3D Gaussian blob | click → 到最近 click 的欧氏距离图 |
| 效果 | 较弱 | **一致性地优于 Gaussian** |
| 超参数 | 需要调 sigma | 无超参数 |

**关键技术点**:
- Click 编码: **EDT (Euclidean Distance Transform) 编码一致优于 Gaussian kernel** — 这是他们系统实验后的结论
- 在线交互模拟: 训练时在线模拟 click 交互过程
- 自定义采样策略: 20% 训练样本使用更多样化的 click 模拟
- 额外数据: 使用了额外 PET/CT 数据集增强泛化
- 最终提交: 两个模型的 ensemble (均使用 EDT 编码)

**直接适用性**: ★★★★★ — 这就是上一届冠军的代码，autoPET V 是其直接延续

---

### 1.2 SW-FastEdit — 专为 PET 设计的交互式分割

- **论文**: [Sliding Window FastEdit: A Framework for Lesion Annotation in Whole-body PET Images](https://arxiv.org/abs/2311.14482)
- **基础**: MONAI Label DeepEdit 框架

**核心特点**:
- 使用滑动窗口策略处理全分辨率 3D PET 体积 (不裁剪/不缩放)
- 在 autoPET 数据集上验证，泛化到 HECKTOR 数据集
- 用户研究: 10 次 click 迭代即可达到高质量预测
- 基于 DynUNet 架构

**直接适用性**: ★★★★☆ — 专门为 PET 设计，滑动窗口策略值得借鉴

---

## 2. Foundation Models (3D 医学图像)

### 2.1 VISTA3D (MONAI/NVIDIA) — CVPR 2025

- **GitHub**: <https://github.com/Project-MONAI/VISTA/tree/main/vista3d>
- **论文**: [VISTA3D: A Unified Segmentation Foundation Model For 3D Medical Imaging](https://arxiv.org/abs/2406.05285)
- **License**: Apache 2.0
- **训练数据**: 11,454 volumes, 127 类解剖结构 + 病灶

**架构**:
```text
              共享 SegResNet Encoder
              /                    \
     Auto Branch              Interactive Branch
  (127 class 自动分割)      (click-based 交互分割)
```

**核心特点**:
- **双分支设计**: 自动分割 + 交互分割共享 encoder
- **3D 原生 click prompt**: 每个 click 影响局部 3D patch
- **零样本交互**: 对未见过的类也能通过 click 分割
- CVPR 2025 Interactive 3D Biomedical Segmentation Challenge 的 baseline
- 完全集成在 MONAI 生态中

**适用性分析**:
- 优势: 原生 3D + click prompt，双分支适合我们的需求 (Step 0 自动 + Step 1+ 交互)
- 劣势: 训练数据以 CT 为主，PET 领域适配需要额外工作
- 适用性: ★★★★☆

---

### 2.2 MedSAM2 — SAM2 的 3D 医学适配

- **GitHub**: <https://github.com/bowang-lab/MedSAM2>
- **论文**: arXiv:2504.03600 (2025.04)
- **License**: Apache 2.0
- **基础模型**: SAM2.1-Tiny

**核心特点**:
- 基于 SAM2.1 架构，适配 CT/MRI/PET 3D 体积和医学视频
- 流式记忆注意力模块 (streaming memory attention): 跨切片/帧保持上下文
- 提供 3D Slicer 插件
- 对病灶分割的改进尤为显著

**适用性分析**:
- 优势: SAM2 原生交互能力，3D 已适配，对病灶分割有优化
- 劣势: 依赖 bounding box prompt (不匹配我们的 click 输入)；8帧记忆库限制；GPU 需求高
- 适用性: ★★★☆☆ — bounding box 依赖是主要障碍

---

### 2.3 SAM-Med3D — 原生 3D SAM

- **GitHub**: <https://github.com/uni-medical/SAM-Med3D>
- **论文**: ECCV BIC 2024 Oral
- **License**: Apache 2.0
- **训练数据**: SA-Med3D-140K (22K 3D images, 143K masks)

**核心特点**:
- 将 SAM 的 2D 组件完全转换为 3D 版本 (3D image encoder + 3D prompt encoder + 3D mask decoder)
- 仅需少量 3D prompt points 即可分割
- SAM-Med3D-turbo: 在 44 个数据集上微调的增强版本

**适用性分析**:
- 优势: 真正的 3D 架构 (非 2.5D)；原生 point prompt
- 劣势: 模型较大；PET 领域数据有限；可能需要较多微调
- 适用性: ★★★☆☆

---

### 2.4 ScribblePrompt — 多模态交互专用

- **GitHub**: <https://github.com/halleewong/ScribblePrompt>
- **论文**: ECCV 2024
- **训练数据**: 65 个医学影像数据集

**核心特点**:
- 支持 clicks + scribbles + bounding boxes 三种交互方式
- 训练了迭代式交互 (iterative scribbles)
- CPU 实时推理

**适用性分析**:
- 优势: 最灵活的交互支持；scribble 模拟算法可复用
- 劣势: **仅 2D** — 需要 3D 适配；不是专为 PET/CT 设计
- 适用性: ★★☆☆☆ — 2D 限制太大，但其 scribble 模拟方法值得参考

---

## 3. 综合对比

| 模型 | 3D 原生 | Click Prompt | PET/CT 验证 | 交互迭代 | 开源代码 | 直接可用性 |
|------|---------|-------------|-------------|----------|----------|-----------|
| **autoPET-interactive** | 3D | EDT 编码 (最优) | autoPET 冠军 | 11步在线模拟 | Apache 2.0 | ★★★★★ |
| **SW-FastEdit** | 3D 滑动窗口 | Gaussian | autoPET 验证 | 10步 | MONAI Label | ★★★★☆ |
| **VISTA3D** | 3D 原生 | 3D click patch | CT 为主 | 支持 | Apache 2.0 | ★★★★☆ |
| **MedSAM2** | 3D (切片流) | 需 bbox | 通用医学 | 支持 | Apache 2.0 | ★★★☆☆ |
| **SAM-Med3D** | 3D 原生 | 3D point | 通用医学 | 支持 | Apache 2.0 | ★★★☆☆ |
| **ScribblePrompt** | 仅 2D | click+scribble | 无 PET | 迭代训练 | MIT | ★★☆☆☆ |

---

## 4. 推荐方案

### 方案 A: autoPET-interactive 为基座，直接优化 (推荐)

```text
autoPET-interactive (nnUNet ResEncL + EDT click encoding)
         │
         ├─ 直接复用: 网络架构、EDT 编码、交互模拟、训练策略
         ├─ 优化点 1: 适配 autoPET V 的 scribble/click JSON 格式
         ├─ 优化点 2: 改进 click 模拟策略 (参考 ScribblePrompt)
         ├─ 优化点 3: 后处理针对 DMM 指标优化
         └─ 优化点 4: 额外数据 (DeepPSMA + Longitudinal CT)
```

- 风险最低，起点最高 (上届冠军代码)
- EDT 编码已经被证明优于 Gaussian — 不需要自己试错
- 预计 3 周出第一个提交

### 方案 B: VISTA3D 双分支架构 + PET/CT 微调

```text
VISTA3D (SegResNet encoder, 双分支)
         │
         ├─ 复用: 共享 encoder + auto/interactive 双分支设计
         ├─ 微调: 在 PET/CT 数据上 fine-tune (特别是 interactive branch)
         ├─ 改造: 将 auto branch 适配为 Step 0 分割
         ├─ 改造: 将 interactive branch 适配为 Step 1+ 优化
         └─ 结合: EDT click 编码 (借鉴 autoPET-interactive)
```

- 更现代的架构 (CVPR 2025)
- 双分支天然适配 "Step 0 自动 + Step 1+ 交互" 的模式
- 但 PET 领域适配需要额外工作，风险中等

### 方案 C: 混合策略 — A 保底 + B 冲刺

```text
Phase 1 (3周): autoPET-interactive → 快速出基线提交
Phase 2 (5周): VISTA3D 微调 → 尝试更高上限
Phase 3 (选优): 对比两者在初步测试集上的分数，选最优方案精调
```

- 始终有保底提交
- 两条路线并行对比
- 最终择优

---

## 5. 关键结论

1. **EDT 编码 > Gaussian 编码** — autoPET IV 冠军的系统实验已证明，不需要重新验证
2. **autoPET-interactive 是最直接的起点** — 它就是为这个任务设计的，且是上届冠军
3. **VISTA3D 的双分支思路有价值** — auto + interactive 分支分离是优雅的设计
4. **MedSAM2/SAM-Med3D 不是最优选择** — bounding box 依赖或 PET 领域差距
