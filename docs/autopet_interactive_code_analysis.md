# autoPET-interactive 代码分析

> 来源: https://github.com/MIC-DKFZ/autoPET-interactive (autoPET IV Task 1 冠军)
> 分析日期: 2026-04-13

---

## 1. 仓库结构

仓库是一个 **修改版的 nnUNetv2 fork** (v2.6.1)，不是独立代码。核心扩展文件:

```
autoPET-interactive/
├── inference.py                          # Docker 推理入口
├── Dockerfile                            # 提交容器 (PyTorch 2.7.1, CUDA 12.6)
├── _model/                               # 模型权重目录 (未提交)
└── nnunetv2/
    ├── architecture/
    │   └── ResidualEncoderUNetOrgan.py   # 双头解码器架构
    ├── training/
    │   ├── nnUNetTrainer/
    │   │   ├── autopetTrainer.py         # 基础 autopet trainer
    │   │   └── variants/interactive/
    │   │       └── autopetTrainerInteractive.py  # 所有交互式变体
    │   └── dataloading/
    │       ├── data_loader_clicks.py     # Click 感知数据加载器
    │       ├── utils.py                  # Click 模拟 + EDT/Gaussian 编码
    │       ├── nnInteractive_clicks.py   # EDT 球体放置 (来自 nnInteractive)
    │       └── nnunet_dataset_multi.py   # Blosc2 多任务数据集
    ├── inference/
    │   └── autopet_predictor.py          # 推理预测器 (含 click 集成)
    ├── preprocessing/preprocessors/
    │   └── autopet_preprocessor.py       # 多任务预处理器
    └── evaluation/
        └── evaluate_predictions_autopet.py
```

---

## 2. 模型架构: ResidualEncoderUNetOrgan

**4 通道输入**: [CT, PET, pos_EDT, neg_EDT]

```python
class ResidualEncoderUNetOrgan(nn.Module):
    """
    双头解码器:
    - seg_layers: 病灶分割 (2 类: 背景 + 肿瘤) — 主任务
    - organ_seg_layers: 器官分割 (11 类) — 辅助任务, 仅训练时使用
    """
    def forward(self, x, organ=False):
        skips = self.encoder(x)
        return self.decoder(skips, organ)
```

- **编码器**: 标准 ResidualEncoder (来自 dynamic_network_architectures)
- **解码器**: 自定义 UNetDecoder，两组分割头
- **ResEncL 配置**: 目标 ~24GB VRAM
  - encoder blocks: (1, 3, 4, 6, 6, 6, ...)
  - decoder blocks: (1, 1, 1, 1, 1, 1, ...)
  - 特征: 32 → 64 → 128 → 256 → 320 → 320
  - InstanceNorm3d + LeakyReLU

---

## 3. EDT (Euclidean Distance Transform) Click 编码

### 核心实现 (nnInteractive_clicks.py)

```python
def build_point(radii, use_distance_transform, binarize):
    """
    构建 EDT 球体 (预计算, LRU 缓存)
    - 创建 3D 球体结构元素
    - 计算 EDT: 球体内每个体素到边界的距离
    - 归一化到 [0, 1]: 中心=1.0, 边界=0.0
    """
    structuring_element = ball(max_radius)
    if use_distance_transform:
        binary = (structuring_element >= 0.5).numpy()
        edt_sphere = distance_transform_edt(binary)
        edt_sphere /= edt_sphere.max()  # 归一化到 [0, 1]
    return edt_sphere

def place_point(position, interaction_map, ...):
    """
    在 click 位置放置 EDT 球体
    - 使用 torch.maximum 合并重叠区域 (取最大值, 非相加)
    - 这意味着靠近的 clicks 保留最强信号
    """
    torch.maximum(interaction_map[slices], strel[...], out=interaction_map[slices])
```

### 关键参数
- **`point_width = 2`**: 最优值 (消融实验确认)
- **归一化**: [0, 1] 范围, 中心最大
- **合并策略**: `torch.maximum` (非相加)
- **两个通道**: 正例 (tumor) EDT + 负例 (background) EDT

### 为什么 EDT 优于 Gaussian

| 特性 | EDT | Gaussian |
|------|-----|----------|
| 归一化 | 自然 [0,1] | 需要调 sigma |
| 边界 | 锐利 | 模糊 |
| 重叠合并 | max (保留最强) | sum (累积膨胀) |
| 超参数 | 仅 radius | sigma 敏感 |

---

## 4. Click 模拟策略

### 策略 1: `simulate_clicks` (基础版, 占 80%)

**正例 clicks (tumor)**:
1. 对 GT label 做连通分量分析
2. 随机采样 `pos_click_budget` 个分量 (最多 10)
3. 对每个分量: 计算 EDT → argmax 得到最内部点作为 click 中心
4. 添加随机扰动 (最多 3 体素), 确保仍在 label 内
5. 若预算未满, 从同一分量的边界采样补充 clicks

**负例 clicks (background)** — ★ 非随机!
1. 计算非肿瘤区域 PET 摄取的 **99.75 百分位**
2. 阈值化找到高摄取背景连通分量 (模拟生理性摄取)
3. 同样的中心 + 边界 click 策略
4. 扰动 3 体素

> **核心设计**: 负例 clicks 不是随机背景, 而是**高 PET 摄取的非病灶区域** — 这正是放射科医生会标记的区域

### 策略 2: `simulate_clicks_advanced` (高级版, 占 20%)

- 使用概率加权采样
- Tumor: EDT 中心 + 随机噪声混合 (edt_weight ∈ [0.4, 0.9])
- Background: 直接从高摄取体素按 PET 强度加权采样

### Click 数量分布

```python
point_sampling_probs = np.log(np.linspace(2, 12, 11))[::-1]
# → 0 clicks 概率最高, 10 clicks 概率最低
```

**这确保了 Step 0 (无 clicks) 的性能**, 因为训练时大部分样本 click 数为 0 或很少。

---

## 5. 训练策略

### 损失函数
- **Dice + CE** 等权重
- Deep Supervision: 权重指数递减 [1, 0.5, 0.25, ...]
- Dice: MemoryEfficientSoftDiceLoss, batch_dice, 不计算背景

### 数据增强 (自定义, 非默认 nnUNet)
1. **Misalign** — 模拟 PET/CT 配准偏移 (旋转 ≤5°, 位移 ≤2 体素, 仅 CT)
2. SpatialTransform — 旋转 (p=0.2), 缩放 0.7-1.4 (p=0.2)
3. GaussianNoise (p=0.1)
4. GaussianBlur (p=0.2)
5. MultiplicativeBrightness (p=0.15)
6. Contrast (p=0.15)
7. SimulateLowResolution (p=0.25)
8. Gamma (p=0.4)
9. Mirror (all axes)

**关键**: Click EDT maps 作为 `regression_target` 通过增强管道, 与图像同步空间变换, 然后拼接到图像上。

### 训练参数
- 1000-2000 epochs
- SGD, 多项式 LR 衰减, 初始 LR = 1e-3
- 梯度裁剪 12 (NoOrgans 变体)
- 混合精度 (autocast)
- 10-fold 训练

### 数据格式
- Blosc2 压缩 ndarray (.b2nd)
- 每个 case 三个文件: image, seg, seg_org

---

## 6. 推理流程

```text
输入: CT.mha + PET.mha + lesion-clicks.json
  │
  ├─ 1. SimpleITK 加载, 堆叠为 2 通道
  ├─ 2. 转 float16 (省内存)
  ├─ 3. nnUNet 预处理 (裁剪, 归一化, 重采样)
  ├─ 4. Click JSON → EDT maps (radius=2)
  ├─ 5. 拼接为 4 通道: [CT, PET, pos_EDT, neg_EDT]
  ├─ 6. 滑动窗口推理 (tile_step=0.5, Gaussian 加权)
  ├─ 7. 10-fold 模型平均
  ├─ 8. 镜像 TTA (所有轴组合)
  └─ 9. 重采样回原始分辨率 → 输出 mask.mha
```

---

## 7. 适配 autoPET V 的关键工作

### 必须做
1. **Click JSON 格式适配**: V 的格式可能与 IV 不同, 需确认
2. **依赖安装**: `edt` (快速 EDT 库), `cc3d` (连通分量)
3. **数据预处理**: 将 nnUNet 格式数据转换为 Blosc2 格式 (或修改代码支持 NIfTI)

### 可选优化
1. **器官辅助标签**: 用 TotalSegmentator 生成, 或跳过辅助任务
2. **Click 模拟**: 可针对 DMM 指标优化 (更关注实例检测)
3. **后处理**: 针对 DMM 添加连通分量过滤
4. **数据扩充**: DeepPSMA + Longitudinal CT

### 获胜变体
最终提交最可能是:
- `autopetTrainerInteractiveClickGen10ptsRatio80_20EDT2_2000ep`
- EDT radius=2, 最多 10 clicks, 80/20 基础/高级模拟比, 2000 epochs
