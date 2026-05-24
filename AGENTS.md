# autoPET 2026 Challenge - Agent 工作指南

## 🎯 项目目标

参加 autoPET V Challenge，开发交互式全身 PET/CT 病灶分割算法。

## 📋 Challenge 关键信息

### 任务类型
- **核心任务**: 交互式病灶分割 (Interactive Lesion Segmentation)
- **输入**: CT (MHA), PET (MHA), Scribbles (JSON)
- **输出**: 病灶分割掩码 (MHA)

### 评估指标
1. **AUC-Dice**: 体素级重叠 (50% 权重)
2. **AUC-DMM**: 实例级检测性能 (50% 权重)

### 提交要求
- Docker 容器格式
- 必须发布方法描述到 ArXiv
- 代码和模型权重需开源 (Apache 2.0/MIT/GPL 等)

## 🗂️ 项目结构约定

```
autoPET2026/
├── data/
│   ├── raw/              # 原始数据，不上传 git
│   │   ├── imagesTr/     # 训练图像 (CT + PET)
│   │   ├── labelsTr/     # 训练标签
│   │   └── metadata/     # 元数据 CSV
│   └── processed/        # 预处理数据，不上传 git
│       ├── nnunet/       # nnUNet 格式数据
│       └── preprocessed/ # 其他预处理数据
├── src/
│   ├── models/           # 模型架构
│   │   ├── unet.py       # UNet 变体
│   │   ├── nnunet.py     # nnUNet 相关
│   │   └── interactive/  # 交互式分割模型
│   ├── data/
│   │   ├── dataset.py    # PyTorch Dataset
│   │   ├── transforms.py # 数据增强
│   │   └── preprocessing.py  # 预处理脚本
│   ├── utils/
│   │   ├── metrics.py    # 评估指标实现
│   │   ├── visualization.py  # 可视化工具
│   │   └── io.py         # 文件 I/O
│   ├── training/
│   │   ├── train.py      # 训练主脚本
│   │   ├── trainer.py    # 训练器类
│   │   └── callbacks.py  # 训练回调
│   └── inference/
│       ├── predict.py    # 推理脚本
│       └── interactive.py # 交互式推理
├── configs/              # YAML/JSON 配置文件
├── notebooks/            # 探索和可视化 notebook
├── scripts/              # 辅助脚本
├── logs/                 # 训练日志
├── outputs/              # 模型检查点和输出
└── submissions/          # Docker 提交文件
```

## 🔧 技术栈

### 核心依赖
- **深度学习框架**: PyTorch / PyTorch Lightning
- **医学图像**: SimpleITK, NiBabel, MONAI
- **数据处理**: NumPy, pandas
- **可视化**: matplotlib, napari (可选)
- **实验跟踪**: Weights & Biases 或 TensorBoard

### 推荐的基线方法
1. **nnUNet**: 目前医学图像分割的 SOTA 基线
2. **SAM/MedSAM**: 用于交互式分割
3. **Scribble-based 方法**: 如 ScribblePrompt, RITM

## 📝 工作日志

工作日志位于 `logs/worklog.md`，记录所有重要决策和进展。

### 日志格式
```markdown
## YYYY-MM-DD - 标题

### 今日任务
- [x] 完成的任务
- [ ] 未完成的任务

### 关键决策
- 决策 1: 说明

### 遇到的问题
- 问题 1: 描述和解决方案

### 下一步计划
1. 计划 1
```

## 🎓 数据理解要点

### FDG 数据集特征
- 患者: 501 人 (黑色素瘤、淋巴瘤、肺癌) + 513 阴性对照
- 年龄分布: 男性 60±16 岁, 女性 58±16 岁
- 扫描仪: 单一 Siemens Biograph mCT

### PSMA 数据集特征
- 患者: 378 人 (前列腺癌)
- 年龄分布: 男性 71±8 岁 (较年长)
- 扫描仪: 三种 (Siemens Biograph 64-4R, mCT Flow 20, GE Discovery 690)

### 数据预处理要点
1. PET 重采样到 CT 分辨率
2. PET 转换为 SUV 单位
3. CT 使用 HU 单位
4. 提交需要 .mha 格式

## 🚀 开发建议

### 第一阶段: 数据准备 (4月)
1. 下载并验证数据
2. 实现数据加载和预处理管道
3. 创建可视化 notebook 理解数据

### 第二阶段: 基线实现 (4-5月)
1. 实现 nnUNet 基线
2. 在训练集上进行交叉验证
3. 理解评估指标

### 第三阶段: 交互式分割 (5-6月)
1. 实现 scribble 模拟器
2. 集成交互式分割机制
3. 优化 AUC-Dice 和 AUC-DMM

### 第四阶段: 优化与提交 (7-8月)
1. 集成测试和 Docker 化
2. 在初步测试集上验证
3. 准备最终提交

## ⚠️ 注意事项

### 数据合规
- 训练数据为 CC-BY-NC 4.0，需正确引用
- 不得将测试集数据用于训练

### 计算资源
- 完整数据集约 120GB
- 训练需要 GPU (推荐 24GB+ VRAM)
- Docker 提交需要兼容的容器环境

### 时间提醒
- **最终截止日期**: 2026-09-01 23:59 (UTC+1)
- 提前准备 Docker 提交，避免最后时刻问题

## 📞 联系方式

- Challenge 邮箱: autopetchallenge@gmail.com
- Challenge 论坛: https://autopet-v.grand-challenge.org/forum/topics/

## 🔗 相关资源

- 评估脚本: https://github.com/lab-midas/autoPETV
- 往届 autoPET 论文和代码
- MONAI 交互式分割教程
