# 短文本摘要生成项目 (Short Text Summarization)

基于 PyTorch + Hugging Face 实现的短文本摘要生成系统，使用 google/flan-t5-small 模型在 XSum 数据集上进行训练。

## 项目概述

本项目实现了一个端到端的短文本摘要生成系统，能够将一段输入文本压缩成一句简洁的摘要。系统支持：
- 模型训练
- 模型评估（ROUGE 指标）
- 文本摘要推理

## 设计思路

### 1. 数据集选择：XSum

**为什么选择 XSum 数据集？**

XSum（Extreme Summarization）是 BBC 新闻摘要数据集，非常适合短文本摘要任务：

- **任务匹配**：XSum 的任务是从新闻文章生成一句简短摘要，与本项目目标完全一致
- **数据质量**：包含 226,711 篇 BBC 新闻文章和对应的人工撰写摘要
- **摘要特点**：摘要非常简洁（通常 1-2 句话），符合"短文本摘要"要求
- **公开可下载**：通过 Hugging Face `datasets` 库可直接下载

**替代方案对比**：
- CNN/DailyMail：摘要较长（多句子），更适合长文档摘要
- SAMSum：对话摘要，领域特定性强
- 新闻领域数据通用性强，适用于多数短文本摘要场景

### 2. 模型选择：google/flan-t5-small

**为什么选择 flan-t5-small？**

- **T5 架构优势**：统一的文本到文本框架，所有 NLP 任务都可转化为生成任务
- **FLAN 微调**：经过指令微调，泛化能力更强，更适合下游任务
- **模型大小适中**：small 版本（约 60M 参数）在速度和性能间取得平衡
- **多语言支持**：虽然主要在英语上训练，但基础架构支持扩展

### 3. 训练超参数配置

| 参数 | 值 | 说明 |
|------|----|------|
| 学习率 (Learning Rate) | 2e-5 | 微调预训练模型的典型值，避免破坏预训练权重 |
| Batch Size | 8 | 适配大多数 GPU 显存（如 1080Ti/2080Ti） |
| Epochs | 3 | 平衡训练效果和过拟合风险 |
| Warmup Steps | 500 | 学习率预热，稳定训练初期 |
| Weight Decay | 0.01 | L2 正则化，防止过拟合 |
| Max Source Length | 512 | T5 模型标准输入长度 |
| Max Target Length | 64 | 生成摘要的最大长度（约 1-2 句话） |
| Beam Size | 4 | Beam Search 搜索宽度，平衡生成质量和速度 |

### 4. 数据预处理流程

1. **任务前缀添加**：T5 模型需要任务前缀 `"summarize: "` 来识别摘要任务
2. **分词编码**：使用 `AutoTokenizer` 将文本转换为 token IDs
3. **长度截断/填充**：统一序列长度便于批处理
4. **Label 处理**：将 padding token 设为 -100，训练时忽略损失计算

## 项目结构

```
short_text/
├── dataset.py      # 数据处理模块
├── train.py        # 训练脚本
├── eval.py         # 评估脚本
├── infer.py        # 推理脚本
├── output/         # 模型输出目录
│   └── flan-t5-small-xsum/
│       ├── best_model/    # 最佳模型
│       └── logs/          # 训练日志
└── README.md       # 项目文档
```

## 环境依赖

```bash
# 已预装在 yolov11 环境中
torch>=2.0.0
transformers>=4.30.0
datasets>=2.0.0
evaluate>=0.4.0
rouge_score>=0.1.2
numpy>=1.21.0
tqdm>=4.60.0
```

## 使用指南

### 1. 模型训练

```bash
# 基础训练（使用默认参数）
python train.py

# 指定训练参数
python train.py \
    --batch_size 16 \
    --num_epochs 5 \
    --learning_rate 1e-5 \
    --output_dir ./output/my_model

# 强制使用 CPU 训练
python train.py --use_cpu
```

### 2. 模型评估

```bash
# 基础评估（使用测试集前 100 个样本）
python eval.py

# 完整评估（整个测试集）
python eval.py --full_eval

# 指定模型路径
python eval.py --model_path ./output/my_model/best_model

# 显示更多示例
python eval.py --num_samples 200
```

评估指标使用 ROUGE (Recall-Oriented Understudy for Gisting Evaluation)：
- ROUGE-1: unigram 匹配
- ROUGE-2: bigram 匹配  
- ROUGE-L: 最长公共子序列匹配

### 3. 文本摘要推理

```bash
# 运行预定义示例
python infer.py --examples

# 从命令行输入文本
python infer.py --text "The quick brown fox jumps over the lazy dog. This is a classic pangram that contains every letter of the alphabet at least once."

# 从文件读取输入
python infer.py --input_file input.txt

# 保存结果到文件
python infer.py --input_file input.txt --output_file output.txt

# 调整生成参数
python infer.py \
    --examples \
    --max_length 100 \
    --min_length 20 \
    --num_beams 6 \
    --length_penalty 1.2
```

## 训练说明

### 数据规模

为加快训练速度，默认使用：
- 训练集：XSum train 前 5%（约 1 万条）
- 验证集：XSum validation 前 10%（约 1 千条）

如需全量训练，修改 `train.py` 中的 `split` 参数：
```python
train_dataset = load_and_preprocess_dataset(split="train")  # 全量训练
eval_dataset = load_and_preprocess_dataset(split="validation")
```

### 训练时间预估

| 设备 | Batch Size | 训练时间（3 epochs）|
|------|------------|-------------------|
| GPU (RTX 3090) | 16 | ~2 小时 |
| GPU (RTX 2080Ti) | 8 | ~4 小时 |
| CPU (i7-10700) | 4 | ~24 小时 |

## 预期效果

### 基线性能（预训练模型）

在 XSum 测试集上：
- ROUGE-1: ~30-35
- ROUGE-2: ~10-15
- ROUGE-L: ~25-30

### 微调后性能

经过 3 轮微调后可提升：
- ROUGE-1: ~35-40 (+5)
- ROUGE-2: ~15-20 (+5)
- ROUGE-L: ~30-35 (+5)

## 关键代码说明

### dataset.py - 数据处理核心

```python
def preprocess_function(examples):
    # T5 任务前缀是关键！
    inputs = ["summarize: " + doc for doc in examples["document"]]
    model_inputs = tokenizer(inputs, max_length=512, truncation=True, padding=True)
    labels = tokenizer(examples["summary"], max_length=64, truncation=True, padding=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs
```

**注意**：训练和推理时都必须添加 `"summarize: "` 前缀，否则模型行为不一致！

### train.py - 训练配置

```python
training_args = Seq2SeqTrainingArguments(
    predict_with_generate=True,           # 使用生成模式预测
    generation_max_length=64,             # 生成最大长度
    generation_num_beams=4,               # Beam Search
    load_best_model_at_end=True,          # 训练结束加载最佳模型
    fp16=torch.cuda.is_available(),       # 混合精度训练
)
```

### infer.py - 推理生成

```python
outputs = model.generate(
    **inputs,
    max_length=max_length,
    min_length=min_length,
    num_beams=num_beams,
    length_penalty=length_penalty,
    early_stopping=True,
    no_repeat_ngram_size=3,  # 防止生成重复短语
)
```

## 常见问题

### Q1: CUDA out of memory 错误

**解决方法**：
- 减小 `batch_size`
- 启用梯度累积（添加 `gradient_accumulation_steps=4`）
- 使用 CPU 训练（`--use_cpu`）

### Q2: 生成的摘要太短/太长

**调整参数**：
- `--max_length`: 控制最大长度
- `--min_length`: 控制最小长度  
- `--length_penalty`: >1.0 鼓励更长摘要，<1.0 鼓励更短摘要

### Q3: 训练和推理结果差异大

**检查**：
- 确保推理时使用了相同的 `"summarize: "` 前缀
- 确保使用训练保存的模型而非预训练模型
- 检查 `max_length` 和 `num_beams` 参数是否一致

## 扩展方向

1. **数据增强**：使用回译、同义词替换等方法扩充数据
2. **模型集成**：训练多个模型进行集成生成
3. **长文本支持**：使用 LongT5 等支持更长输入的变体
4. **多语言支持**：使用多语言预训练模型（如 mT5）
5. **部署优化**：使用 ONNX/TensorRT 加速推理

## 许可证

MIT
