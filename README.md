# 短文本摘要生成项目

基于 PyTorch 和 Hugging Face Transformers 的短文本摘要生成系统，使用 FLAN-T5-small 模型在 CNN/DailyMail 数据集上进行微调。

## 项目结构

```
.
├── dataset.py          # 数据集处理和加载
├── train.py            # 模型训练脚本
├── eval.py             # 模型评估脚本
├── infer.py            # 推理脚本（交互式/批量）
├── README.md           # 项目说明文档
├── checkpoints/        # 模型检查点保存目录
├── evaluation_results.json    # 评估结果
└── inference_results.json     # 推理结果
```

## 环境要求

- Python >= 3.8
- PyTorch
- transformers
- datasets
- rouge-score
- tqdm

使用 `conda yolov11` 环境运行。

## 设计思路

### 1. 数据集选择：CNN/DailyMail

**为什么选择 CNN/DailyMail？**

- **适合短文本摘要任务**：CNN/DailyMail 是最常用的文本摘要数据集之一，包含约 30 万篇新闻文章，每篇文章都有人工撰写的要点式摘要（highlights），非常适合文本摘要生成任务
- **公开可下载**：通过 Hugging Face `datasets` 库可直接加载，无需额外申请或认证
- **数据质量高**：来源于 CNN 和 DailyMail 的新闻文章，语言规范，摘要由人工编写，质量可靠
- **数据规模适中**：训练集约 28 万条，验证集约 1.3 万条，测试集约 1.1 万条，既能训练出有效模型，又不会过于庞大
- **摘要特点**：摘要是要点式（bullet points）形式，包含多个句子，比标题式摘要更丰富

**数据预处理流程**：
- 输入文本最大长度：512 tokens（文章较长）
- 目标摘要最大长度：128 tokens（要点式摘要）
- 过滤空数据和无效数据
- 使用 `-100` 替换 padding token，确保 loss 计算时忽略 padding

### 2. 模型选择：google/flan-t5-small

**为什么选择 FLAN-T5-small？**

- **指令微调优势**：FLAN-T5 是在 T5 基础上进行指令微调的版本，对文本生成任务有更好的理解能力
- **模型规模适中**：small 版本约 7700 万参数，在消费级 GPU 上可训练，推理速度快
- **适合摘要任务**：T5 架构的 encoder-decoder 结构天然适合 seq2seq 任务如摘要生成
- **预训练充分**：在大量文本上预训练，具有良好的语言理解能力

### 3. 训练超参数设计

| 超参数 | 值 | 设计理由 |
|--------|-----|----------|
| Batch Size | 8 | CNN/DailyMail 文章较长，减小 batch size 以适应显存 |
| Learning Rate | 5e-5 | 微调任务的常用学习率，不会破坏预训练权重 |
| Epochs | 3 | CNN/DailyMail 数据量适中，3 轮足以收敛 |
| Warmup Steps | 500 | 稳定训练初期，避免大学习率冲击 |
| Weight Decay | 0.01 | 轻微正则化，防止过拟合 |
| Max Grad Norm | 1.0 | 梯度裁剪，防止梯度爆炸 |
| Optimizer | AdamW | Transformer 微调的标准优化器 |
| Scheduler | Linear with Warmup | 学习率预热后线性衰减 |

### 4. 生成策略

**Beam Search 参数**：
- `num_beams=4`：平衡生成质量和速度
- `no_repeat_ngram_size=2`：避免重复生成相同的 2-gram
- `length_penalty=1.0`：中性长度惩罚
- `early_stopping=True`：达到结束符时提前停止

### 5. 评估指标：ROUGE

使用 ROUGE-1、ROUGE-2、ROUGE-L 评估生成摘要质量：
- **ROUGE-1**：衡量 unigram 重叠，反映内容覆盖度
- **ROUGE-2**：衡量 bigram 重叠，反映流畅度
- **ROUGE-L**：基于最长公共子序列，反映句子结构相似度

## 使用方法

### 1. 训练模型

```bash
python train.py \
    --model_name google/flan-t5-small \
    --batch_size 8 \
    --epochs 3 \
    --lr 5e-5 \
    --save_dir ./checkpoints
```

训练过程中会保存：
- `best_model/`：验证损失最低的模型
- `final_model/`：最终训练完成的模型
- `checkpoint_epoch_*/`：每轮的训练检查点
- `training_history.json`：训练历史记录

### 2. 评估模型

```bash
python eval.py \
    --model_path ./checkpoints/best_model \
    --output_file ./evaluation_results.json \
    --max_samples 1000
```

评估结果包括：
- 平均 ROUGE 分数
- 每个样本的生成结果和分数
- 可视化对比示例

### 3. 推理使用

**交互式模式**（推荐用于测试）：
```bash
python infer.py --mode interactive
```

**单条文本推理**：
```bash
python infer.py --text "你的输入文本在这里"
```

**批量推理**：
```bash
python infer.py \
    --mode batch \
    --input_file ./test_texts.txt \
    --output_file ./inference_results.json
```

## 关键代码说明

### dataset.py

- `CNNDailyMailDataset` 类：封装 Hugging Face 数据集，提供 PyTorch Dataset 接口
- `get_dataloaders` 函数：创建训练/验证/测试数据加载器
- 关键处理：将 padding token 替换为 `-100`，确保 loss 计算正确

### train.py

- `train_epoch`：单轮训练循环，包含梯度裁剪和学习率调度
- `validate`：验证循环，计算验证损失
- 自动保存最佳模型和训练历史

### eval.py

- `generate_summary`：使用 beam search 生成摘要
- `evaluate_model`：批量评估，计算 ROUGE 分数
- 支持限制评估样本数，便于快速测试

### infer.py

- `interactive_mode`：交互式命令行界面
- `batch_inference`：批量处理文件
- 支持多种输入格式（命令行参数、文本文件、JSON 文件）

## 注意事项

1. **显存要求**：由于 CNN/DailyMail 文章较长（512 tokens），batch_size=8 时约需 6-8GB 显存，CPU 训练也可行但较慢
2. **Windows 环境**：数据加载器的 `num_workers` 建议设为 0，避免多进程问题
3. **首次运行**：会自动下载 CNN/DailyMail 数据集和 FLAN-T5-small 模型，需要网络连接
4. **rouge-score**：评估前需要安装 `pip install rouge-score`

## 预期结果

在 CNN/DailyMail 测试集上，微调后的 FLAN-T5-small 预期可达到：
- ROUGE-1: ~35-40
- ROUGE-2: ~15-18
- ROUGE-L: ~30-35

具体分数取决于训练轮数和随机种子。

## 扩展建议

1. **更长训练**：增加 epochs 或使用早停策略
2. **更大模型**：尝试 flan-t5-base 或 flan-t5-large（需要更多显存）
3. **其他数据集**：可替换为 XSum 等更短摘要的数据集
4. **添加前缀**：T5 模型可添加任务前缀如 "summarize: " 提升效果
