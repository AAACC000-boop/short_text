import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader

# 模型和tokenizer配置
MODEL_NAME = "google/flan-t5-small"
MAX_SOURCE_LENGTH = 512
MAX_TARGET_LENGTH = 64
BATCH_SIZE = 8

# 初始化tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess_function(examples):
    """
    数据预处理函数：将文本转换为模型输入格式
    对于XSum数据集，输入是document（新闻文章），输出是summary（摘要）
    """
    # T5模型需要任务前缀，摘要任务使用"summarize: "前缀
    inputs = ["summarize: " + doc for doc in examples["document"]]
    
    # 编码输入文本
    model_inputs = tokenizer(
        inputs,
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    
    # 编码目标摘要
    labels = tokenizer(
        examples["summary"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    )
    
    # 将labels加入model_inputs，T5会自动处理label的padding（将padding token设为-100）
    model_inputs["labels"] = labels["input_ids"]
    
    return model_inputs

def load_and_preprocess_dataset(dataset_name="xsum", split="train[:10%]"):
    """
    加载并预处理数据集
    默认使用XSum数据集的10%用于快速训练
    """
    # 加载XSum数据集（BBC新闻摘要数据集）
    dataset = load_dataset(dataset_name, split=split)
    
    # 预处理数据集
    processed_dataset = dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=dataset.column_names,
        desc="Running tokenizer on dataset"
    )
    
    # 设置格式为PyTorch tensor
    processed_dataset.set_format(
        type="torch",
        columns=["input_ids", "attention_mask", "labels"]
    )
    
    return processed_dataset

def create_dataloaders(batch_size=BATCH_SIZE, num_workers=0):
    """
    创建训练、验证和测试的DataLoader
    """
    # 加载不同的数据集分割
    # 使用较小的子集加快训练速度
    train_dataset = load_and_preprocess_dataset(split="train[:5%]")
    eval_dataset = load_and_preprocess_dataset(split="validation[:10%]")
    test_dataset = load_and_preprocess_dataset(split="test[:10%]")
    
    # 创建DataLoader
    train_dataloader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    eval_dataloader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_dataloader, eval_dataloader, test_dataloader

def get_raw_dataset_samples(num_samples=5):
    """
    获取原始数据样本，用于调试和查看数据
    """
    dataset = load_dataset("xsum", split=f"train[:{num_samples}]")
    return dataset

if __name__ == "__main__":
    # 测试数据加载
    print("Testing dataset loading...")
    
    # 查看原始数据样本
    samples = get_raw_dataset_samples(3)
    for i, sample in enumerate(samples):
        print(f"\n=== Sample {i+1} ===")
        print(f"Document: {sample['document'][:200]}...")
        print(f"Summary: {sample['summary']}")
    
    # 测试预处理
    train_loader, eval_loader, test_loader = create_dataloaders(batch_size=2)
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Eval batches: {len(eval_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # 查看一个batch的形状
    batch = next(iter(train_loader))
    print(f"\nInput shape: {batch['input_ids'].shape}")
    print(f"Label shape: {batch['labels'].shape}")
