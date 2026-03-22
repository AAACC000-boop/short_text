"""
数据集处理模块
使用 CNN/DailyMail 数据集进行短文本摘要任务的训练和评估
"""

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import torch


class CNNDailyMailDataset(Dataset):
    """
    CNN/DailyMail 数据集封装类
    输入为新闻文章，输出为要点式摘要
    """
    def __init__(self, data_split, tokenizer, max_input_length=512, max_target_length=128):
        """
        初始化数据集
        
        Args:
            data_split: 数据集划分 ('train', 'validation', 'test')
            tokenizer: Hugging Face tokenizer
            max_input_length: 输入文本最大长度
            max_target_length: 目标摘要最大长度
        """
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        
        # 加载 CNN/DailyMail 数据集
        # 该数据集包含新闻文章和人工撰写的要点式摘要
        self.dataset = load_dataset("cnn_dailymail", "3.0.0", split=data_split)
        
        # 过滤掉空数据
        self.dataset = self.dataset.filter(
            lambda x: x['article'] is not None 
                      and x['highlights'] is not None
                      and len(x['article'].strip()) > 0
                      and len(x['highlights'].strip()) > 0
        )
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        """
        获取单个样本
        
        Returns:
            dict: 包含 input_ids, attention_mask, labels 的字典
        """
        item = self.dataset[idx]
        
        # 输入：文章正文 (article)
        input_text = item['article']
        # 目标：要点式摘要 (highlights)
        target_text = item['highlights']
        
        # 编码输入文本
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 编码目标文本（labels）
        # 对于 T5 模型，labels 是目标文本的 token ids
        targets = self.tokenizer(
            target_text,
            max_length=self.max_target_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # 将 padding token 替换为 -100，这样在计算 loss 时会被忽略
        labels = targets['input_ids'].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {
            'input_ids': inputs['input_ids'].squeeze(),
            'attention_mask': inputs['attention_mask'].squeeze(),
            'labels': labels,
            'raw_input': input_text,      # 保留原始文本用于评估
            'raw_target': target_text     # 保留原始目标用于评估
        }


def get_dataloaders(tokenizer, batch_size=8, num_workers=0):
    """
    创建训练、验证和测试的数据加载器
    
    Args:
        tokenizer: Hugging Face tokenizer
        batch_size: 批次大小
        num_workers: 数据加载的工作进程数
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # 创建数据集
    train_dataset = CNNDailyMailDataset('train', tokenizer)
    val_dataset = CNNDailyMailDataset('validation', tokenizer)
    test_dataset = CNNDailyMailDataset('test', tokenizer)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def get_raw_dataset_for_eval(split='test'):
    """
    获取原始数据集用于评估（生成 ROUGE 分数等）
    
    Args:
        split: 数据集划分
    
    Returns:
        Dataset: Hugging Face 数据集对象
    """
    dataset = load_dataset("cnn_dailymail", "3.0.0", split=split)
    # 过滤空数据
    dataset = dataset.filter(
        lambda x: x['article'] is not None 
                  and x['highlights'] is not None
                  and len(x['article'].strip()) > 0
                  and len(x['highlights'].strip()) > 0
    )
    return dataset


if __name__ == "__main__":
    # 测试数据集加载
    print("正在加载 tokenizer 和数据集...")
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    
    # 测试训练集（只加载一小部分用于测试）
    print("加载验证集进行测试...")
    val_dataset = CNNDailyMailDataset('validation', tokenizer)
    print(f"验证集大小: {len(val_dataset)}")
    
    # 查看一个样本
    sample = val_dataset[0]
    print("\n样本示例:")
    print(f"输入文本 (前200字符): {sample['raw_input'][:200]}...")
    print(f"目标摘要: {sample['raw_target']}")
    print(f"Input IDs 形状: {sample['input_ids'].shape}")
    print(f"Labels 形状: {sample['labels'].shape}")
    
    # 解码验证
    decoded_input = tokenizer.decode(sample['input_ids'], skip_special_tokens=True)
    # 将 -100 替换为 pad_token_id 再解码
    labels = sample['labels'].clone()
    labels[labels == -100] = tokenizer.pad_token_id
    decoded_label = tokenizer.decode(labels, skip_special_tokens=True)
    
    print(f"\n解码后的输入 (前200字符): {decoded_input[:200]}...")
    print(f"解码后的标签: {decoded_label}")
    print("\n数据集测试通过!")
