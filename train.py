"""
训练脚本
使用 PyTorch 训练 FLAN-T5-small 模型进行短文本摘要生成
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import json
from datetime import datetime

from dataset import get_dataloaders


def train_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """
    训练一个 epoch
    
    Args:
        model: T5 模型
        dataloader: 训练数据加载器
        optimizer: 优化器
        scheduler: 学习率调度器
        device: 计算设备
        epoch: 当前 epoch 数
    
    Returns:
        float: 平均训练损失
    """
    model.train()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch_idx, batch in enumerate(progress_bar):
        # 将数据移动到设备
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # 前向传播
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        
        # 更新进度条
        progress_bar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'avg_loss': f'{total_loss / (batch_idx + 1):.4f}'
        })
    
    return total_loss / len(dataloader)


def validate(model, dataloader, device, epoch):
    """
    验证模型
    
    Args:
        model: T5 模型
        dataloader: 验证数据加载器
        device: 计算设备
        epoch: 当前 epoch 数
    
    Returns:
        float: 平均验证损失
    """
    model.eval()
    total_loss = 0
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} [Valid]")
    
    with torch.no_grad():
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            total_loss += loss.item()
            
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'avg_loss': f'{total_loss / len(progress_bar):.4f}'
            })
    
    return total_loss / len(dataloader)


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='训练短文本摘要生成模型')
    parser.add_argument('--model_name', type=str, default='google/flan-t5-small',
                        help='预训练模型名称')
    parser.add_argument('--batch_size', type=int, default=8,
                        help='训练批次大小')
    parser.add_argument('--epochs', type=int, default=3,
                        help='训练轮数')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='学习率')
    parser.add_argument('--warmup_steps', type=int, default=500,
                        help='预热步数')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='权重衰减')
    parser.add_argument('--max_grad_norm', type=float, default=1.0,
                        help='梯度裁剪阈值')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                        help='模型保存目录')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 加载 tokenizer 和模型
    print(f"正在加载模型: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_name)
    model = model.to(device)
    
    # 加载数据
    print("正在加载数据集...")
    train_loader, val_loader, _ = get_dataloaders(
        tokenizer, 
        batch_size=args.batch_size,
        num_workers=0  # Windows 环境下建议设为 0
    )
    
    # 计算总训练步数
    total_steps = len(train_loader) * args.epochs
    
    # 优化器
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器（带预热）
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=total_steps
    )
    
    # 训练记录
    training_history = {
        'config': vars(args),
        'train_losses': [],
        'val_losses': [],
        'best_val_loss': float('inf'),
        'best_epoch': 0
    }
    
    print(f"\n开始训练...")
    print(f"总训练步数: {total_steps}")
    print(f"每轮批次: {len(train_loader)}")
    
    # 训练循环
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*50}")
        
        # 训练
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        
        # 验证
        val_loss = validate(model, val_loader, device, epoch)
        
        # 记录
        training_history['train_losses'].append(train_loss)
        training_history['val_losses'].append(val_loss)
        
        print(f"\nEpoch {epoch} 结果:")
        print(f"  训练损失: {train_loss:.4f}")
        print(f"  验证损失: {val_loss:.4f}")
        
        # 保存最佳模型
        if val_loss < training_history['best_val_loss']:
            training_history['best_val_loss'] = val_loss
            training_history['best_epoch'] = epoch
            
            # 保存模型和 tokenizer
            best_model_path = os.path.join(args.save_dir, 'best_model')
            model.save_pretrained(best_model_path)
            tokenizer.save_pretrained(best_model_path)
            print(f"  ✓ 保存最佳模型到 {best_model_path}")
        
        # 每轮都保存检查点
        checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch}')
        model.save_pretrained(checkpoint_path)
        tokenizer.save_pretrained(checkpoint_path)
    
    # 保存最终模型
    final_model_path = os.path.join(args.save_dir, 'final_model')
    model.save_pretrained(final_model_path)
    tokenizer.save_pretrained(final_model_path)
    
    # 保存训练历史
    history_path = os.path.join(args.save_dir, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(training_history, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*50}")
    print("训练完成!")
    print(f"最佳验证损失: {training_history['best_val_loss']:.4f} (Epoch {training_history['best_epoch']})")
    print(f"模型保存在: {args.save_dir}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
