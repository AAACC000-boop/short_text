"""
推理脚本
使用训练好的模型为输入文本生成摘要
支持单条文本推理和批量文件推理
"""

import os
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import json


def load_model(model_path, device):
    """
    加载模型和 tokenizer
    
    Args:
        model_path: 模型路径
        device: 计算设备
    
    Returns:
        tuple: (model, tokenizer)
    """
    print(f"正在加载模型: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    model = model.to(device)
    model.eval()
    return model, tokenizer


def generate_summary(
    model, 
    tokenizer, 
    text, 
    device, 
    max_length=32, 
    num_beams=4,
    no_repeat_ngram_size=2,
    length_penalty=1.0,
    early_stopping=True
):
    """
    为输入文本生成摘要
    
    Args:
        model: T5 模型
        tokenizer: tokenizer
        text: 输入文本
        device: 计算设备
        max_length: 生成摘要的最大长度
        num_beams: beam search 的 beam 数量
        no_repeat_ngram_size: 禁止重复的 n-gram 大小
        length_penalty: 长度惩罚系数
        early_stopping: 是否提前停止
    
    Returns:
        str: 生成的摘要
    """
    # 清理输入文本
    text = text.strip()
    if not text:
        return ""
    
    # 编码输入
    inputs = tokenizer(
        text,
        max_length=128,
        truncation=True,
        return_tensors='pt',
        padding=True
    )
    
    input_ids = inputs['input_ids'].to(device)
    attention_mask = inputs['attention_mask'].to(device)
    
    # 生成摘要
    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=early_stopping,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty
        )
    
    # 解码生成的摘要
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary.strip()


def interactive_mode(model, tokenizer, device):
    """
    交互式推理模式
    
    Args:
        model: T5 模型
        tokenizer: tokenizer
        device: 计算设备
    """
    print("\n" + "="*80)
    print("交互式摘要生成模式")
    print("="*80)
    print("请输入文本（输入 'quit' 或 'exit' 退出）:\n")
    
    while True:
        try:
            # 读取多行输入
            lines = []
            print("> ", end="")
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
                print("... ", end="")
            
            text = " ".join(lines).strip()
            
            if text.lower() in ['quit', 'exit', 'q']:
                print("再见!")
                break
            
            if not text:
                continue
            
            # 生成摘要
            summary = generate_summary(model, tokenizer, text, device)
            
            print("\n" + "-"*80)
            print(f"输入文本: {text[:200]}{'...' if len(text) > 200 else ''}")
            print(f"生成摘要: {summary}")
            print("-"*80 + "\n")
            
        except KeyboardInterrupt:
            print("\n再见!")
            break
        except Exception as e:
            print(f"错误: {e}")


def batch_inference(model, tokenizer, input_file, output_file, device):
    """
    批量推理模式
    
    Args:
        model: T5 模型
        tokenizer: tokenizer
        input_file: 输入文件路径（每行一个文本或 JSON 文件）
        output_file: 输出文件路径
        device: 计算设备
    """
    print(f"正在处理文件: {input_file}")
    
    # 读取输入文件
    if input_file.endswith('.json'):
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                texts = [item['text'] if isinstance(item, dict) else item for item in data]
            else:
                texts = [data['text']] if isinstance(data, dict) else [str(data)]
    else:
        with open(input_file, 'r', encoding='utf-8') as f:
            texts = [line.strip() for line in f if line.strip()]
    
    print(f"共 {len(texts)} 条文本需要处理")
    
    # 生成摘要
    results = []
    for i, text in enumerate(texts):
        summary = generate_summary(model, tokenizer, text, device)
        results.append({
            'input': text,
            'summary': summary
        })
        
        if (i + 1) % 10 == 0:
            print(f"已处理 {i + 1}/{len(texts)} 条")
    
    # 保存结果
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"结果已保存到: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='短文本摘要生成推理')
    parser.add_argument('--model_path', type=str, default='./checkpoints/best_model',
                        help='模型路径')
    parser.add_argument('--mode', type=str, default='interactive',
                        choices=['interactive', 'batch'],
                        help='推理模式: interactive (交互式) 或 batch (批量)')
    parser.add_argument('--input_file', type=str, default=None,
                        help='批量推理时的输入文件路径')
    parser.add_argument('--output_file', type=str, default='./inference_results.json',
                        help='批量推理时的输出文件路径')
    parser.add_argument('--max_length', type=int, default=32,
                        help='生成摘要的最大长度')
    parser.add_argument('--num_beams', type=int, default=4,
                        help='Beam search 的 beam 数量')
    parser.add_argument('--text', type=str, default=None,
                        help='单条文本推理时的输入文本')
    args = parser.parse_args()
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型
    model, tokenizer = load_model(args.model_path, device)
    
    # 根据模式执行推理
    if args.text:
        # 单条文本推理
        print(f"\n输入文本: {args.text}")
        summary = generate_summary(
            model, tokenizer, args.text, device,
            max_length=args.max_length,
            num_beams=args.num_beams
        )
        print(f"生成摘要: {summary}")
    
    elif args.mode == 'batch':
        # 批量推理
        if not args.input_file:
            print("错误: 批量模式需要指定 --input_file")
            return
        batch_inference(model, tokenizer, args.input_file, args.output_file, device)
    
    else:
        # 交互式模式
        interactive_mode(model, tokenizer, device)


if __name__ == "__main__":
    main()
