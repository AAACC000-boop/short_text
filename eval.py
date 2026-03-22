"""
评估脚本
使用 ROUGE 指标评估模型生成的摘要质量
"""

import os
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm import tqdm
import json
from datasets import load_dataset

# 尝试导入 rouge_score，如果没有则给出安装提示
try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    print("警告: rouge-score 未安装。请运行: pip install rouge-score")


def generate_summary(model, tokenizer, text, device, max_length=32, num_beams=4):
    """
    为单条文本生成摘要
    
    Args:
        model: T5 模型
        tokenizer: tokenizer
        text: 输入文本
        device: 计算设备
        max_length: 生成摘要的最大长度
        num_beams: beam search 的 beam 数量
    
    Returns:
        str: 生成的摘要
    """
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
            early_stopping=True,
            no_repeat_ngram_size=2,  # 避免重复 n-gram
            length_penalty=1.0       # 长度惩罚
        )
    
    # 解码生成的摘要
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return summary.strip()


def evaluate_model(model, tokenizer, dataset, device, max_samples=None):
    """
    评估模型在数据集上的性能
    
    Args:
        model: T5 模型
        tokenizer: tokenizer
        dataset: 评估数据集
        device: 计算设备
        max_samples: 最大评估样本数（用于快速测试）
    
    Returns:
        dict: 包含 ROUGE 分数和生成结果的字典
    """
    if not ROUGE_AVAILABLE:
        raise ImportError("请安装 rouge-score: pip install rouge-score")
    
    model.eval()
    
    # 限制评估样本数
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    # 初始化 ROUGE 评分器
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    
    results = {
        'predictions': [],
        'references': [],
        'sources': [],
        'rouge_scores': []
    }
    
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    
    print(f"正在评估 {len(dataset)} 个样本...")
    
    for i, example in enumerate(tqdm(dataset, desc="评估中")):
        source_text = example['article']
        reference = example['highlights']
        
        # 生成摘要
        prediction = generate_summary(model, tokenizer, source_text, device)
        
        # 计算 ROUGE 分数
        scores = scorer.score(reference, prediction)
        
        rouge1_scores.append(scores['rouge1'].fmeasure)
        rouge2_scores.append(scores['rouge2'].fmeasure)
        rougeL_scores.append(scores['rougeL'].fmeasure)
        
        # 保存结果
        results['sources'].append(source_text)
        results['predictions'].append(prediction)
        results['references'].append(reference)
        results['rouge_scores'].append({
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        })
    
    # 计算平均分
    avg_scores = {
        'rouge1': sum(rouge1_scores) / len(rouge1_scores),
        'rouge2': sum(rouge2_scores) / len(rouge2_scores),
        'rougeL': sum(rougeL_scores) / len(rougeL_scores)
    }
    
    results['average_scores'] = avg_scores
    
    return results


def print_examples(results, num_examples=5):
    """
    打印评估示例
    
    Args:
        results: 评估结果字典
        num_examples: 打印的示例数量
    """
    print("\n" + "="*80)
    print("评估示例")
    print("="*80)
    
    for i in range(min(num_examples, len(results['predictions']))):
        print(f"\n示例 {i+1}:")
        print(f"原文: {results['sources'][i][:200]}...")
        print(f"参考摘要: {results['references'][i]}")
        print(f"生成摘要: {results['predictions'][i]}")
        print(f"ROUGE-1: {results['rouge_scores'][i]['rouge1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description='评估短文本摘要生成模型')
    parser.add_argument('--model_path', type=str, default='./checkpoints/best_model',
                        help='模型路径')
    parser.add_argument('--output_file', type=str, default='./evaluation_results.json',
                        help='评估结果保存路径')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最大评估样本数（默认评估全部）')
    parser.add_argument('--num_beams', type=int, default=4,
                        help='Beam search 的 beam 数量')
    args = parser.parse_args()
    
    if not ROUGE_AVAILABLE:
        print("错误: 需要安装 rouge-score 库")
        print("请运行: pip install rouge-score")
        return
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载模型和 tokenizer
    print(f"正在加载模型: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
    model = model.to(device)
    
    # 加载测试集
    print("正在加载测试集...")
    test_dataset = load_dataset("cnn_dailymail", "3.0.0", split="test")
    # 过滤空数据
    test_dataset = test_dataset.filter(
        lambda x: x['article'] is not None
                  and x['highlights'] is not None
                  and len(x['article'].strip()) > 0
                  and len(x['highlights'].strip()) > 0
    )
    
    # 评估模型
    results = evaluate_model(
        model, 
        tokenizer, 
        test_dataset, 
        device,
        max_samples=args.max_samples
    )
    
    # 打印分数
    print("\n" + "="*80)
    print("ROUGE 分数")
    print("="*80)
    print(f"ROUGE-1: {results['average_scores']['rouge1']:.4f}")
    print(f"ROUGE-2: {results['average_scores']['rouge2']:.4f}")
    print(f"ROUGE-L: {results['average_scores']['rougeL']:.4f}")
    
    # 打印示例
    print_examples(results)
    
    # 保存结果
    output_data = {
        'average_scores': results['average_scores'],
        'num_samples': len(results['predictions']),
        'examples': [
            {
                'source': results['sources'][i],
                'reference': results['references'][i],
                'prediction': results['predictions'][i],
                'rouge_scores': results['rouge_scores'][i]
            }
            for i in range(len(results['predictions']))
        ]
    }
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n评估结果已保存到: {args.output_file}")


if __name__ == "__main__":
    main()
