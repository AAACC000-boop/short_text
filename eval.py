import os
import torch
import argparse
import numpy as np
from tqdm import tqdm
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from dataset import (
    load_and_preprocess_dataset,
    MODEL_NAME,
    MAX_SOURCE_LENGTH,
    MAX_TARGET_LENGTH,
    tokenizer as dataset_tokenizer
)

# 尝试安装并导入ROUGE评估指标
try:
    import evaluate
    rouge = evaluate.load("rouge")
except ImportError:
    print("Warning: evaluate library not found. Will install it now.")
    import subprocess
    subprocess.check_call(["pip", "install", "evaluate", "rouge_score"])
    import evaluate
    rouge = evaluate.load("rouge")

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate FLAN-T5 for text summarization")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./output/flan-t5-small-xsum/best_model",
        help="Path to the trained model or model name"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Evaluation batch size"
    )
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Force using CPU even if GPU is available"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=100,
        help="Number of samples to evaluate (for quick testing)"
    )
    parser.add_argument(
        "--full_eval",
        action="store_true",
        help="Run full evaluation on the entire test set"
    )
    return parser.parse_args()

def compute_metrics(eval_pred):
    """
    计算ROUGE指标
    """
    predictions, labels = eval_pred
    
    # 将预测结果解码
    decoded_preds = dataset_tokenizer.batch_decode(
        predictions,
        skip_special_tokens=True
    )
    
    # 将labels中的-100替换为pad_token_id
    labels = np.where(labels != -100, labels, dataset_tokenizer.pad_token_id)
    decoded_labels = dataset_tokenizer.batch_decode(
        labels,
        skip_special_tokens=True
    )
    
    # 计算ROUGE指标
    result = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True
    )
    
    # 计算生成的摘要长度
    prediction_lens = [
        np.count_nonzero(pred != dataset_tokenizer.pad_token_id)
        for pred in predictions
    ]
    result["gen_len"] = np.mean(prediction_lens)
    
    # 四舍五入保留4位小数
    result = {k: round(v, 4) for k, v in result.items()}
    return result

def evaluate_with_trainer(args):
    """
    使用Trainer API进行评估
    """
    device = "cpu" if args.use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载模型和tokenizer
    print(f"Loading model from: {args.model_path}")
    if os.path.exists(args.model_path):
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    else:
        print(f"Model path not found, using pretrained model: {MODEL_NAME}")
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    model = model.to(device)
    
    # 加载测试数据集
    split = "test" if args.full_eval else f"test[:{args.num_samples}]"
    print(f"Loading test dataset: {split}")
    test_dataset = load_and_preprocess_dataset(split=split)
    
    # 创建data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )
    
    # 设置训练参数
    training_args = Seq2SeqTrainingArguments(
        output_dir="./eval_output",
        per_device_eval_batch_size=args.batch_size,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        generation_num_beams=4,
        fp16=torch.cuda.is_available() and not args.use_cpu,
        report_to="none",
    )
    
    # 创建trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # 进行评估
    print("Starting evaluation...")
    eval_results = trainer.evaluate(test_dataset)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    for key, value in eval_results.items():
        if key.startswith("eval_"):
            print(f"{key}: {value:.4f}")
    print("="*50)
    
    return eval_results

def manual_evaluation(args):
    """
    手动评估，显示一些示例的输入、生成的摘要和参考摘要
    """
    device = "cpu" if args.use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型和tokenizer
    if os.path.exists(args.model_path):
        model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    else:
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    model = model.to(device)
    model.eval()
    
    # 加载原始数据用于显示
    split = f"test[:{args.num_samples}]"
    raw_dataset = load_dataset("xsum", split=split)
    
    print("\n" + "="*60)
    print("MANUAL EVALUATION EXAMPLES")
    print("="*60)
    
    for i, sample in enumerate(raw_dataset):
        document = sample["document"]
        reference_summary = sample["summary"]
        
        # 准备输入
        inputs = tokenizer(
            "summarize: " + document,
            max_length=MAX_SOURCE_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt"
        ).to(device)
        
        # 生成摘要
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=MAX_TARGET_LENGTH,
                num_beams=4,
                length_penalty=1.0,
                early_stopping=True
            )
        
        generated_summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"\n--- Example {i+1} ---")
        print(f"Input (first 300 chars): {document[:300]}...")
        print(f"Generated Summary: {generated_summary}")
        print(f"Reference Summary: {reference_summary}")
        
        if i >= 4:  # 只显示5个示例
            break

def main():
    args = parse_args()
    
    # 运行自动评估
    eval_results = evaluate_with_trainer(args)
    
    # 运行手动评估示例
    manual_evaluation(args)
    
    print("\nEvaluation completed!")

if __name__ == "__main__":
    main()
