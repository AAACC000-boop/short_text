import os
import torch
import argparse
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)
from dataset import load_and_preprocess_dataset, MODEL_NAME, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH

# 训练超参数配置
LEARNING_RATE = 2e-5
BATCH_SIZE = 8
NUM_EPOCHS = 3
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 500
LOGGING_STEPS = 100
SAVE_STEPS = 1000
EVAL_STEPS = 500
OUTPUT_DIR = "./output/flan-t5-small-xsum"

def parse_args():
    parser = argparse.ArgumentParser(description="Train FLAN-T5 for text summarization")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=OUTPUT_DIR,
        help="Directory to save model checkpoints"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help="Training batch size"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=NUM_EPOCHS,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=LEARNING_RATE,
        help="Learning rate"
    )
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Force using CPU even if GPU is available"
    )
    return parser.parse_args()

def main():
    args = parse_args()
    
    # 设置设备
    device = "cpu" if args.use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载模型和tokenizer
    print(f"Loading model: {MODEL_NAME}")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    # 将模型移到指定设备
    model = model.to(device)
    
    # 加载并预处理数据集
    print("Loading and preprocessing datasets...")
    train_dataset = load_and_preprocess_dataset(split="train[:5%]")  # 使用5%训练数据加快训练
    eval_dataset = load_and_preprocess_dataset(split="validation[:10%]")  # 使用10%验证数据
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Eval dataset size: {len(eval_dataset)}")
    
    # 创建data collator - 用于动态padding
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        return_tensors="pt"
    )
    
    # 设置训练参数
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        eval_steps=EVAL_STEPS,
        evaluation_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LENGTH,
        generation_num_beams=4,
        fp16=torch.cuda.is_available() and not args.use_cpu,  # GPU时启用混合精度
        logging_dir=os.path.join(args.output_dir, "logs"),
        report_to="none",  # 不使用wandb等报告工具
        optim="adamw_torch",
        lr_scheduler_type="linear",
    )
    
    # 创建trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # 开始训练
    print("Starting training...")
    train_result = trainer.train()
    
    # 打印训练结果
    print("\nTraining completed!")
    print(f"Training metrics: {train_result.metrics}")
    
    # 保存最佳模型
    trainer.save_model(os.path.join(args.output_dir, "best_model"))
    print(f"Best model saved to: {os.path.join(args.output_dir, 'best_model')}")
    
    # 评估最佳模型
    print("\nEvaluating best model on validation set...")
    eval_results = trainer.evaluate()
    print(f"Evaluation results: {eval_results}")

if __name__ == "__main__":
    main()
