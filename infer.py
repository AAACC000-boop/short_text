import os
import torch
import argparse
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from dataset import MODEL_NAME, MAX_SOURCE_LENGTH, MAX_TARGET_LENGTH

def parse_args():
    parser = argparse.ArgumentParser(description="Inference script for text summarization")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./output/flan-t5-small-xsum/best_model",
        help="Path to the trained model or model name"
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Input text to summarize (if not provided, will use predefined examples)"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        help="Path to a text file containing the input text"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        help="Path to save the generated summary"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=MAX_TARGET_LENGTH,
        help="Maximum length of the generated summary"
    )
    parser.add_argument(
        "--min_length",
        type=int,
        default=10,
        help="Minimum length of the generated summary"
    )
    parser.add_argument(
        "--num_beams",
        type=int,
        default=4,
        help="Number of beams for beam search"
    )
    parser.add_argument(
        "--length_penalty",
        type=float,
        default=1.0,
        help="Length penalty for beam search"
    )
    parser.add_argument(
        "--use_cpu",
        action="store_true",
        help="Force using CPU even if GPU is available"
    )
    parser.add_argument(
        "--examples",
        action="store_true",
        help="Run predefined examples"
    )
    return parser.parse_args()

def load_model_and_tokenizer(model_path, device):
    """
    加载模型和tokenizer
    """
    print(f"Loading model from: {model_path}")
    
    if os.path.exists(model_path):
        # 加载训练好的模型
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    else:
        # 使用预训练模型
        print(f"Trained model not found at {model_path}")
        print(f"Using pre-trained model: {MODEL_NAME}")
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    model = model.to(device)
    model.eval()
    
    return model, tokenizer

def summarize_text(
    model,
    tokenizer,
    text,
    device,
    max_length=MAX_TARGET_LENGTH,
    min_length=10,
    num_beams=4,
    length_penalty=1.0
):
    """
    生成单条文本的摘要
    """
    # 准备输入：添加T5任务前缀
    input_text = "summarize: " + text
    
    # 编码输入文本
    inputs = tokenizer(
        input_text,
        max_length=MAX_SOURCE_LENGTH,
        truncation=True,
        padding="max_length",
        return_tensors="pt"
    ).to(device)
    
    # 生成摘要
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            min_length=min_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            early_stopping=True,
            no_repeat_ngram_size=3,  # 防止重复
            decoder_start_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # 解码生成的摘要
    summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return summary.strip()

def read_text_from_file(file_path):
    """
    从文件读取文本
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    
    return text

def save_summary_to_file(summary, file_path):
    """
    保存摘要到文件
    """
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(summary)
    
    print(f"Summary saved to: {file_path}")

def run_examples(model, tokenizer, device, args):
    """
    运行预定义示例
    """
    examples = [
        """
        The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. 
        It is named after the engineer Gustave Eiffel, whose company designed and built the tower. 
        Constructed from 1887 to 1889 as the entrance to the 1889 World's Fair, it was initially 
        criticised by some of France's leading artists and intellectuals for its design, but it has 
        become a global cultural icon of France and one of the most recognisable structures in the world. 
        The Eiffel Tower is the most-visited paid monument in the world; 6.91 million people ascended 
        it in 2015. The tower is 324 metres (1,063 ft) tall, about the same height as an 81-storey 
        building, and the tallest structure in Paris.
        """,
        """
        Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to natural 
        intelligence displayed by humans and animals. Leading AI textbooks define the field as the 
        study of "intelligent agents": any device that perceives its environment and takes actions 
        that maximize its chance of successfully achieving its goals. Colloquially, the term "artificial 
        intelligence" is often used to describe machines (or computers) that mimic "cognitive" functions 
        that humans associate with the human mind, such as "learning" and "problem solving". As machines 
        become increasingly capable, tasks considered to require "intelligence" are often removed from 
        the definition of AI, a phenomenon known as the AI effect.
        """,
        """
        The COVID-19 pandemic, also known as the coronavirus pandemic, is an ongoing global pandemic 
        of coronavirus disease 2019 (COVID-19), which is caused by severe acute respiratory syndrome 
        coronavirus 2 (SARS-CoV-2). The novel virus was first identified in an outbreak in the Chinese 
        city of Wuhan in December 2019. Attempts to contain it there failed, allowing the virus to 
        spread to other areas of Asia and later worldwide. The World Health Organization (WHO) declared 
        the outbreak a public health emergency of international concern on 30 January 2020, and a 
        pandemic on 11 March 2020.
        """
    ]
    
    print("\n" + "="*70)
    print("RUNNING EXAMPLES")
    print("="*70)
    
    for i, example_text in enumerate(examples, 1):
        summary = summarize_text(
            model,
            tokenizer,
            example_text,
            device,
            max_length=args.max_length,
            min_length=args.min_length,
            num_beams=args.num_beams,
            length_penalty=args.length_penalty
        )
        
        print(f"\n--- Example {i} ---")
        print(f"Input (first 200 chars): {example_text.strip()[:200]}...")
        print(f"Generated Summary: {summary}")
        print(f"Input length: {len(example_text.split())} words")
        print(f"Summary length: {len(summary.split())} words")

def main():
    args = parse_args()
    
    # 设置设备
    device = "cpu" if args.use_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 加载模型和tokenizer
    model, tokenizer = load_model_and_tokenizer(args.model_path, device)
    
    # 运行示例
    if args.examples:
        run_examples(model, tokenizer, device, args)
        return
    
    # 获取输入文本
    if args.text:
        input_text = args.text
    elif args.input_file:
        input_text = read_text_from_file(args.input_file)
    else:
        # 默认提示用户输入
        print("\nPlease provide input text using --text or --input_file, or use --examples to run predefined examples.")
        print("\nHere's a quick demo:")
        demo_text = """
        The quick brown fox jumps over the lazy dog. This is a classic pangram that contains 
        every letter of the alphabet at least once. Pangrams are commonly used for displaying 
        typefaces and testing equipment.
        """
        summary = summarize_text(model, tokenizer, demo_text, device)
        print(f"Input: {demo_text.strip()}")
        print(f"Summary: {summary}")
        return
    
    # 生成摘要
    print("\nGenerating summary...")
    summary = summarize_text(
        model,
        tokenizer,
        input_text,
        device,
        max_length=args.max_length,
        min_length=args.min_length,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty
    )
    
    # 显示结果
    print("\n" + "="*70)
    print("SUMMARY RESULT")
    print("="*70)
    print(f"\nInput Text:\n{input_text}")
    print(f"\nGenerated Summary:\n{summary}")
    print(f"\nInput length: {len(input_text.split())} words")
    print(f"Summary length: {len(summary.split())} words")
    print("="*70)
    
    # 保存到文件
    if args.output_file:
        save_summary_to_file(summary, args.output_file)

if __name__ == "__main__":
    main()
