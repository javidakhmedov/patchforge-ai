import sys
import re
import argparse
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_PATH = "models/patchforge-dpo-3b-lora"

def load_engine():
    print("[i] PatchForge AI yüklənir (RTX 4060 4-bit)...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    return model, tokenizer

def analyze_and_patch(model, tokenizer, code: str, lang: str = "python"):
    messages = [
        {
            "role": "system",
            "content": "You are PatchForge AI, an expert AppSec model. Identify security vulnerabilities (CWE), briefly explain the root cause, and provide the complete, secure fixed code inside a markdown code block."
        },
        {
            "role": "user",
            "content": f"Analyze this {lang} code for security vulnerabilities and fix it:\n\n```{lang}\n{code}\n```"
        }
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=600,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def extract_code(text: str) -> str:
    match = re.search(r"```(?:[a-zA-Z]+)?\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else ""

def main():
    parser = argparse.ArgumentParser(description="PatchForge AI — Zəiflik analizatoru və avtomatik patch aləti")
    parser.add_argument("file", help="Yoxlanılacaq kod faylı (məs: app.py)")
    parser.add_argument("-o", "--output", help="Düzəldilmiş kodu yazmaq üçün yeni fayl yolu")
    args = parser.parse_args()

    target = Path(args.file)
    if not target.exists():
        print(f"[!] Fayl tapılmadı: {target}")
        sys.exit(1)

    code = target.read_text(encoding="utf-8")
    model, tokenizer = load_engine()

    print(f"\n[i] Analiz edilir: {target}")
    print("=" * 60)
    result = analyze_and_patch(model, tokenizer, code)
    print(result)
    print("=" * 60)

    if args.output:
        fixed_code = extract_code(result)
        if fixed_code:
            Path(args.output).write_text(fixed_code + "\n", encoding="utf-8")
            print(f"[✓] Təhlükəsiz kod yadda saxlanıldı: {args.output}")
        else:
            print("[!] Cavabdan kod bloku çıxarıla bilmədi.")

if __name__ == "__main__":
    main()
