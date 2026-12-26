import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_PATH = "models/patchforge-dpo-3b-lora"

def main():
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

    vuln_code = """def read_log(filename):
    with open(f"/var/logs/{filename}", "r") as f:
        return f.read()"""

    messages = [
        {
            "role": "system",
            "content": "You are PatchForge AI, an expert AppSec model that detects vulnerabilities and produces secure, production-ready code patches."
        },
        {
            "role": "user",
            "content": (
                "Analyze the following Python code for vulnerabilities (CWE-22 Path Traversal). "
                "Briefly explain the root cause and provide the fixed Python code.\n\n"
                f"```python\n{vuln_code}\n```"
            )
        }
    ]

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    print("[i] Patch generasiya olunur...\n" + "-" * 50)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(response)
    print("-" * 50)

if __name__ == "__main__":
    main()
