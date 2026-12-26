import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from verify_patch import run_security_test

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
ADAPTER_PATH = "models/patchforge-dpo-3b-lora"
MAX_ATTEMPTS = 3

def extract_python_code(text: str) -> str:
    """Modelin cavabından ```python ... ``` blokunu çıxarır."""
    match = re.search(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()

def generate_reply(model, tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.2,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

def main():
    print("[i] Model yüklənir...")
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
            "content": "You are PatchForge AI, an expert AppSec model. Produce secure, production-ready Python code."
        },
        {
            "role": "user",
            "content": (
                "Fix the CWE-22 Path Traversal vulnerability in the following function. "
                "Return the fixed Python function inside a ```python code block.\n\n"
                f"```python\n{vuln_code}\n```"
            )
        }
    ]

    for attempt in range(1, MAX_ATTEMPTS + 1):
        print(f"\n{'='*20} Cəhd {attempt}/{MAX_ATTEMPTS} {'='*20}")
        reply = generate_reply(model, tokenizer, messages)
        patch_code = extract_python_code(reply)
        print(f"[i] Modelin yazdığı kod:\n{patch_code}\n")

        result = run_security_test(patch_code)
        print(f"[Validator] Nəticə: {result['status']} | Səbəb: {result['reason']}")

        if result["status"] == "PASS":
            print("\n[✓] UĞURLU! Zəiflik tam bağlandı və normal funksionallıq qorundu.")
            break

        # Uğursuz olduqda feedback verib yenidən cəhd etdiririk
        messages.append({"role": "assistant", "content": reply})
        messages.append({
            "role": "user",
            "content": (
                f"Your patch FAILED the automated security test.\n"
                f"Failure reason: {result['reason']}\n"
                "Please fix this properly using canonical paths (e.g., os.path.realpath/os.path.abspath "
                "and os.path.commonpath) so that traversal payloads and absolute paths are completely blocked. "
                "Return only the corrected Python code inside a ```python block."
            )
        })
    else:
        print("\n[!] Maksimum cəhd sayına çatıldı, təhlükəsiz patch tapılmadı.")

if __name__ == "__main__":
    main()
