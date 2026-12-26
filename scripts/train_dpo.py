import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"
SFT_ADAPTER_PATH = "models/patchforge-sft-3b-lora"
DPO_DATA_PATH = "data/processed/patchforge_dpo.jsonl"
OUTPUT_DIR = "models/patchforge-dpo-3b-lora"
MAX_LENGTH = 1024

def main():
    if not os.path.exists(DPO_DATA_PATH):
        raise FileNotFoundError(f"DPO dataset tapılmadı: {DPO_DATA_PATH}")
    if not os.path.exists(SFT_ADAPTER_PATH):
        raise FileNotFoundError(f"SFT adapter tapılmadı: {SFT_ADAPTER_PATH}")

    print(f"[i] Tokenizer yüklənir: {BASE_MODEL_ID}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )

    print("[i] Baza model və SFT LoRA adapteri yüklənir...")
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    base_model = prepare_model_for_kbit_training(base_model)
    model = PeftModel.from_pretrained(base_model, SFT_ADAPTER_PATH, is_trainable=True)
    model.config.use_cache = False

    print(f"[i] DPO dataset oxunur: {DPO_DATA_PATH}")
    dataset = load_dataset("json", data_files=DPO_DATA_PATH, split="train")

    training_args = DPOConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        optim="paged_adamw_8bit",
        learning_rate=5e-5,
        beta=0.1,
        max_length=MAX_LENGTH,
        logging_steps=1,
        save_strategy="epoch",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # LoRA istifadə olunduğu üçün ref_model avtomatik idarə olunur (VRAM qənaəti)
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    print("[i] DPO təlimi başlayır (3B)...")
    trainer.train()

    print(f"[✓] DPO bitdi! Yekun model yadda saxlanılır: {OUTPUT_DIR}")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

if __name__ == "__main__":
    main()
