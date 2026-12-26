import json
from pathlib import Path
from datasets import load_dataset
from tqdm import tqdm

PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# RTX 4060 (8 GB) üçün ideal balans: əvvəlcə 500-1000 yüksək keyfiyyətli nümunə ilə başlayaq
MAX_SAMPLES = 600
MAX_CHARS = 2500

def main():
    print("[i] Real dataset yüklənir: CyberNative/Code_Vulnerability_Security_DPO ...")
    ds = load_dataset("CyberNative/Code_Vulnerability_Security_DPO", split="train")
    print(f"[i] Ümumi nümunə sayı: {len(ds)}")

    sft_rows = []
    dpo_rows = []

    for row in tqdm(ds, desc="Emal edilir"):
        if len(sft_rows) >= MAX_SAMPLES:
            break

        lang = (row.get("lang") or "python").strip()
        vuln = (row.get("vulnerability") or "Security Vulnerability").strip()
        prompt_text = (row.get("question") or "").strip()
        chosen = (row.get("chosen") or "").strip()
        rejected = (row.get("rejected") or "").strip()

        if not (prompt_text and chosen and rejected):
            continue
        if len(prompt_text) + len(chosen) > MAX_CHARS or len(prompt_text) + len(rejected) > MAX_CHARS:
            continue

        user_prompt = (
            f"You are a senior Application Security engineer. "
            f"Analyze the following {lang} coding task/code for potential vulnerabilities ({vuln}). "
            f"Provide the secure implementation and briefly explain the fix.\n\n"
            f"{prompt_text}"
        )

        # SFT formatı
        sft_rows.append({
            "messages": [
                {
                    "role": "system",
                    "content": "You are PatchForge AI, an expert AppSec model that detects vulnerabilities and produces secure, production-ready code patches."
                },
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": chosen}
            ]
        })

        # DPO formatı
        dpo_rows.append({
            "prompt": user_prompt,
            "chosen": chosen,
            "rejected": rejected
        })

    sft_out = PROCESSED_DIR / "patchforge_sft.jsonl"
    with open(sft_out, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dpo_out = PROCESSED_DIR / "patchforge_dpo.jsonl"
    with open(dpo_out, "w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n[✓] SFT hazırdır: {len(sft_rows)} nümunə -> {sft_out}")
    print(f"[✓] DPO hazırdır: {len(dpo_rows)} nümunə -> {dpo_out}")

if __name__ == "__main__":
    main()
