import os
import json
import hashlib
import argparse
from pathlib import Path
from tqdm import tqdm

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MAX_CHARS = 3500  # 2048-4096 token konteksti üçün təhlükəsiz hədd
MIN_CHARS = 40

def code_hash(code: str) -> str:
    return hashlib.md5(code.strip().encode("utf-8")).hexdigest()

def build_prompt(lang: str, cwe: str, vuln_code: str, commit_msg: str = "") -> str:
    ctx = f"Commit konteksti: {commit_msg.strip()[:300]}\n" if commit_msg else ""
    return (
        f"Sən senior AppSec mühəndisisən. Aşağıdakı {lang} kodundakı zəifliyi ({cwe}) analiz et.\n"
        f"{ctx}\n"
        f"### Zəif kod:\n```{lang}\n{vuln_code.strip()}\n```\n\n"
        f"Əvvəlcə zəifliyin kök səbəbini qısa izah et, sonra biznes məntiqini pozmadan təhlükəsiz yamaq (patch) yaz."
    )

def load_raw_records(input_path: Path):
    records = []
    if input_path.suffix == ".jsonl":
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
    elif input_path.suffix == ".json":
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            records = data if isinstance(data, list) else data.get("data", [])
    return records

def create_demo_data(path: Path):
    """Real dataset yüklənənə qədər pipeline-ı test etmək üçün nümunə fayl yaradır."""
    demo = [
        {
            "cwe": "CWE-89",
            "language": "python",
            "vulnerable_code": "def find_user(cur, name):\n    cur.execute(f\"SELECT * FROM users WHERE name='{name}'\")\n    return cur.fetchall()",
            "fixed_code": "def find_user(cur, name):\n    cur.execute(\"SELECT * FROM users WHERE name=?\", (name,))\n    return cur.fetchall()",
            "rejected_code": "def find_user(cur, name):\n    name = name.replace(\"'\", \"\")\n    cur.execute(f\"SELECT * FROM users WHERE name='{name}'\")\n    return cur.fetchall()",
            "commit_msg": "Fix SQL injection using parameterized query"
        },
        {
            "cwe": "CWE-78",
            "language": "python",
            "vulnerable_code": "import os\ndef run_ping(ip):\n    return os.system(f'ping -c 1 {ip}')",
            "fixed_code": "import subprocess\ndef run_ping(ip):\n    return subprocess.run(['ping', '-c', '1', ip], check=False, capture_output=True).returncode",
            "rejected_code": "import os\ndef run_ping(ip):\n    if ';' in ip: raise ValueError('bad')\n    return os.system(f'ping -c 1 {ip}')",
            "commit_msg": "Replace os.system with subprocess.run list args"
        }
    ]
    with open(path, "w", encoding="utf-8") as f:
        for item in demo:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[i] Demo dataset yaradıldı: {path}")

def process_pipeline(input_file: str):
    in_path = Path(input_file)
    if not in_path.exists():
        create_demo_data(in_path)

    raw_items = load_raw_records(in_path)
    seen_hashes = set()
    sft_data, dpo_data = [], []

    for item in tqdm(raw_items, desc="Emal edilir"):
        v_code = item.get("vulnerable_code", "")
        f_code = item.get("fixed_code", "")
        r_code = item.get("rejected_code", "")
        cwe = item.get("cwe", "Unknown CWE")
        lang = item.get("language", "python")
        msg = item.get("commit_msg", "")

        if not (MIN_CHARS < len(v_code) < MAX_CHARS and MIN_CHARS < len(f_code) < MAX_CHARS):
            continue
        if v_code.strip() == f_code.strip():
            continue

        h = code_hash(v_code)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)

        prompt = build_prompt(lang, cwe, v_code, msg)
        chosen_resp = (
            f"### Kök səbəb:\nKodda {cwe} zəifliyinə səbəb olan etibarsız əməliyyat var.\n\n"
            f"### Təhlükəsiz yamaq:\n```{lang}\n{f_code.strip()}\n```"
        )

        # SFT formatı
        sft_data.append({
            "messages": [
                {"role": "system", "content": "Sən CVE/CWE analiz edib təhlükəsiz yamaq yazan PatchForge AI modelisən."},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": chosen_resp}
            ]
        })

        # DPO formatı (yalnız rejected_code varsa)
        if r_code and r_code.strip() != f_code.strip():
            rejected_resp = (
                f"### Kök səbəb:\nGiriş məlumatları sadə filtrasiya ilə yoxlanıldı.\n\n"
                f"### Təhlükəsiz yamaq:\n```{lang}\n{r_code.strip()}\n```"
            )
            dpo_data.append({
                "prompt": prompt,
                "chosen": chosen_resp,
                "rejected": rejected_resp
            })

    sft_out = PROCESSED_DIR / "patchforge_sft.jsonl"
    with open(sft_out, "w", encoding="utf-8") as f:
        for row in sft_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dpo_out = PROCESSED_DIR / "patchforge_dpo.jsonl"
    with open(dpo_out, "w", encoding="utf-8") as f:
        for row in dpo_data:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n[✓] SFT hazırdır: {len(sft_data)} nümunə -> {sft_out}")
    print(f"[✓] DPO hazırdır: {len(dpo_data)} nümunə -> {dpo_out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/vulnerabilities.jsonl", help="Xam JSON/JSONL fayl yolu")
    args = parser.parse_args()
    process_pipeline(args.input)
