# PatchForge AI

An end-to-end Application Security LLM pipeline that fine-tunes Qwen2.5-Coder-3B-Instruct using 4-bit QLoRA (SFT) + DPO to detect vulnerabilities (CWE), generate secure patches, and self-correct using an automated execution-in-the-loop security validator.

## Features
- **SFT + DPO Fine-Tuning:** Trained on CyberNative/Code_Vulnerability_Security_DPO (optimized for 8 GB VRAM GPUs like RTX 4060).
- **Automated Security Validator:** Executes generated patches in an isolated temp environment, verifies normal functionality, and tests against real PoC exploit payloads (e.g., CWE-22 Path Traversal).
- **Self-Correction Loop:** Feeds validator failure reasons back into the model to iteratively produce a verified PASS patch.

## Project Structure
- data/processed/ : SFT & DPO JSONL datasets
- models/ : Saved LoRA adapters (SFT & DPO)
- scripts/fetch_real_data.py : Downloads & formats security DPO/SFT dataset
- scripts/train_sft.py : 4-bit QLoRA Supervised Fine-Tuning
- scripts/train_dpo.py : Direct Preference Optimization alignment
- scripts/verify_patch.py : Execution-in-the-loop PoC exploit validator
- scripts/self_correct.py : Autonomous detect -> patch -> verify loop

## Quickstart
1. source .venv/bin/activate
2. python3 scripts/fetch_real_data.py
3. python3 scripts/train_sft.py
4. python3 scripts/train_dpo.py
5. python3 scripts/self_correct.py
