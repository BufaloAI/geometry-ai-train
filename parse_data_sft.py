import json
import os
import re

# Folder with sft_train.jsonl and sft_val.jsonl (from curate.py build). Override: SFT_DATA_DIR=... python SFT_load_model.py
DATA_DIR = os.environ.get("SFT_DATA_DIR", "/data/geometry-ai-train/dataset")

# Optional. If you set it, use EXACTLY the same text in GRPO and at inference. None = no system message.
SYSTEM_PROMPT = None

# Add a last line "Cevap: <answer>" to every solution that has a final answer, so reward.py can read it in GRPO.
APPEND_ANSWER = True
ANSWER_LINE = re.compile(r"(?im)^\W*\**\s*cevap\s*\**\s*[:：]")


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def process_into_type(row: dict) -> dict:
    user = row["messages"][0]["content"]
    asst = row["messages"][1]["content"].rstrip()
    fa = (row.get("final_answer") or "").strip()
    if APPEND_ANSWER and fa and not ANSWER_LINE.search(asst.split("\n")[-1]):
        asst += f"\n\nCevap: {fa}"
    prompt = [{"role": "user", "content": user}]
    if SYSTEM_PROMPT:
        prompt.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": asst}]}


def load(name):
    return [process_into_type(r) for r in read_jsonl(os.path.join(DATA_DIR, name))
            if r.get("messages") and len(r["messages"]) >= 2]


dataset = load("sft_train.jsonl")
eval_dataset = load("sft_val.jsonl")

if __name__ == "__main__":
    print(f"train {len(dataset)}  val {len(eval_dataset)}")
    print(json.dumps(dataset[0], ensure_ascii=False, indent=1)[:700])
