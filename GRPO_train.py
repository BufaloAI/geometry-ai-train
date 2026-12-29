#!/usr/bin/env python3
"""
GRPO on problems with a checkable final answer (book data), starting from the SFT adapter.

    python GRPO_train.py --check-data --data curated_v1/grpo_train_filtered.jsonl      # no GPU: data + reward wiring
    python GRPO_train.py --data curated_v1/grpo_train_filtered.jsonl --max-steps 20 --out grpo_smoke   # smoke test
    python GRPO_train.py --data curated_v1/grpo_train_filtered.jsonl --max-steps 300                 # real run

Use the pass-rate filtered file (eval_model.py ... --k 4 --filter-out ...): problems the SFT model always or never
solves give GRPO no learning signal. Rewards: reward.py (answer correct = 1.0, "Cevap:" line present = 0.1).
Watch in the log: reward / rewards/correctness_reward/mean (should rise), completion_length (should not explode),
and whether the sample answers still look like real solutions.
Environment: LOAD_4BIT=0 for 16-bit LoRA on the 16 GB card (the adapter must then come from a 16-bit SFT run).
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward import correctness_reward, format_reward  # noqa: E402


def build_rows(path: Path, system, limit=None):
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("prompt") or not r.get("answer"):
            continue
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": r["prompt"]}]
        rows.append({"prompt": msgs, "answer": r["answer"], "answer_type": r.get("answer_type") or "value"})
    return rows[:limit]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--model", default=os.environ.get("GRPO_MODEL", "sft_lora_adapter"), help="SFT adapter folder")
    ap.add_argument("--out", default="grpo_output")
    ap.add_argument("--system", help="system prompt: must be identical to the one used in SFT (default none)")
    ap.add_argument("--max-prompt-len", type=int, default=768)
    ap.add_argument("--max-completion-len", type=int, default=640)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4, help="batch 1 x this must be a multiple of --num-generations")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=3169)
    ap.add_argument("--check-data", action="store_true")
    args = ap.parse_args()

    rows = build_rows(args.data, args.system)
    print(f"{len(rows)} GRPO problems from {args.data}")
    if args.check_data:
        ex = rows[0]
        print("example prompt:", ex["prompt"][-1]["content"][:300].replace("\n", " "), "| gold:", ex["answer"], ex["answer_type"])
        fake = [[{"role": "assistant", "content": f"adımlar...\n\nCevap: {ex['answer']}"}],
                [{"role": "assistant", "content": "Cevap: 987654"}]]
        kw = dict(answer=[ex["answer"]] * 2, answer_type=[ex["answer_type"]] * 2)
        print("reward check (expect [1.0, 0.0] and [0.1, 0.1]):", correctness_reward(fake, **kw), format_reward(fake))
        return
    if (args.grad_accum % args.num_generations) != 0:
        sys.exit("--grad-accum must be a multiple of --num-generations (batch size is 1)")

    from unsloth import FastLanguageModel
    try:                                                    # older Unsloth versions need this patch call
        from unsloth import PatchFastRL
        PatchFastRL("GRPO", FastLanguageModel)
    except Exception:
        pass
    import inspect
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    max_len = args.max_prompt_len + args.max_completion_len
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model, max_seq_length=max_len, dtype=None,
        load_in_4bit=os.environ.get("LOAD_4BIT", "1") == "1")
    if not any(p.requires_grad for p in model.parameters()):       # make sure the loaded LoRA weights are trainable
        for n, p in model.named_parameters():
            if "lora_" in n:
                p.requires_grad_(True)

    def short_enough(r):
        text = tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        return len(tokenizer(text).input_ids) <= args.max_prompt_len
    kept = [r for r in rows if short_enough(r)]
    print(f"prompts kept: {len(kept)} of {len(rows)} (longer than {args.max_prompt_len} tokens are dropped)")
    ds = Dataset.from_list(kept)

    bf16 = torch.cuda.is_bf16_supported()
    cfg = dict(output_dir=args.out, learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=0.1,
               weight_decay=0.1, optim="adamw_8bit", max_grad_norm=0.1, logging_steps=1,
               per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
               num_generations=args.num_generations, max_prompt_length=args.max_prompt_len,
               max_completion_length=args.max_completion_len, temperature=args.temperature,
               max_steps=args.max_steps, save_steps=50, save_total_limit=3, bf16=bf16, fp16=not bf16,
               report_to="none", seed=args.seed)
    sig = inspect.signature(GRPOConfig).parameters
    if "beta" in sig:
        cfg["beta"] = 0.0                                  # no KL term = no reference model = less memory
    cfg = {k: v for k, v in cfg.items() if k in sig}       # ignore options this TRL version does not have
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, reward_funcs=[correctness_reward, format_reward],
                          args=GRPOConfig(**cfg), train_dataset=ds)
    trainer.train()
    print(f"peak VRAM reserved: {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")
    out = args.out.rstrip("/") + "_lora_adapter"
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print("saved adapter:", out)


if __name__ == "__main__":
    main()
