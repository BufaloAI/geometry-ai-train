#!/usr/bin/env python3
"""
Measure a model on problems with a known final answer, and (optionally) build the GRPO pass-rate filter.

    # baseline: the base model, before any training (greedy, 1 answer per problem)
    python eval_model.py --model ./Qwen3-4B-unsloth-bnb-4bit --data curated_v1/eval_test.jsonl --out runs/base_test.jsonl
    # after SFT: the saved LoRA adapter folder
    python eval_model.py --model sft_lora_adapter --data curated_v1/eval_test.jsonl --out runs/sft_test.jsonl
    # same, but against any OpenAI-compatible server (llama-server on the 16 GB PC, OpenVINO Model Server, ...)
    python eval_model.py --api-url http://192.168.1.20:8080/v1 --data curated_v1/eval_test.jsonl --out runs/x.jsonl
    # GRPO pass-rate filter: 4 sampled answers per problem, keep problems the model solves sometimes but not always
    python eval_model.py --model sft_lora_adapter --data curated_v1/grpo_train.jsonl --k 4 --temperature 0.8 \
        --out runs/sft_passrate.jsonl --filter-out curated_v1/grpo_train_filtered.jsonl

Data = grpo_*.jsonl or eval_test.jsonl (fields: prompt, answer, answer_type). Use the same --system text as in training.
No GPU? `--dry-run` checks the scoring pipeline with the reference solutions, `--selftest` tests the helpers.
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reward import FINAL_RE, answers_match, extract_final  # noqa: E402

META = {"truncated": None}        # filled by generate_all(): which samples hit --max-new-tokens
LETTER = r"(?<![A-Za-zÇĞİÖŞÜçğıöşü])\(?([A-E])\)?(?![A-Za-zÇĞİÖŞÜçğıöşü])"


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    a = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - a) / d, (c + a) / d


def predict(text: str, answer_type: str, lenient: bool):
    p = extract_final(text)
    if p is None and lenient:                       # model did not write "Cevap:" - look at the end of the text
        tail = text[-300:]
        if answer_type == "choice":
            m = re.findall(LETTER, tail)
        else:
            m = re.findall(r"-?\d+(?:[.,]\d+)?(?:/\d+)?", tail)
        p = m[-1] if m else None
    return p


def score(rec: dict, completions, lenient: bool):
    at = rec.get("answer_type") or "value"
    preds = [predict(c, at, lenient) for c in completions]
    correct = [answers_match(p, rec["answer"], at) for p in preds]
    return {"preds": preds, "correct": correct, "pass_rate": sum(correct) / len(correct),
            "has_format": [bool(FINAL_RE.search(c)) for c in completions]}


def summarize(recs, results):
    tot_c = sum(sum(r["correct"]) for r in results)
    tot_n = sum(len(r["correct"]) for r in results)
    lo, hi = wilson(tot_c, tot_n)
    k = len(results[0]["correct"]) if results else 1
    print(f"\nproblems: {len(recs)}  samples per problem: {k}")
    print(f"accuracy (per sample): {tot_c}/{tot_n} = {100 * tot_c / max(tot_n, 1):.1f}%   95% interval {100 * lo:.1f}-{100 * hi:.1f}%")
    if k > 1:
        print(f"solved at least once (pass@{k}): {sum(any(r['correct']) for r in results)}/{len(results)}")
    print(f"answered in the 'Cevap:' format: {100 * sum(sum(r['has_format']) for r in results) / max(tot_n, 1):.0f}% of samples")
    if META["truncated"]:
        t = sum(sum(x) for x in META["truncated"])
        print(f"samples cut off by the token limit: {t}/{tot_n} ({100 * t / max(tot_n, 1):.0f}%)  <- if high, raise --max-new-tokens")
    for key in ("answer_type", "book"):
        groups = defaultdict(lambda: [0, 0])
        for rec, r in zip(recs, results):
            g = groups[rec.get(key) or "?"]
            g[0] += sum(r["correct"])
            g[1] += len(r["correct"])
        if len(groups) > 1:
            print(f"by {key}: " + ", ".join(f"{name[:24]} {c}/{n}" for name, (c, n) in sorted(groups.items())))


def generate_all(args, recs):
    import torch
    from unsloth import FastLanguageModel
    model, tok = FastLanguageModel.from_pretrained(model_name=args.model, max_seq_length=args.max_seq_len,
                                                   load_in_4bit=True)
    FastLanguageModel.for_inference(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    sampling = args.k > 1 or args.temperature > 0
    tmpl_kw = {"enable_thinking": False} if args.no_think else {}
    META["truncated"] = []

    def run(texts, n_ret):
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        kw = dict(max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id, num_return_sequences=n_ret,
                  do_sample=sampling)
        if sampling:
            kw.update(temperature=args.temperature or 0.8, top_p=0.95)
        gen = model.generate(**enc, **kw)[:, enc.input_ids.shape[1]:]
        return tok.batch_decode(gen, skip_special_tokens=True), (gen != tok.pad_token_id).sum(dim=1).tolist()

    # --batch counts SEQUENCES per generate call: with k samples per problem that is batch // k problems at a time
    step = max(1, args.batch // args.k)
    out = []
    for i in range(0, len(recs), step):
        chunk = recs[i:i + step]
        texts = []
        for r in chunk:
            msgs = ([{"role": "system", "content": args.system}] if args.system else []) + \
                   [{"role": "user", "content": r["prompt"]}]
            texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tmpl_kw))
        try:
            dec, n_new = run(texts, args.k)
            per = [dec[j * args.k:(j + 1) * args.k] for j in range(len(chunk))]
            nn = [n_new[j * args.k:(j + 1) * args.k] for j in range(len(chunk))]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("  out of memory - retrying one sample at a time", flush=True)
            per, nn = [], []
            for t in texts:
                d_all, n_all = [], []
                for _ in range(args.k):
                    d, n = run([t], 1)
                    d_all += d
                    n_all += n
                    torch.cuda.empty_cache()
                per.append(d_all)
                nn.append(n_all)
        out += per
        META["truncated"] += [[n >= args.max_new_tokens for n in row] for row in nn]
        print(f"  {min(i + step, len(recs))}/{len(recs)}", flush=True)
    return out


def generate_api(args, recs):
    """Same job as generate_all(), but through an OpenAI-compatible chat server (any GPU / NPU backend)."""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    sampling = args.k > 1 or args.temperature > 0
    url = args.api_url.rstrip("/") + "/chat/completions"

    def one(job):
        r, _ = job
        msgs = ([{"role": "system", "content": args.system}] if args.system else []) + \
               [{"role": "user", "content": r["prompt"]}]
        body = {"model": args.api_model, "messages": msgs, "max_tokens": args.max_new_tokens,
                "temperature": (args.temperature or 0.8) if sampling else 0.0}
        for attempt in range(3):
            try:
                resp = requests.post(url, json=body, timeout=600)
                resp.raise_for_status()
                text = resp.json()["choices"][0]["message"]["content"] or ""
                return re.sub(r"<think>.*?</think>", "", text, flags=re.S)
            except Exception as e:
                err = e
        print("  request failed:", err, file=sys.stderr)
        return ""

    jobs = [(r, j) for r in recs for j in range(args.k)]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        flat = list(ex.map(one, jobs))
    return [flat[i * args.k:(i + 1) * args.k] for i in range(len(recs))]


def selftest():
    assert abs(wilson(50, 100)[0] - 0.404) < 0.01 and wilson(0, 0) == (0.0, 0.0)
    assert predict("... bulunur.\nCevap: C", "choice", False) == "C"
    assert predict("doğru seçenek C şıkkıdır", "choice", False) is None
    assert predict("doğru seçenek C şıkkıdır", "choice", True) == "C"
    assert predict("sonuç 12,5 olur", "value", True) == "12,5"
    r = score({"answer": "7", "answer_type": "value"}, ["Cevap: 7", "Cevap: 8"], False)
    assert r["correct"] == [True, False] and r["pass_rate"] == 0.5 and r["has_format"] == [True, True]
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="base model folder/id, or a saved LoRA adapter folder")
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/eval.jsonl"))
    ap.add_argument("--k", type=int, default=1, help="answers sampled per problem")
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy when k=1; k>1 uses 0.8 if unset")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=4, help="sequences per generate call (not problems); lower it if you run out of memory")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--system", help="system prompt text (must match what you trained with; default none)")
    ap.add_argument("--no-think", action="store_true",
                    help="Qwen3 hybrid models: switch thinking off in the chat template. Use it for the BASE model, "
                         "otherwise it spends the token budget on <think> text and scores near zero")
    ap.add_argument("--lenient", action="store_true", help="if there is no 'Cevap:' line, use the last letter/number at the end")
    ap.add_argument("--filter-out", type=Path, help="write the problems with min-pass < pass_rate < max-pass here")
    ap.add_argument("--min-pass", type=float, default=0.0)
    ap.add_argument("--max-pass", type=float, default=1.0)
    ap.add_argument("--api-url", help="OpenAI-compatible server, e.g. http://localhost:8080/v1 (instead of --model)")
    ap.add_argument("--api-model", default="model", help="model name sent to the server")
    ap.add_argument("--workers", type=int, default=4, help="parallel requests in --api-url mode")
    ap.add_argument("--dry-run", action="store_true", help="no model: use reference solutions as the answers")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if not args.data or not (args.model or args.api_url or args.dry_run):
        ap.error("--data and one of --model / --api-url are required (or --dry-run)")

    recs = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    recs = [r for r in recs if r.get("answer") and r.get("prompt")][:args.limit]
    if not recs:
        sys.exit("No records with prompt and answer.")
    if args.dry_run:
        gens = [[(r.get("reference_solution") or "") + f"\n\nCevap: {r['answer']}"] * args.k for r in recs]
    elif args.api_url:
        gens = generate_api(args, recs)
    else:
        gens = generate_all(args, recs)
    results = [score(r, g, args.lenient) for r, g in zip(recs, gens)]
    summarize(recs, results)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_written = []
    with open(args.out, "w", encoding="utf-8") as f:
        for r, g, s in zip(recs, gens, results):
            row = {"id": r.get("id"), "answer": r["answer"], "pass_rate": s["pass_rate"], "preds": s["preds"],
                   "completions": g}
            if META["truncated"]:
                row["truncated"] = META["truncated"][len(rows_written)]
            rows_written.append(1)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("per-problem results:", args.out)
    if args.filter_out:
        keep = [{**r, "pass_rate": s["pass_rate"]} for r, s in zip(recs, results)
                if args.min_pass < s["pass_rate"] < args.max_pass]
        with open(args.filter_out, "w", encoding="utf-8") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"pass-rate filter: kept {len(keep)} of {len(recs)} problems -> {args.filter_out}")
        if args.k < 4:
            print("note: with fewer than 4 samples per problem the filter is very coarse; use --k 4 or more")


if __name__ == "__main__":
    main()
