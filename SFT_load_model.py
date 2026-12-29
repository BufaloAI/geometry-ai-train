import os
import torch
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer
from datasets import Dataset

from parse_data_sft import dataset, eval_dataset

# Modify this relative to data size.
max_length = 2048

# Machine switches (environment variables):
#   8 GB laptop (default):  python SFT_load_model.py
#   quick test (200 examples, 30 steps):  SMOKE=1 python SFT_load_model.py
#   16 GB PC, 16-bit LoRA instead of 4-bit:  LOAD_4BIT=0 BASE_MODEL=unsloth/Qwen3-4B python SFT_load_model.py
BASE_MODEL = os.environ.get("BASE_MODEL", "./Qwen3-4B-unsloth-bnb-4bit")
LOAD_4BIT = os.environ.get("LOAD_4BIT", "1") == "1"
SMOKE = os.environ.get("SMOKE") == "1"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=max_length,
    dtype=None,
    load_in_4bit=LOAD_4BIT
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3169
)


def keep_short(rows, name):
    """Examples longer than max_length are cut off by the trainer - and the cut removes the final answer. Drop them."""
    kept = []
    for ex in rows:
        text = tokenizer.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False)
        if len(tokenizer(text).input_ids) <= max_length:
            kept.append(ex)
    print(f"{name}: kept {len(kept)} of {len(rows)} examples (dropped {len(rows) - len(kept)} longer than {max_length} tokens)")
    return kept


dataset = Dataset.from_list(keep_short(dataset, "train"))
eval_dataset = Dataset.from_list(keep_short(eval_dataset, "val"))
if SMOKE:
    dataset = dataset.select(range(min(200, len(dataset))))

training_args = SFTConfig(
    output_dir="sft_output",
    max_length=max_length,
    # The first run used max_steps=100 with batch 1 x accum 4 = 400 examples, about 0.2 epoch. Use whole epochs:
    **({"max_steps": 30} if SMOKE else {"num_train_epochs": 2}),
    # The default learning rate (2e-5 in recent TRL, 5e-5 in plain transformers) is far too low for LoRA;
    # 2e-4 is the usual QLoRA value.
    learning_rate=2e-4,
    warmup_ratio=0.05,
    lr_scheduler_type="cosine",
    optim="adamw_8bit",
    weight_decay=0.01,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    per_device_eval_batch_size=1,
    eval_strategy="steps",               # validation loss, so you can see over-fitting
    eval_steps=100,
    logging_steps=10,
    logging_first_step=True,
    disable_tqdm=False,
    log_level="info",
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    # For saving checkpoints
    save_strategy="steps",
    save_steps=200,
    save_total_limit=2,
    save_only_model=False,
    seed=3169,
    report_to="none",
)
# prompt/completion data: the loss is computed on the completion only (the TRL default for this format).
# Optionally tensorboard can be used: report_to="tensorboard", then  tensorboard --logdir ./sft_output

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    eval_dataset=eval_dataset,
)

# trainer_stats = trainer.train(resume_from_checkpoint=True)
trainer_stats = trainer.train()
print(f"peak VRAM reserved: {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")

# Saving can be done for QLoRa too:
adapter_dir = "sft_lora_adapter_smoke" if SMOKE else "sft_lora_adapter"
model.save_pretrained(adapter_dir)
tokenizer.save_pretrained(adapter_dir)
#
# Later, place the adapter folder in the model name when loading (GRPO_train.py and eval_model.py do this).
#
# Merged 16-bit weights / GGUF only after a run you are happy with:  EXPORT=1 python SFT_load_model.py
if os.environ.get("EXPORT") and not SMOKE:
    model.save_pretrained_merged("merged_out", tokenizer, save_method="merged_16bit")
    model.save_pretrained_gguf("modified_qwen_3_4b", tokenizer, quantization_method="q4_k_m")
