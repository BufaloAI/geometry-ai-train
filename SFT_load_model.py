import torch
from unsloth import FastLanguageModel
from trl import SFTConfig, SFTTrainer
from datasets import Dataset

from parse_data_sft import dataset

# Modify this relative to data size.
max_length=2048

dataset = Dataset.from_list(dataset)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./Qwen3-4B-unsloth-bnb-4bit",
    max_seq_length=max_length,
    dtype=None,
    load_in_4bit=True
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

training_args = SFTConfig(
    output_dir="sft_output",
    max_length=max_length,
    max_steps=100,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    logging_steps=5,
    logging_first_step=True,
    disable_tqdm=False,
    log_level="info",
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    # For saving checkpoints
    save_strategy="steps",
    save_steps=50,
    save_only_model=False
)

# Optionally tensorboard can be used:
# report_to: "tensorboard",
# tensorboard --logdir ./sft_output
#
# Same can be done with wandb

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

#trainer_stats = trainer.train(resume_from_checkpoint=True)
trainer_stats = trainer.train()

# Saving can be done for QLoRa too:
model.save_pretrained("sft_lora_adapter")
tokenizer.save_pretrained("sft_lora_adapter")
#
# Later, place in model name ("lora_adapter") in model loading.
#
# model.save_pretrained_merged("merged_out", tokenizer, save_method="merged_16bit") call this for direct tensor saving
model.save_pretrained_gguf("modified_qwen_3_4b", tokenizer, quantization_method="q4_k_m")
