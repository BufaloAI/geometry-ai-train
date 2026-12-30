from unsloth import FastLanguageModel

name, load_in_4bit = "grpo_output_lora_adapter", True        # First run: same setting as training
# name, load_in_4bit = "merged_model", False  # Second run

model, tokenizer = FastLanguageModel.from_pretrained(name, load_in_4bit = load_in_4bit)
FastLanguageModel.for_inference(model)

prompts = [
    "0 ile 10000 arasındaki sayılardan kaç tanesinin rakamları toplamı 7 dir? Lütfen bulduğun şıkkı cevap anahtarına göre doğru belirt.\n\nA) 90\n\nB) 105\n\nC) 110\n\nD) 120\n\nE) 240",
    "$a_1 = 1$ ve $n>1$ için, $a_n = \\left\\lfloor \\dfrac{n^3}{a_{n-1}} \\right\\rfloor$ olarak tanımlanıyor. Buna göre, $f(n) = \\sum_{k=0}^{n} a_{2k+1}$ ise, $f(100)$ kaçtır?"
]
for prompt in prompts:
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt = True,
        tokenize = True, return_dict = True, return_tensors = "pt",
    ).to("cuda")
    output = model.generate(**inputs, do_sample = False, max_new_tokens = 1000)
    print(tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens = True))
