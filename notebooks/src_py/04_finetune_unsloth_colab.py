# %% [markdown]
# # Notebook 4 - Fine-tuning an LLM with Unsloth (QLoRA) + Base vs Fine-tuned Evaluation
#
# **Run this on Google Colab with a GPU** (Runtime -> Change runtime type -> T4 GPU). Unsloth needs an
# NVIDIA GPU, my laptop doesn't have one. On a free T4 the whole notebook takes about 20-25 min.
#
# **Model:** `Qwen2.5-1.5B-Instruct` (1.5B params, open weights, Apache-2.0). I picked it because it's in the
# 1B-3B range from the brief, it already follows a chat format, and the 4-bit version fits easily on a T4.
#
# **Method:** QLoRA = the base model is loaded in 4-bit and frozen, and we only train small LoRA adapter
# matrices (rank 16) on the attention + MLP layers. Only ~1% of the parameters are trained.
#
# **Data:** `data/instructions/medquad_instruct_train.jsonl` (600 examples) built by
# `src/build_instruction_dataset.py`. Test = `medquad_instruct_test.jsonl` (60 questions about diseases that
# are NOT in the training set).
#
# Steps: install -> load model -> load data -> LoRA -> train -> evaluate base vs fine-tuned -> save adapter.

# %% [markdown]
# ## 0. Setup
# Upload the two jsonl files to the Colab file panel (or clone the repo, see the cell below).

# %%
%%capture
!pip install unsloth
!pip install rouge_score sentence-transformers

# %%
import os
# Option A: clone the repo (change the url to your fork)
# !git clone https://github.com/<your-username>/medquad-nlp-project.git
# DATA_DIR = "medquad-nlp-project/data/instructions"

# Option B: upload medquad_instruct_train.jsonl and medquad_instruct_test.jsonl manually to /content
DATA_DIR = "/content"
print(os.listdir(DATA_DIR))

# %% [markdown]
# ## 1. Load the base model in 4-bit

# %%
from unsloth import FastLanguageModel
import torch

MAX_SEQ_LEN = 1024
BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LEN,
    dtype=None,            # auto: float16 on T4
    load_in_4bit=True,     # QLoRA
)
print(torch.cuda.get_device_name(0))

# %% [markdown]
# ## 2. Load the instruction dataset and format it with the chat template
#
# The prompt format is the same one the Streamlit app uses (`src/llm.py`), otherwise the model would see
# a different format at inference time.

# %%
from datasets import load_dataset

SYSTEM_PROMPT = ("You are a helpful medical information assistant. Answer clearly and briefly "
                 "using reliable medical knowledge. You do not give personal medical advice.")

def build_messages(instruction, context=""):
    user = instruction if not context else f"{instruction}\n\nPassage:\n{context}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]

train_ds = load_dataset("json", data_files=f"{DATA_DIR}/medquad_instruct_train.jsonl")["train"]
test_ds = load_dataset("json", data_files=f"{DATA_DIR}/medquad_instruct_test.jsonl")["train"]
print(train_ds)
print(test_ds)

def to_text(ex):
    msgs = build_messages(ex["instruction"], ex["input"]) + [{"role": "assistant", "content": ex["output"]}]
    return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}

train_ds = train_ds.map(to_text)
print(train_ds[0]["text"])

# %%
lens = [len(tokenizer(t)["input_ids"]) for t in train_ds["text"]]
print("max tokens:", max(lens), " mean:", sum(lens) / len(lens))

# %% [markdown]
# All examples fit in 1024 tokens.
#
# ## 3. Base model answers (before fine-tuning)
#
# I generate the base model answers first. Later I use the same model with the adapter turned off
# (`disable_adapter`) as a double check, it should give the same thing.

# %%
from tqdm.auto import tqdm

def generate(model, instruction, context="", max_new_tokens=200):
    msgs = build_messages(instruction, context)
    inputs = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             repetition_penalty=1.1, pad_token_id=tokenizer.eos_token_id)
    prompt_len = inputs["input_ids"].shape[1]
    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()

FastLanguageModel.for_inference(model)
base_answers = [generate(model, ex["instruction"]) for ex in tqdm(test_ds)]
print(test_ds[0]["instruction"], "\n->", base_answers[0])

# %% [markdown]
# ## 4. Add LoRA adapters

# %%
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)
model.print_trainable_parameters()

# %% [markdown]
# ## 5. Training
#
# Settings: batch 2 x grad accumulation 4 = effective batch 8, 2 epochs (~150 steps), lr 2e-4, 8-bit AdamW.
# I use `train_on_responses_only` so the loss is only computed on the assistant answer, not on the system
# prompt and question (otherwise the model also "learns" to write questions).

# %%
from trl import SFTTrainer, SFTConfig
from unsloth.chat_templates import train_on_responses_only

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    args=SFTConfig(
        dataset_text_field="text",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        num_train_epochs=2,
        learning_rate=2e-4,
        warmup_steps=10,
        lr_scheduler_type="linear",
        optim="adamw_8bit",
        weight_decay=0.01,
        logging_steps=10,
        seed=3407,
        output_dir="outputs",
        report_to="none",
    ),
)
trainer = train_on_responses_only(trainer,
                                  instruction_part="<|im_start|>user\n",
                                  response_part="<|im_start|>assistant\n")

# %%
FastLanguageModel.for_training(model)   # switch back from inference mode (I used it for the base answers)
stats = trainer.train()
print(f"training time: {stats.metrics['train_runtime'] / 60:.1f} min")

# %%
import matplotlib.pyplot as plt
os.makedirs("results", exist_ok=True)
logs = [l for l in trainer.state.log_history if "loss" in l]
plt.plot([l["step"] for l in logs], [l["loss"] for l in logs], marker="o")
plt.xlabel("step"); plt.ylabel("training loss"); plt.title("QLoRA fine-tuning loss")
plt.savefig("results/finetune_loss.png", dpi=120, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 6. Fine-tuned answers on the same unseen test questions

# %%
FastLanguageModel.for_inference(model)
ft_answers = [generate(model, ex["instruction"]) for ex in tqdm(test_ds)]

# sanity check: adapter disabled should behave like the base model again
with model.disable_adapter():
    check = generate(model, test_ds[0]["instruction"])
print("same as base output:", check == base_answers[0])

# %% [markdown]
# ## 7. Evaluation
#
# There is no perfect automatic metric for open-ended answers, so I use a few:
# - **ROUGE-L F1** vs the reference answer (word overlap, longest common subsequence)
# - **Semantic similarity**: cosine similarity between sentence embeddings (all-MiniLM-L6-v2) of the answer
#   and the reference. This is better than ROUGE when the model says the same thing with different words.
# - **Answer length** in words (the references are short, max ~110 words)
#
# Plus I read through the answers myself (section 8).

# %%
import numpy as np, pandas as pd, json
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util

scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
st = SentenceTransformer("all-MiniLM-L6-v2")
refs = test_ds["output"]

def score(answers):
    rl = [scorer.score(r, a)["rougeL"].fmeasure for r, a in zip(refs, answers)]
    e_ref = st.encode(refs, convert_to_tensor=True)
    e_ans = st.encode(answers, convert_to_tensor=True)
    sim = util.cos_sim(e_ans, e_ref).diagonal().cpu().numpy()
    length = [len(a.split()) for a in answers]
    return np.array(rl), sim, np.array(length)

b_rl, b_sim, b_len = score(base_answers)
f_rl, f_sim, f_len = score(ft_answers)

metrics = pd.DataFrame({
    "model": ["base Qwen2.5-1.5B-Instruct", "fine-tuned (QLoRA)"],
    "ROUGE-L F1": [b_rl.mean(), f_rl.mean()],
    "semantic similarity": [b_sim.mean(), f_sim.mean()],
    "avg answer length (words)": [b_len.mean(), f_len.mean()],
    "win rate (sem. sim.)": [(b_sim > f_sim).mean(), (f_sim > b_sim).mean()],
}).round(3)
print("reference avg length:", np.mean([len(r.split()) for r in refs]).round(1))
metrics

# %%
results = pd.DataFrame({
    "question": test_ds["instruction"], "qtype": test_ds["qtype"], "reference": refs,
    "base_answer": base_answers, "finetuned_answer": ft_answers,
    "base_rougeL": b_rl, "ft_rougeL": f_rl, "base_sim": b_sim, "ft_sim": f_sim,
})
results.to_csv("results/finetune_eval_answers.csv", index=False)
metrics.to_csv("results/finetune_metrics.csv", index=False)
results.groupby("qtype")[["base_sim", "ft_sim"]].mean().round(3)

# %% [markdown]
# ## 8. Looking at some examples side by side

# %%
for i in [0, 7, 15, 30, 45]:
    if i >= len(results):
        continue
    r = results.iloc[i]
    print("=" * 100)
    print("Q:", r.question)
    print("\nREFERENCE:", r.reference)
    print("\nBASE:", r.base_answer)
    print("\nFINE-TUNED:", r.finetuned_answer)

# %% [markdown]
# ### Observations (from my run)
#
# | model | ROUGE-L F1 | semantic similarity | avg length | wins |
# |---|---|---|---|---|
# | base | 0.187 | 0.755 | 75.5 words | 24 / 60 |
# | fine-tuned | **0.235** | 0.756 | 80.9 words | **36 / 60** |
#
# Training took 2.5 min, 136 steps (Unsloth packed the short examples together). Loss went from ~1.2 to ~0.85
# (noisy, but going down).
#
# **Improvements**
# - ROUGE-L is ~26% higher and the fine-tuned model wins 60% of the questions.
# - Style: the base model used markdown lists / bold headings in 15 of 60 answers, the fine-tuned model in 0. It now
#   writes short paragraphs like the NIH pages (e.g. for diabetic retinopathy treatment the base model gave a 6-item
#   numbered list, the fine-tuned one a 4-sentence paragraph).
# - Genetics questions improved the most (ROUGE-L inheritance 0.20 -> 0.37, genetic changes 0.21 -> 0.34), because
#   MedQuAD explains inheritance with the same phrases every time ("inherited in an autosomal recessive pattern, which
#   means both copies of the gene..."). For hereditary cerebral amyloid angiopathy the base model blamed the TTR gene
#   (wrong) and the fine-tuned model correctly said APP.
#
# **Limitations**
# - Semantic similarity didn't change (0.755 vs 0.756), so the model learned the *style* much more than new *facts*.
# - Both models hallucinate. Numbers are the worst: polycythemia vera prevalence is 44-57 per 100,000 in the
#   reference, the base model said 1 in 250,000 and the fine-tuned model 1 in 20,000 plus an invented 3:1 sex ratio.
#   For NBIA the fine-tuned model made up that the most common type is "SCA17". Frequency questions got a bit worse.
# - Because the fine-tuned answers sound more like an official source, the wrong ones are more convincing. That's a
#   good reason to give the model the retrieved document as context (what the app does).
# - The `disable_adapter` sanity check printed **False**: with the adapter turned off the output was not identical
#   to the original base run. Probably Unsloth's patched inference doesn't fully turn LoRA off. The base numbers
#   are still valid because they were generated before the LoRA layers were added.
# - Only 60 test questions, 2-12 per type, so per-type numbers are noisy.
# - ROUGE punishes correct answers with different wording, and embedding similarity can be high for fluent but wrong
#   answers. Checking medical correctness properly would need an expert.
# - Not a medical device; outputs can be wrong.
#
# ## 9. Save the LoRA adapter
#
# The adapter is only ~70 MB (vs ~3 GB for the full model). I download it and put it in
# `models/lora_adapter/` in the repo.

# %%
ADAPTER_DIR = "medquad_lora_adapter"
model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)
!ls -lh {ADAPTER_DIR}

# %%
!zip -r medquad_lora_adapter.zip {ADAPTER_DIR} results
from google.colab import files
files.download("medquad_lora_adapter.zip")

# %% [markdown]
# Optional: push the adapter to the Hugging Face Hub so the app can download it (needs a HF token with write access).

# %%
# from huggingface_hub import login
# login()
# model.push_to_hub("<your-hf-username>/medquad-qwen2.5-1.5b-lora")
# tokenizer.push_to_hub("<your-hf-username>/medquad-qwen2.5-1.5b-lora")

# %% [markdown]
# Optional: also export a merged GGUF for running with llama.cpp / Ollama on CPU.

# %%
# model.save_pretrained_gguf("medquad_gguf", tokenizer, quantization_method="q4_k_m")
