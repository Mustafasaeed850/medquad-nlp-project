"""
Loads the fine-tuned model (base Qwen2.5-1.5B-Instruct + my LoRA adapter) for the app.

This is optional: the search part of the app works without it. Needs
`pip install -r requirements-llm.txt` (torch, transformers, peft).
Runs on CPU (slow, ~20-60s per answer on my laptop) or GPU if available.
"""

import os

from src.embeddings import ROOT

ADAPTER_DIR = os.environ.get("MEDQUAD_ADAPTER", os.path.join(ROOT, "models", "lora_adapter"))
# the adapter was trained on the 4-bit unsloth version, but the LoRA weights fit
# the normal (non quantised) model too, which is what we can use on CPU
BASE_MODEL = os.environ.get("MEDQUAD_BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

# must be the same as in notebook 04
SYSTEM_PROMPT = ("You are a helpful medical information assistant. Answer clearly and briefly "
                 "using reliable medical knowledge. You do not give personal medical advice.")


def build_messages(instruction, context=""):
    user = instruction if not context else f"{instruction}\n\nPassage:\n{context}"
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


def adapter_available():
    return os.path.exists(os.path.join(ADAPTER_DIR, "adapter_config.json"))


class MedAssistant:
    def __init__(self, use_adapter=True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=dtype)
        if use_adapter and adapter_available():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, ADAPTER_DIR)
            self.name = "fine-tuned (QLoRA adapter)"
        else:
            self.name = "base model (no adapter found)"
        self.model = model.to(self.device).eval()

    def answer(self, question, context="", max_new_tokens=200):
        if context:
            instruction = f"Answer the question using only the information in the passage.\nQuestion: {question}"
            context = " ".join(context.split()[:250])   # same truncation as training data
        else:
            instruction = question
        msgs = build_messages(instruction, context)
        inputs = self.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                                    return_dict=True).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      repetition_penalty=1.1, pad_token_id=self.tokenizer.eos_token_id)
        prompt_len = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()
