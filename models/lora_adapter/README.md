# Fine-tuned LoRA adapter

This is my QLoRA adapter for `Qwen2.5-1.5B-Instruct`, trained with Unsloth in
`notebooks/04_finetune_unsloth_colab.ipynb` (Colab T4 GPU, 600 examples, 2 epochs, LoRA r=16, alpha=16).

- `adapter_model.safetensors` - the LoRA weights (~74 MB, only the small adapter matrices, not the full model)
- `adapter_config.json` - LoRA settings (which layers, rank, ...)
- tokenizer files - copied from the base model

The adapter was trained on the 4-bit `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit`, but the LoRA weights also fit the
normal `Qwen/Qwen2.5-1.5B-Instruct`, which is what the app loads on CPU (`src/llm.py`).

How to use it in Python:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
model = PeftModel.from_pretrained(base, "models/lora_adapter")
```

To retrain it, run notebook 4 on Colab and replace the files in this folder with the ones from
`medquad_lora_adapter.zip`.
