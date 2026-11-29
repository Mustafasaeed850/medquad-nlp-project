# LoRA adapter goes here

This folder is empty until you run `notebooks/04_finetune_unsloth_colab.ipynb` on Colab.

At the end of that notebook a zip is downloaded (`medquad_lora_adapter.zip`). Unzip it and copy the
**contents** of the `medquad_lora_adapter/` folder in here, so it looks like:

```
models/lora_adapter/
    adapter_config.json
    adapter_model.safetensors
    tokenizer.json, tokenizer_config.json, ...
```

The adapter is ~70 MB so it can go in the GitHub repo normally (limit is 100 MB per file).
If you pushed it to the Hugging Face Hub instead, download it with:

```
huggingface-cli download <your-hf-username>/medquad-qwen2.5-1.5b-lora --local-dir models/lora_adapter
```

The app (`src/llm.py`) loads `Qwen/Qwen2.5-1.5B-Instruct` and puts this adapter on top.
