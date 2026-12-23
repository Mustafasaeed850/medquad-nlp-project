# MedQuAD Assistant – Semantic Search + Fine-tuned LLM for Medical Questions

NLP Project: *Building an End-to-End Intelligent Semantic Search and LLM Assistant*

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Gensim](https://img.shields.io/badge/Gensim-2D6DB5?style=flat)
![Top2Vec](https://img.shields.io/badge/Top2Vec-5B4B8A?style=flat)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=flat&logo=huggingface&logoColor=black)
![Unsloth](https://img.shields.io/badge/Unsloth-1F9D55?style=flat)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

For this project I picked the **healthcare information** domain. The idea is a small assistant where you type a
health question, it finds the most relevant documents from trusted NIH pages using embeddings I trained myself,
and then a small LLM that I fine-tuned writes a short answer from the best document.

**Results**

- **Fine-tuning:** ROUGE-L from 0.187 to 0.235 on 60 questions about diseases that were not in the training data. The facts did not get better, only the style.
- **Search:** Word2Vec alone finds the right document in the top 5 for 39% of 1,000 questions. Combined with keyword search it finds 59%. Keyword search alone does as well (60%), and [Results](#results) explains why.

![Medical words that Word2Vec placed close together](results/figures/w2v_tsne.png)

> ⚠️ This is a student project for learning NLP. It is **not** a medical tool and the answers can be wrong.

---

## What's in this repo

| Task | What I did | Where |
|---|---|---|
| 1. Dataset + preprocessing | MedQuAD, 16,407 Q&A records → **15,505 documents** after cleaning. Cleaning, tokenization, stopwords, lemmatization, vocabulary, EDA | `notebooks/01_preprocessing_eda.ipynb`, `src/preprocess.py` |
| 2. Word2Vec | Skip-gram trained **from scratch** with Gensim (100 dim), similarity tests, PCA + t-SNE, CBOW comparison | `notebooks/02_word2vec_training.ipynb` |
| 3. Semantic search | IDF-weighted document vectors, my own cosine similarity, **Top2Vec** with my Word2Vec embeddings, top 5 results, Recall@5 evaluation | `notebooks/03_semantic_search_top2vec.ipynb`, `src/embeddings.py`, `src/search.py` |
| 4. LLM fine-tuning | 600 train + 60 test instruction examples, **Qwen2.5-1.5B-Instruct** fine-tuned with **Unsloth QLoRA**, base vs fine-tuned evaluation | `src/build_instruction_dataset.py`, `notebooks/04_finetune_unsloth_colab.ipynb` |
| App | Streamlit app: search + topics + (optional) answer generation | `app/app.py` |

```
medquad-nlp-project/
├── app/
│   └── app.py                      # Streamlit app
├── data/
│   ├── raw/medquad.parquet         # original dataset (downloaded from Hugging Face)
│   ├── processed/                  # cleaned documents + vocab (made by notebook 1)
│   └── instructions/               # instruction dataset for fine-tuning (train/test jsonl)
├── models/
│   ├── word2vec/                   # my Word2Vec model + IDF weights
│   ├── search/                     # document vectors + saved Top2Vec model
│   └── lora_adapter/               # my fine-tuned LoRA adapter (74 MB)
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb
│   ├── 02_word2vec_training.ipynb
│   ├── 03_semantic_search_top2vec.ipynb
│   ├── 04_finetune_unsloth_colab.ipynb   # run on Google Colab (GPU)
│   └── src_py/                     # plain .py versions of the notebooks (easier to diff)
├── results/                        # figures + evaluation csv files
├── src/
│   ├── preprocess.py               # cleaning / tokenizing / lemmatizing
│   ├── embeddings.py               # Word2Vec -> document vectors, cosine similarity
│   ├── search.py                   # search engine class used by the app
│   ├── build_instruction_dataset.py
│   └── llm.py                      # loads base model + LoRA adapter for the app
├── requirements.txt
└── requirements-llm.txt            # optional, only for generating answers in the app
```

---

## Dataset

**MedQuAD** (Ben Abacha & Demner-Fushman, 2019) – medical question/answer pairs collected from 12 NIH websites
(MedlinePlus, GARD, NIDDK, NCI, NINDS, ...). I used the Hugging Face copy
[`keivalya/MedQuad-MedicalQnADataset`](https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset)
(columns: `qtype`, `Question`, `Answer`). License of the original dataset: CC BY 4.0.

The raw file is already in `data/raw/`, but if you want to download it again:

```python
from datasets import load_dataset
load_dataset("keivalya/MedQuad-MedicalQnADataset")["train"].to_pandas().to_parquet("data/raw/medquad.parquet")
```

Cleaning steps: drop duplicate answers (590), remove the repeated *Human Phenotype Ontology* template paragraphs that
were in ~2,200 answers (they were dominating the word counts), drop answers under 15 words → **15,505 documents**,
1.5M tokens after preprocessing, vocabulary of 15.6k words (min frequency 3).

---

## Setup

I used **Python 3.11** on Windows. It should work the same on Mac/Linux (just the venv activate command is different).

```bash
git clone https://github.com/Mustafasaeed850/medquad-nlp-project.git
cd medquad-nlp-project

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

The first time `src/preprocess.py` is imported it downloads the NLTK `stopwords` and `wordnet` data automatically.

**Note about Top2Vec:** I pinned `top2vec==1.0.34`. Newer versions (1.0.35+) import PyTorch at startup even if you
don't use any transformer model, which is a big extra download for nothing here.

---

## How to run everything (in order)

All the trained models are already in the repo, so you can **skip straight to step 5** if you only want to try the app.

1. **Notebook 1** – `notebooks/01_preprocessing_eda.ipynb` → creates `data/processed/medquad_clean.csv` and `vocab.json`
2. **Notebook 2** – `notebooks/02_word2vec_training.ipynb` → trains and saves `models/word2vec/` (~1 min on CPU)
3. **Notebook 3** – `notebooks/03_semantic_search_top2vec.ipynb` → document vectors, Top2Vec model, search evaluation (~3 min)
4. **Fine-tuning (Colab)**
   ```bash
   python src/build_instruction_dataset.py     # makes data/instructions/*.jsonl
   ```
   Then open `notebooks/04_finetune_unsloth_colab.ipynb` in Google Colab, choose **Runtime → T4 GPU**, upload the two
   jsonl files from `data/instructions/` and run all cells (~20-25 min). It evaluates base vs fine-tuned and downloads
   `medquad_lora_adapter.zip`. Unzip it into `models/lora_adapter/` (see the README in that folder).
   **My trained adapter is already included in `models/lora_adapter/`, so you only need this step to retrain.**
5. **App**
   ```bash
   streamlit run app/app.py
   ```
   Opens at http://localhost:8501. Search works straight away. To also generate answers with the fine-tuned model:
   ```bash
   pip install -r requirements-llm.txt
   ```
   then tick *"Generate answer with fine-tuned LLM"* in the sidebar. On CPU the first load takes a while (it downloads
   the 3 GB base model once) and each answer takes some seconds.

(Unsloth needs an NVIDIA GPU, which is why step 4 is on Colab. Everything else runs on a normal laptop.)

---

## Results

### Task 1 – EDA highlights
- Very skewed document lengths: median answer 117 words, but the longest is 4,281 words.
- Imbalanced question types: "information" (4,467), "symptoms" (2,728) and "treatment" (2,412) dominate, while
  "complications" has 46 and "support groups" only 1.
- The vocabulary follows Zipf's law (straight line on the log-log plot).
- Preprocessing removes about 45% of the words.

Figures are in `results/figures/` (`qtype_counts.png`, `doc_length_hist.png`, `top30_words.png`, `zipf.png`, `wordcloud.png`).

### Task 2 – Word2Vec

Skip-gram, `vector_size=100, window=5, min_count=3, negative=10, epochs=15` → 15,631 word vectors.

| test | result |
|---|---|
| nearest neighbours | diabetes → mellitus, prediabetes · fever → chill · antibiotic → sulfonamide · pregnancy → miscarriage, trimester |
| related vs unrelated pairs (avg cosine) | **0.64** vs **0.23** |
| odd one out | 4/4 correct (e.g. fever, cough, headache, *gene*) |
| analogy | heart : cardiologist :: skin : **dermatologist** ✔ (other analogies less good) |

In the t-SNE plot genetics words, symptoms and treatments form separate groups, and each disease ends up next to the
thing it's related to (diabetes ↔ insulin, glaucoma ↔ eye, epilepsy ↔ brain). Limitations are discussed at the end of
notebook 2 (one vector per word, OOV words, 2D projections lose most of the variance, small corpus...).

![t-SNE](results/figures/w2v_tsne.png)

### Task 3 – Semantic search

Document vector = IDF-weighted average of my Word2Vec vectors. Top2Vec is given my embedding function as
`embedding_model`, so it searches the same vectors – I checked that my own cosine similarity search returns exactly the
same top 5 as `Top2Vec.query_documents()`. Top2Vec found **23 topics** (some by question type like inheritance /
prevalence / genetic testing, some by body system like digestive, thyroid, eyes, leukemia).

Evaluation: use 1,000 of the dataset's questions as queries and check if their own answer comes back.

| method | Recall@1 | Recall@5 | Recall@20 | MRR |
|---|---|---|---|---|
| random | 0.000 | 0.000 | 0.001 | – |
| Word2Vec mean | 0.136 | 0.301 | 0.487 | 0.217 |
| Word2Vec IDF-weighted (used by Top2Vec) | 0.147 | 0.385 | 0.600 | 0.256 |
| TF-IDF keyword baseline | 0.237 | 0.596 | 0.845 | 0.392 |
| **Hybrid, 20% Word2Vec + 80% TF-IDF** (used in the app) | 0.238 | 0.591 | 0.840 | 0.390 |

To be honest, the simple TF-IDF baseline wins on this test, because the questions contain the exact (often rare)
disease names and keyword matching is perfect for that. Word2Vec is better when the user uses everyday words, e.g.
*"cannot sleep at night"* → **Insomnia** as the first result, *"bones break easily"* → **Osteoporosis**. It fails on
*"yellow skin and eyes"* (should be jaundice). More discussion in notebook 3.

The app therefore uses both together. I chose the 20% on 1,000 other questions (`python -m src.evaluate_search`). On this test
the hybrid is as good as keywords alone, not better. I use it because it can also match words that are not in the document.
In the app the keyword search sees the titles too, because some answers never write the full disease name. In the test they
are left out: with them the search would already know the question, and Recall@5 would look like 0.68.

### Task 4 – Fine-tuning

- **Model:** `unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit` (1.5B params, Apache-2.0)
- **Method:** QLoRA with Unsloth: 4-bit base model, LoRA r=16, alpha=16 on all attention + MLP projections, 2 epochs,
  lr 2e-4, effective batch size 8, loss only on the answer tokens (`train_on_responses_only`)
- **Instruction data:** 600 training examples made from MedQuAD by `src/build_instruction_dataset.py`:
  - answer = first sentences of the official answer (max ~110 words)
  - ~30% of questions paraphrased with templates ("Can you explain what X is in simple terms?")
  - ~30% have the full passage as context (same format the app uses after retrieval)
  - filtered out symptom tables, link lists and mislabeled pages
- **Test set:** 60 questions about diseases that **never appear in training**
- **Metrics:** ROUGE-L, semantic similarity (MiniLM embeddings) to the reference answer, answer length, win rate

Results on the 60 unseen test questions (`results/finetune_metrics.csv`):

| model | ROUGE-L F1 | semantic similarity | avg length (words) | wins (higher sem. sim.) |
|---|---|---|---|---|
| base Qwen2.5-1.5B-Instruct | 0.187 | 0.755 | 75.5 | 24 / 60 |
| **fine-tuned (QLoRA)** | **0.235** | 0.756 | 80.9 | **36 / 60** |

(reference answers are 90 words on average)

Training took only 2.5 min on the T4: 136 steps (Unsloth packs short examples together automatically). Loss went
from ~1.2 to ~0.85 (`results/finetune_loss.png`, it's quite noisy).

**What improved**
- ROUGE-L went up ~26% (0.187 → 0.235) and the fine-tuned model wins 60% of the questions.
- The **style** changed completely: the base model answered 15/60 questions with markdown lists / bold headings,
  the fine-tuned model 0/60. It now writes short NIH-style paragraphs like the references.
- Biggest gains on genetics questions, where MedQuAD has a fixed way of explaining things. ROUGE-L for inheritance
  questions went 0.20 → 0.37 and genetic changes 0.21 → 0.34. Example: for *hereditary cerebral amyloid angiopathy*
  the base model said it's caused by the TTR gene (wrong), the fine-tuned model correctly said the APP gene.

**What didn't improve / limitations**
- **Semantic similarity is basically the same** (0.755 vs 0.756). So the model learned *how* to answer much more
  than *what* to answer. 600 examples for 2 epochs isn't enough to teach new medical facts.
- Both models **hallucinate**, especially numbers. For "How many people are affected by polycythemia vera?" the
  reference says 44–57 per 100,000; the base model said 1 in 250,000 and the fine-tuned one said 1 in 20,000 plus
  a made-up 3:1 male/female ratio, said very confidently. For NBIA the fine-tuned model invented that the most
  common type is "SCA17" (wrong). Frequency questions actually got slightly worse.
- The fine-tuned answers *sound* more authoritative, which makes wrong answers more dangerous. That's why in the
  app the model answers from the retrieved document instead of from memory.
- Sanity check that failed: with the adapter turned off (`disable_adapter`) the model did **not** give exactly the
  same text as the original base model run. I think Unsloth's patched inference doesn't fully switch LoRA off. The
  base numbers in the table are still fine, because those answers were generated *before* LoRA was added.
- Only 60 test questions (2–12 per question type), so per-type numbers are noisy. ROUGE and embedding similarity
  don't measure medical correctness. A real evaluation would need a doctor to check the answers.

All 60 answers side by side (reference / base / fine-tuned) are in `results/finetune_eval_answers.csv`.

---

## Limitations / what I would do next

- Averaged Word2Vec vectors lose word order and negation and can't handle unseen words. Adding them to
  keyword search did not beat keyword search alone. A sentence-transformer would very likely retrieve better.
- MedQuAD has lots of rare genetic diseases and template text, so it doesn't represent everyday health questions well.
- The fine-tuned model is small and trained on only 600 examples, so it mostly learns the answer *style*. It can still
  hallucinate, which is why the app gives it the retrieved document as context.
- Automatic metrics (ROUGE, embedding similarity) don't measure medical correctness – that would need expert review.

## References

- Ben Abacha, A. & Demner-Fushman, D. (2019). *A question-entailment approach to question answering.* BMC Bioinformatics 20, 511. (MedQuAD)
- Mikolov, T. et al. (2013). *Efficient Estimation of Word Representations in Vector Space.*
- Angelov, D. (2020). *Top2Vec: Distributed Representations of Topics.*
- Hu, E. et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* / Dettmers, T. et al. (2023). *QLoRA.*
- Gensim, Top2Vec, Unsloth, Hugging Face Transformers/PEFT/TRL, Streamlit documentation.

## License

The code is under the [MIT License](LICENSE). MedQuAD is CC BY 4.0, and the base model Qwen2.5-1.5B-Instruct is Apache 2.0.
