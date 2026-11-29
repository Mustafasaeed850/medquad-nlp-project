# %% [markdown]
# # Notebook 1 - Dataset Collection, Preprocessing and EDA
#
# **Domain:** Healthcare information (medical question answering)
#
# **Dataset:** MedQuAD (Medical Question Answering Dataset) by Ben Abacha & Demner-Fushman (2019).
# It was built from 12 trusted NIH websites (MedlinePlus, GARD, NIDDK, NCI, ...). I am using the
# version uploaded to Hugging Face: `keivalya/MedQuad-MedicalQnADataset`. Every record has a
# question type (`qtype`), a `Question` and an `Answer`.
#
# Why I picked this dataset:
# - it's way more than 500 records (~16k), so Word2Vec has enough text to learn something
# - the answers are written by medical sites so the language is consistent
# - it has questions + answers, which I can reuse later for the search evaluation and the instruction dataset
#
# In this notebook:
# 1. load the data and remove duplicates / empty rows
# 2. text cleaning, tokenization, stopword removal, lemmatization
# 3. vocabulary construction
# 4. EDA (document stats, word frequencies, Zipf's law, word cloud)
# 5. save the processed data for the next notebooks

# %%
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

sys.path.append("..")   # so I can import from src/
from src.preprocess import clean_text, tokenize, preprocess, build_vocab, remove_boilerplate, STOPWORDS

sns.set_style("whitegrid")
os.makedirs("../results/figures", exist_ok=True)
os.makedirs("../data/processed", exist_ok=True)

# %% [markdown]
# ## 1. Load the data
#
# The raw file was downloaded once with:
# ```python
# from datasets import load_dataset
# ds = load_dataset("keivalya/MedQuad-MedicalQnADataset")["train"]
# ds.to_pandas().to_parquet("data/raw/medquad.parquet")
# ```
# (or the parquet link in the README). I keep the parquet in the repo so the notebooks run offline.

# %%
df = pd.read_parquet("../data/raw/medquad.parquet")
print(df.shape)
df.head()

# %%
df.info()

# %%
print("missing values:\n", df.isna().sum())
print("\nduplicate rows:", df.duplicated().sum())
print("duplicate answers:", df.duplicated(subset="Answer").sum())

# %% [markdown]
# There are some exact duplicates and quite a few repeated answers (same answer text copied
# under different question types). For a search engine, duplicate documents are annoying because
# the top 5 results would just be the same text 2-3 times, so I drop duplicate answers.

# %%
df = df.dropna(subset=["Question", "Answer"])
df = df.drop_duplicates(subset="Answer").reset_index(drop=True)

# remove the repeated Human Phenotype Ontology template text (see markdown below)
has_hpo = df["Answer"].str.contains("Human Phenotype Ontology")
print("answers with the HPO template:", has_hpo.sum())
df["Answer"] = df["Answer"].apply(remove_boilerplate)

# remove very short answers, some of them are just "Yes" or a single sentence pointing to another page
df["n_words_raw"] = df["Answer"].str.split().str.len()
df = df[df["n_words_raw"] >= 15].reset_index(drop=True)
df["doc_id"] = np.arange(len(df))
print("documents after cleaning:", len(df))

# %% [markdown]
# About the HPO template: when I first looked at the bigrams (section 4.5), "sign symptom" (~17.5k),
# "human phenotype" and "phenotype ontology" (~4.5k each) were the top bigrams. It turned out ~2200 answers from GARD
# contain the exact same two template paragraphs ("The Human Phenotype Ontology provides the following list
# of signs and symptoms ... Sometimes, no information on frequency is available...") around a symptom table.
# That text says nothing about the disease, so `remove_boilerplate()` cuts it out with two regexes and keeps
# only the actual symptom list.
#
# Still way above the 500 document requirement.
#
# ## 2. Text preprocessing
#
# The functions are in `src/preprocess.py` (so the app can reuse them). Steps:
#
# | step | what it does |
# |---|---|
# | cleaning | lowercase, remove urls, html tags, text in brackets, punctuation |
# | tokenization | regex tokenizer that keeps hyphenated words (e.g. `covid-19`, `x-ray`) |
# | stopwords | NLTK english list **minus** negations (no/not) + some domain words that are in every answer |
# | lemmatization | WordNet lemmatizer (`kidneys -> kidney`, `infections -> infection`) |
#
# Example on one document:

# %%
sample = df.loc[3, "Answer"][:400]
print("ORIGINAL:\n", sample, "\n")
print("CLEANED:\n", clean_text(sample), "\n")
print("TOKENS:\n", tokenize(clean_text(sample))[:30], "\n")
print("FINAL (stopwords removed + lemmatized):\n", preprocess(sample)[:30])

# %% [markdown]
# Why the extra domain stopwords? Some filler words appear in a huge share of the answers, so they don't help
# to tell documents apart:

# %%
for w in ["may", "also", "people", "include", "called"]:
    share = df["Answer"].str.lower().str.contains(rf"\b{w}\b").mean()
    print(f"'{w}' appears in {share:.0%} of answers")

# %%
print("number of stopwords used:", len(STOPWORDS))
print("'not' in stopwords?", "not" in STOPWORDS)

# %% [markdown]
# Now run it on the whole dataset. I make a `text` column = question + answer, because the
# question usually contains the disease name and is useful context. I use the stopword-removed
# tokens for Word2Vec as well, so the context windows are filled with content words instead of
# "the", "of", "is".

# %%
%%time
df["text"] = df["Question"] + " " + df["Answer"]
df["tokens"] = df["text"].apply(preprocess)
df["n_tokens"] = df["tokens"].str.len()
df[["Question", "tokens", "n_tokens"]].head()

# %% [markdown]
# ## 3. Vocabulary construction
#
# Counting all lemmas and keeping the ones that appear at least 3 times (rare words are mostly
# typos or super specific gene names that Word2Vec can't learn anyway). Index 0 is reserved for `<unk>`.

# %%
word2idx, counts = build_vocab(df["tokens"], min_freq=3)
total_tokens = sum(counts.values())
print(f"total tokens:            {total_tokens:,}")
print(f"unique words (types):    {len(counts):,}")
print(f"vocab size (freq >= 3):  {len(word2idx):,}")
print(f"words seen only once:    {sum(1 for c in counts.values() if c == 1):,}")
coverage = sum(c for w, c in counts.items() if w in word2idx) / total_tokens
print(f"token coverage of vocab: {coverage:.1%}")

# %%
with open("../data/processed/vocab.json", "w") as f:
    json.dump(word2idx, f)

# %% [markdown]
# ## 4. Exploratory Data Analysis
#
# ### 4.1 Question types

# %%
plt.figure(figsize=(10, 5))
order = df["qtype"].value_counts().index
sns.countplot(data=df, y="qtype", order=order, color="steelblue")
plt.title("Number of documents per question type")
plt.xlabel("count"); plt.ylabel("")
plt.tight_layout()
plt.savefig("../results/figures/qtype_counts.png", dpi=120)
plt.show()

# %% [markdown]
# The dataset is imbalanced: most records are "information" (what is X?), symptoms and treatment.
# Some types are tiny, "complications" has 46 rows and "support groups" only 1.
#
# ### 4.2 Document length statistics

# %%
df["n_words_raw"].describe().round(1)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].hist(df["n_words_raw"].clip(upper=1000), bins=50, color="steelblue")
ax[0].set_title("Answer length (words, clipped at 1000)")
ax[0].set_xlabel("words")
ax[1].hist(df["n_tokens"].clip(upper=600), bins=50, color="darkorange")
ax[1].set_title("Tokens after preprocessing (clipped at 600)")
ax[1].set_xlabel("tokens")
plt.tight_layout()
plt.savefig("../results/figures/doc_length_hist.png", dpi=120)
plt.show()

# %%
reduction = 1 - df["n_tokens"].sum() / df["n_words_raw"].sum()
print(f"preprocessing removed about {reduction:.0%} of the words")
df.groupby("qtype")["n_words_raw"].median().sort_values(ascending=False).head(10)

# %% [markdown]
# The lengths are very right-skewed: the median answer is short but some answers are really long
# (full articles). Preprocessing removes roughly half the words, mostly stopwords.
#
# ### 4.3 Word frequency distribution

# %%
top30 = counts.most_common(30)
plt.figure(figsize=(10, 7))
sns.barplot(x=[c for _, c in top30], y=[w for w, _ in top30], color="seagreen")
plt.title("Top 30 most frequent words (after preprocessing)")
plt.xlabel("frequency")
plt.tight_layout()
plt.savefig("../results/figures/top30_words.png", dpi=120)
plt.show()

# %% [markdown]
# After removing the template, "sign symptom" dropped to ~6k (what's left comes from the questions and from
# answers that start by repeating the question), and the ontology bigrams are gone.
#
# Makes sense for a medical corpus: the top words are general medical words (disease, symptom, gene, treatment ...).
# Filler words like "may" and "also" don't show up because they're in `DOMAIN_STOPWORDS`.
#
# ### 4.4 Zipf's law check

# %%
freqs = np.array(sorted(counts.values(), reverse=True))
ranks = np.arange(1, len(freqs) + 1)
plt.figure(figsize=(6, 4))
plt.loglog(ranks, freqs, marker=".", linestyle="none", markersize=2)
plt.loglog(ranks, freqs[0] / ranks, "r--", label="ideal Zipf (1/rank)")
plt.xlabel("rank (log)"); plt.ylabel("frequency (log)")
plt.title("Zipf plot of the vocabulary")
plt.legend()
plt.tight_layout()
plt.savefig("../results/figures/zipf.png", dpi=120)
plt.show()

# %% [markdown]
# Roughly a straight line on the log-log plot, so the corpus follows Zipf's law like normal
# natural language: a few words are super common and there's a long tail of rare words.
#
# ### 4.5 Bigrams and word cloud

# %%
bigrams = Counter()
for toks in df["tokens"]:
    bigrams.update(zip(toks, toks[1:]))
pd.DataFrame([(" ".join(b), c) for b, c in bigrams.most_common(15)], columns=["bigram", "count"])

# %%
from wordcloud import WordCloud
wc = WordCloud(width=1000, height=450, background_color="white", colormap="viridis",
               max_words=150).generate_from_frequencies(counts)
plt.figure(figsize=(12, 5.5))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.tight_layout()
plt.savefig("../results/figures/wordcloud.png", dpi=120)
plt.show()

# %% [markdown]
# ### 4.6 Most characteristic words per question type
#
# Just raw frequency per qtype is dominated by the same general words, so I use a simple ratio:
# frequency inside the qtype divided by overall frequency (only words with count >= 50).

# %%
for qt in ["symptoms", "treatment", "genetic changes", "prevention"]:
    if qt not in df["qtype"].values:
        continue
    c = Counter()
    for toks in df.loc[df["qtype"] == qt, "tokens"]:
        c.update(toks)
    n_qt = sum(c.values())
    score = {w: (c[w] / n_qt) / (counts[w] / total_tokens) for w in c if counts[w] >= 50}
    best = sorted(score, key=score.get, reverse=True)[:10]
    print(f"{qt:16s} -> {', '.join(best)}")

# %% [markdown]
# Mostly fits the categories: prevention has vaccine / wash / clothing / smoker, genetic changes has protein
# words (actin, subunit, transcription), treatment has palliative / adjuvant / oncologist. The symptoms category
# is full of very technical terms (babinski, dolichocephaly ...) because most symptom answers are the GARD symptom
# tables, which use clinical phenotype names instead of everyday words like "pain" or "fever".
#
# ## 5. Save processed data

# %%
out = df[["doc_id", "qtype", "Question", "Answer", "n_words_raw", "n_tokens"]].copy()
out["tokens"] = df["tokens"].apply(" ".join)   # store as space separated string
out.to_csv("../data/processed/medquad_clean.csv", index=False)
print(out.shape)
out.head(3)

# %% [markdown]
# ## Summary
#
# - Started from ~16k MedQuAD records, ended with the cleaned set above after removing duplicate / very short answers.
# - Preprocessing pipeline: cleaning -> regex tokenization -> stopwords (kept negations) -> WordNet lemmatization.
# - Vocabulary with min frequency 3 covers almost all tokens.
# - The corpus is skewed in both document length and question type, and follows Zipf's law.
#
# Next notebook: train Word2Vec on these tokens.
