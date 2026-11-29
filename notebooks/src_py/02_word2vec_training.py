# %% [markdown]
# # Notebook 2 - Training Word2Vec from scratch (Gensim)
#
# Here I train my own word embeddings on the MedQuAD tokens from notebook 1. No pretrained
# vectors are used, the model starts from random weights.
#
# **CBOW or Skip-gram?** I went with **Skip-gram** (`sg=1`). From the lecture / the original
# Mikolov paper, skip-gram is slower but works better for rare words, and medical text has a lot of
# rare-ish words (disease names, drug names) that only appear a few dozen times. I also train a quick
# CBOW model at the end just to compare.

# %%
import sys, os, time, logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec

sys.path.append("..")
os.makedirs("../models/word2vec", exist_ok=True)
os.makedirs("../results/figures", exist_ok=True)

SEED = 42

# %%
df = pd.read_csv("../data/processed/medquad_clean.csv")
sentences = df["tokens"].str.split().tolist()
print("documents:", len(sentences))
print("example:", sentences[0][:20])

# %% [markdown]
# ## 1. Training
#
# Hyperparameters I used:
#
# | param | value | why |
# |---|---|---|
# | vector_size | 100 | standard size, corpus is not huge so 300 would probably overfit |
# | window | 5 | 5 words each side |
# | min_count | 3 | same as the vocab threshold in notebook 1 |
# | sg | 1 | skip-gram |
# | negative | 10 | negative sampling, 5-20 is recommended for small datasets |
# | epochs | 15 | default 5 is too few for ~2M tokens |
#
# I added a callback to print the loss after each epoch to see if it is still going down.
# (Note: gensim reports the *cumulative* loss, so I subtract the previous value.)

# %%
class LossLogger(CallbackAny2Vec):
    def __init__(self):
        self.epoch, self.prev, self.losses = 0, 0, []
    def on_epoch_end(self, model):
        cum = model.get_latest_training_loss()
        loss = cum - self.prev
        self.prev = cum
        self.losses.append(loss)
        self.epoch += 1
        print(f"epoch {self.epoch:2d}  loss {loss:,.0f}")

logger = LossLogger()
t0 = time.time()
w2v = Word2Vec(
    sentences=sentences,
    vector_size=100,
    window=5,
    min_count=3,
    sg=1,
    negative=10,
    epochs=15,
    workers=4,
    seed=SEED,
    compute_loss=True,
    callbacks=[logger],
)
print(f"\ntraining took {time.time() - t0:.1f}s")
print("vocab size:", len(w2v.wv))

# %%
plt.figure(figsize=(6, 3.5))
plt.plot(range(1, len(logger.losses) + 1), logger.losses, marker="o")
plt.title("Skip-gram training loss per epoch")
plt.xlabel("epoch"); plt.ylabel("loss")
plt.tight_layout()
plt.savefig("../results/figures/w2v_loss.png", dpi=120)
plt.show()

# %% [markdown]
# The loss drops a lot in the first epochs (it roughly halves from epoch 1 to epoch 15) but it's quite jumpy from epoch to
# epoch. gensim's loss reporting is known to be noisy (especially with several worker threads), so I only look at
# the overall trend. Also note: with `workers=4` the training is not 100% reproducible even with a fixed seed.

# %%
w2v.save("../models/word2vec/medquad_w2v.model")
w2v.wv.save("../models/word2vec/medquad_w2v.kv")   # just the vectors, smaller + faster to load in the app
print("saved")

# %% [markdown]
# ## 2. Looking at the embeddings
#
# Each word is now a 100-dim vector:

# %%
print(w2v.wv["diabetes"][:10], "...")
print("shape:", w2v.wv["diabetes"].shape)

# %% [markdown]
# ## 3. Evaluating semantic similarity
#
# There is no standard medical word-similarity benchmark that fits this small corpus, so I evaluate it
# in 4 ways:
# 1. nearest neighbours of medical words (qualitative)
# 2. cosine similarity of word pairs I expect to be related vs unrelated
# 3. odd-one-out test
# 4. analogies
#
# ### 3.1 Nearest neighbours

# %%
test_words = ["diabetes", "cancer", "heart", "kidney", "fever", "insulin",
              "antibiotic", "pregnancy", "seizure", "depression", "mutation", "vaccine"]

rows = {}
for w in test_words:
    if w in w2v.wv:
        rows[w] = [f"{n} ({s:.2f})" for n, s in w2v.wv.most_similar(w, topn=6)]
pd.DataFrame(rows).T

# %% [markdown]
# Most of the neighbours make sense medically, e.g. kidney is close to renal stuff, insulin is close to
# glucose/diabetes related words, seizure is near epilepsy words. Some neighbours are only "related by
# context" and not synonyms, which is expected: Word2Vec learns words that appear in similar contexts,
# which includes opposites and co-occurring things, not only synonyms.
#
# ### 3.2 Related vs unrelated pairs

# %%
related = [("heart", "cardiac"), ("kidney", "renal"), ("tumor", "cancer"), ("insulin", "glucose"),
           ("lung", "pulmonary"), ("infection", "bacteria"), ("seizure", "epilepsy"), ("bone", "fracture")]
unrelated = [("heart", "skin"), ("kidney", "eye"), ("insulin", "fracture"), ("vaccine", "tumor"),
             ("seizure", "rash"), ("pregnancy", "cholesterol"), ("lung", "tooth"), ("gene", "injury")]

def pair_table(pairs, label):
    out = []
    for a, b in pairs:
        if a in w2v.wv and b in w2v.wv:
            out.append((label, a, b, w2v.wv.similarity(a, b)))
    return out

sim_df = pd.DataFrame(pair_table(related, "related") + pair_table(unrelated, "unrelated"),
                      columns=["group", "word1", "word2", "cosine"])
display(sim_df.round(3))
print(sim_df.groupby("group")["cosine"].mean().round(3))

# %% [markdown]
# The related pairs have a clearly higher average cosine similarity than the unrelated pairs, so the
# embeddings capture something real.
#
# ### 3.3 Odd one out

# %%
groups = [
    ["heart", "lung", "kidney", "insulin"],
    ["fever", "cough", "headache", "gene"],
    ["antibiotic", "chemotherapy", "surgery", "chromosome"],
    ["diabetes", "asthma", "arthritis", "hospital"],
]
for g in groups:
    g = [w for w in g if w in w2v.wv]
    print(g, "->", w2v.wv.doesnt_match(g))

# %% [markdown]
# ### 3.4 Analogies
#
# The famous king - man + woman = queen example needs a big general corpus. I tried some medical ones:

# %%
# a : b :: c : ?   ->   vector(b) - vector(a) + vector(c)
analogies = [
    ("heart", "cardiologist", "skin"),      # expected: dermatologist
    ("diabetes", "insulin", "asthma"),      # expected: inhaler / corticosteroid
    ("kidney", "renal", "liver"),           # expected: hepatic
]
for a, b, c in analogies:
    if all(w in w2v.wv for w in (a, b, c)):
        res = w2v.wv.most_similar(positive=[b, c], negative=[a], topn=5)
        print(f"{a} : {b} :: {c} : ?  ->", [w for w, _ in res])

# %% [markdown]
# Analogies are hit or miss. heart : cardiologist :: skin : ? gives **dermatologist** as the top answer (and the
# rest of the list are other specialists), which I didn't expect to work this well. The other two don't find the
# expected word exactly, but diabetes : insulin :: asthma : ? gives *inhaled* and *quick-relief* (as in
# "quick-relief inhaler"), so it's in the right area. kidney : renal :: liver : ? doesn't give "hepatic" at all. With only ~15k documents there aren't enough examples of each relation for the vector offsets to
# be consistent.
#
# ## 4. Visualizing the embeddings (PCA and t-SNE)
#
# I picked words from 5 categories and coloured them by category to see if they cluster.

# %%
categories = {
    "organs":     ["heart", "lung", "kidney", "liver", "brain", "skin", "bone", "stomach", "pancreas", "intestine", "eye", "muscle"],
    "symptoms":   ["fever", "pain", "cough", "fatigue", "nausea", "headache", "rash", "dizziness", "vomiting", "swelling", "itching", "weakness"],
    "treatments": ["surgery", "chemotherapy", "antibiotic", "radiation", "transplant", "medication", "therapy", "insulin", "vaccine", "dialysis", "steroid", "inhaler"],
    "genetics":   ["gene", "mutation", "chromosome", "dna", "protein", "inherited", "recessive", "dominant", "allele", "variant", "copy", "parent"],
    "diseases":   ["diabetes", "cancer", "asthma", "arthritis", "pneumonia", "hepatitis", "leukemia", "anemia", "epilepsy", "glaucoma", "lupus", "influenza"],
}
words, labels = [], []
for cat, ws in categories.items():
    for w in ws:
        if w in w2v.wv:
            words.append(w); labels.append(cat)
X = np.array([w2v.wv[w] for w in words])
print(len(words), "words plotted")

# %%
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

colors = dict(zip(categories, ["tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange"]))

def scatter(coords, title, path):
    plt.figure(figsize=(9, 7))
    for cat in categories:
        idx = [i for i, l in enumerate(labels) if l == cat]
        plt.scatter(coords[idx, 0], coords[idx, 1], c=colors[cat], label=cat, s=40)
        for i in idx:
            plt.annotate(words[i], (coords[i, 0], coords[i, 1]), fontsize=8, alpha=0.8,
                         xytext=(3, 3), textcoords="offset points")
    plt.legend(); plt.title(title)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.show()

pca = PCA(n_components=2, random_state=SEED)
X_pca = pca.fit_transform(X)
print("explained variance of 2 PCs:", pca.explained_variance_ratio_.round(3), "total:", pca.explained_variance_ratio_.sum().round(3))
scatter(X_pca, "Word2Vec embeddings - PCA", "../results/figures/w2v_pca.png")

# %%
tsne = TSNE(n_components=2, perplexity=12, random_state=SEED, init="pca", learning_rate="auto")
X_tsne = tsne.fit_transform(X)
scatter(X_tsne, "Word2Vec embeddings - t-SNE (perplexity=12)", "../results/figures/w2v_tsne.png")

# %% [markdown]
# **What I see:**
# - **PCA** already separates things surprisingly well: the first component basically splits *genetics* words
#   from everything else, symptoms sit together in one corner and treatments in another.
#   Organs and diseases overlap in the middle. The two components only explain about 21% of the variance though
#   (printed above), so a lot is lost.
# - **t-SNE** gives cleaner groups: genetics, symptoms and treatments each form their own area.
# - The interesting part is the **diseases**: they don't form one cluster, instead each disease sits next to what
#   it's related to: diabetes next to insulin, glaucoma next to eye, epilepsy next to brain, hepatitis near liver,
#   influenza next to vaccine, leukemia/cancer next to chemotherapy/radiation. That's exactly how Word2Vec works:
#   words are close when they appear in the same contexts, not when they belong to the same "category".
# - Genetics words are very tight, probably because MedQuAD has a lot of Genetics Home Reference pages that all use
#   the same phrases ("inherited in an autosomal recessive pattern", "one copy of the altered gene").
#
# ### Limitations of the embeddings and of the visualization
#
# 1. **2D projections lose information.** We are squashing 100 dimensions into 2. PCA is linear and only
#    keeps the directions with the most variance; t-SNE keeps local neighbourhoods but distances *between*
#    clusters and cluster sizes in t-SNE don't mean anything, and the picture changes with perplexity and
#    random seed.
# 2. **One vector per word (no context).** "cold" (temperature) and "cold" (the illness) get the same vector.
#    Transformer models like BERT give contextual embeddings and solve this.
# 3. **Out-of-vocabulary words.** Any word not seen at least 3 times in training has no vector at all. For a
#    user query with a misspelling or a rare drug name, the model just can't represent it (FastText with
#    subword n-grams would help here).
# 4. **Related != similar.** Word2Vec puts words that appear in similar contexts close, so antonyms or
#    "disease and its treatment" end up close too. For medical use that can be misleading.
# 5. **Small corpus.** ~16k documents is small for Word2Vec (the original was trained on billions of words).
#    Rare words get noisy vectors and analogies are unreliable.
# 6. **Corpus bias.** MedQuAD has a lot of rare genetic disease pages, so genetics vocabulary is
#    over-represented compared to everyday medical language.
#
# ## 5. Quick comparison with CBOW
#
# Same settings but `sg=0`, just to compare the neighbours.

# %%
t0 = time.time()
cbow = Word2Vec(sentences=sentences, vector_size=100, window=5, min_count=3, sg=0,
                negative=10, epochs=15, workers=4, seed=SEED)
print(f"CBOW training took {time.time() - t0:.1f}s")

for w in ["diabetes", "seizure", "kidney"]:
    print(f"\n{w}")
    print("  skip-gram:", [n for n, _ in w2v.wv.most_similar(w, topn=6)])
    print("  cbow     :", [n for n, _ in cbow.wv.most_similar(w, topn=6)])

# %%
def mean_pair_sim(model, pairs):
    return np.mean([model.wv.similarity(a, b) for a, b in pairs if a in model.wv and b in model.wv])

print("skip-gram  related: %.3f  unrelated: %.3f" % (mean_pair_sim(w2v, related), mean_pair_sim(w2v, unrelated)))
print("cbow       related: %.3f  unrelated: %.3f" % (mean_pair_sim(cbow, related), mean_pair_sim(cbow, unrelated)))

# %% [markdown]
# Comparison:
# - CBOW trained ~4x faster.
# - On my small pair test CBOW actually has a **bigger gap** between related and unrelated pairs (0.49 vs 0.06,
#   skip-gram 0.64 vs 0.23). Skip-gram gives higher similarities to everything.
# - The neighbours are different in style: skip-gram finds more specific / synonym-like words (diabetes ->
#   mellitus, prediabetes; seizure -> tonic-clonic, atonic) while CBOW finds more topical words
#   (diabetes -> overweight, metformin; kidney -> liver, heart).
#
# So it's not a clear win for either. I keep the **skip-gram** model for the search engine because the queries are
# usually about specific (often rare) diseases, and skip-gram handles rare words better. Only 16 pairs is a tiny
# test so I wouldn't read too much into the gap difference.
