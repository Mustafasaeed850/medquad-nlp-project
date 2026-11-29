# %% [markdown]
# # Notebook 3 - Semantic Search Engine (Word2Vec + cosine similarity + Top2Vec)
#
# Goal: user types a question -> return the 5 most relevant MedQuAD documents.
#
# Plan:
# 1. turn every document into a vector using **my Word2Vec model from notebook 2** (IDF-weighted average of word vectors)
# 2. implement cosine similarity myself and get the top 5
# 3. build a **Top2Vec** model on the same embeddings and use `query_documents()` to get the top 5
# 4. evaluate retrieval quality (Recall@5 / MRR) using the dataset's own questions
#
# **What is a document here?** Only the *answer* text. The question is kept as a title. I left the question
# out of the indexed text on purpose so I can use the questions as test queries in step 4 (otherwise the query
# would literally be inside the document and the evaluation would be too easy).

# %%
import sys, os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.append("..")
from src.preprocess import preprocess
from src.embeddings import (load_vectors, compute_idf, save_idf, embed_texts,
                            w2v_embedding_model, cosine_similarity)
import src.embeddings as emb

os.makedirs("../models/search", exist_ok=True)
warnings.filterwarnings("ignore")   # umap/sklearn print a lot of FutureWarnings
pd.set_option("display.max_colwidth", 90)

# %%
df = pd.read_csv("../data/processed/medquad_clean.csv")
answers = df["Answer"].tolist()
print(len(df), "documents")

# %% [markdown]
# ## 1. Document vectors
#
# **IDF weights.** A plain average treats "disease" and "glaucoma" the same. IDF gives rare/specific words
# more weight: `idf(w) = log(N / (1 + df(w))) + 1`. I compute it over the preprocessed documents and save it
# (the app needs the same weights for queries).

# %%
token_lists = df["tokens"].str.split().tolist()
idf = compute_idf(token_lists)
save_idf(idf)
emb._idf = None          # force reload of the saved file
kv, idf = load_vectors()

for w in ["disease", "symptom", "treatment", "glaucoma", "insulin", "fibrosis"]:
    print(f"{w:10s} idf = {idf.get(w, float('nan')):.2f}")

# %%
%%time
doc_vectors = embed_texts(answers, weighting="idf")
doc_vectors_mean = embed_texts(answers, weighting="mean")
np.save("../models/search/doc_vectors.npy", doc_vectors)
print(doc_vectors.shape)

# %% [markdown]
# ## 2. Manual cosine similarity search
#
# cosine(q, d) = q·d / (|q| |d|). The vectors are already L2-normalised so this is just a dot product, but my
# function in `src/embeddings.py` normalises again anyway so it also works for non-normalised vectors.

# %%
def manual_search(query, vectors=doc_vectors, k=5, weighting="idf"):
    q = embed_texts([query], weighting=weighting)[0]
    sims = cosine_similarity(q, vectors)
    top = np.argsort(-sims)[:k]
    out = df.loc[top, ["doc_id", "qtype", "Question"]].copy()
    out.insert(0, "cosine", sims[top].round(3))
    return out.reset_index(drop=True)

queries = [
    "What are the symptoms of glaucoma?",
    "how is high blood pressure treated",
    "can diabetes be passed from parents to children",
    "my child has a fever and a rash",
    "blood test for kidney problems",
]
for q in queries:
    print("\nQUERY:", q)
    display(manual_search(q))

# %% [markdown]
# Results look reasonable: the glaucoma query returns glaucoma pages, the blood pressure query returns high blood
# pressure pages, the kidney query returns kidney pages. Some things I noticed:
# - "how is high blood pressure **treated**" returns the general "What is high blood pressure" pages, not a treatment
#   page. The word "treated" is just one of 4 words in the average so it doesn't change the vector much.
# - "can diabetes be passed from parents to children" gets "Is type 1 diabetes inherited?" at #2, but #1 is about
#   polycystic kidney disease. The query vector is dominated by the inheritance words (parents, children, passed),
#   so other inheritance pages compete with the diabetes one.
# - The vague query (fever and rash) gives shingles / rash pages, which is sensible but not one specific answer.
#
# ## 3. Top2Vec
#
# Top2Vec normally trains its own doc2vec or uses a sentence transformer. The assignment wants my trained
# embeddings, so I pass my own function as `embedding_model` (Top2Vec accepts any callable that maps a list of
# strings to a numpy array). Top2Vec then:
# 1. embeds all documents with my function,
# 2. reduces them with UMAP and clusters them with HDBSCAN to find dense areas = topics,
# 3. topic vector = centroid of the documents in the topic, topic words = nearest word vectors to it,
# 4. `query_documents()` embeds the query and returns the documents with the highest cosine similarity.
#
# I also give it my `preprocess` function as tokenizer so its vocabulary uses the same lemmas as Word2Vec.

# %%
from top2vec import Top2Vec

def t2v_tokenizer(text):
    return preprocess(text)

t0 = time.time()
t2v = Top2Vec(
    documents=answers,
    embedding_model=w2v_embedding_model,
    tokenizer=t2v_tokenizer,
    min_count=20,
    umap_args={"n_neighbors": 15, "n_components": 5, "metric": "cosine", "random_state": 42},
    hdbscan_args={"min_cluster_size": 40, "metric": "euclidean", "cluster_selection_method": "eom"},
    verbose=True,
)
print(f"Top2Vec took {time.time() - t0:.0f}s")
print("number of topics:", t2v.get_num_topics())

# %% [markdown]
# Sanity check: the document vectors inside Top2Vec should be the same as mine (same embedding function).

# %%
print("max difference:", np.abs(t2v.document_vectors - doc_vectors).max())

# %% [markdown]
# ### 3.1 Top 5 results with Top2Vec

# %%
def top2vec_search(query, k=5):
    docs, scores, ids = t2v.query_documents(query, num_docs=k)
    out = df.loc[list(ids), ["doc_id", "qtype", "Question"]].copy()
    out.insert(0, "score", np.round(scores, 3))
    return out.reset_index(drop=True)

for q in queries:
    print("\nQUERY:", q)
    display(top2vec_search(q))

# %%
overlap = []
for q in queries:
    a = set(manual_search(q)["doc_id"])
    b = set(top2vec_search(q)["doc_id"])
    overlap.append(len(a & b))
print("overlap of top-5 between my cosine search and Top2Vec:", overlap)

# %% [markdown]
# Both give the same top 5, which makes sense because both rank by cosine similarity on the same vectors. So
# my manual implementation is correct, and what Top2Vec adds on top is the **topics**.
#
# ### 3.2 Topics found by Top2Vec

# %%
topic_sizes, topic_nums = t2v.get_topic_sizes()
topic_words, word_scores, _ = t2v.get_topics()
print("documents in the 10 biggest topics:", topic_sizes[:10])
for i in range(min(12, len(topic_nums))):
    print(f"topic {topic_nums[i]:2d} ({topic_sizes[i]:4d} docs): {', '.join(topic_words[i][:10])}")

# %%
plt.figure(figsize=(10, 3.5))
plt.bar(range(len(topic_sizes)), topic_sizes, color="steelblue")
plt.xlabel("topic number"); plt.ylabel("documents")
plt.title("Top2Vec topic sizes")
plt.tight_layout()
plt.savefig("../results/figures/top2vec_topic_sizes.png", dpi=120)
plt.show()

# %%
for t in range(min(2, len(topic_nums))):
    t2v.generate_topic_wordcloud(t)

# %% [markdown]
# Top2Vec found 23 topics. What I found interesting is that the topics split in two kinds:
# - **topics by question type**: inheritance (gene, copy, mutation, inherits), frequency (prevalence, worldwide,
#   ashkenazi, finland), genetic changes (protein, signaling, titin), exams (doctor, angiography, doppler),
#   genetic testing (genetests, gtr), and even a "research" topic (ninds, grant, funded). These answers are written
#   from the same templates no matter which disease they are about, so they end up close together.
# - **topics by body system / disease area**: digestive (intestine, bloating, crohn, colon), hormones (thyroid,
#   adrenal, gland), urinary (bladder, urination), eyes (retina, vision, blindness), diet (whole-grain, low-sodium),
#   mouth/throat, leukemia, cancer treatment.
# - The biggest topic (2517 docs) is the rare-syndrome symptom lists (upward-turning, telecanthus, supraorbital...).
#
# I checked this by looking at the `qtype` of the 40 documents closest to each topic (not shown, it's a quick loop) -
# e.g. the inheritance and frequency topics were 40/40 the matching question type.
#
# Searching inside a topic is also possible, e.g. documents closest to topic 0:

# %%
docs, scores, ids = t2v.search_documents_by_topic(topic_num=0, num_docs=5)
df.loc[list(ids), ["Question", "qtype"]]

# %% [markdown]
# Save the Top2Vec model for the app. Top2Vec does **not** save a custom embedding function inside the
# file, so after loading I have to give it the function again with `set_embedding_model` (the app does this
# in `src/search.py`).

# %%
t2v.save("../models/search/top2vec_medquad")
loaded = Top2Vec.load("../models/search/top2vec_medquad")
loaded.set_embedding_model(w2v_embedding_model)
print("reloaded, topics:", loaded.get_num_topics())
print(loaded.query_documents("glaucoma symptoms", num_docs=1)[0][0][:150])

# %% [markdown]
# ## 4. Evaluation: Recall@5 and MRR
#
# There are no relevance labels, but MedQuAD gives me a natural test: each question has its own answer. If I
# use the question as the query, a good search engine should return *its* answer in the top 5.
#
# - **Recall@5** = fraction of queries where the correct answer is in the top 5
# - **MRR** = mean of 1/rank of the correct answer (0 if not in the top 100)
#
# This is a strict test: MedQuAD has several answers about the same disease (symptoms, causes, treatment...)
# that are all "relevant" but only the exact one counts as correct.
#
# I evaluate on a random sample of 1000 questions and compare:
# - random baseline
# - Word2Vec plain mean
# - Word2Vec IDF-weighted (this is what Top2Vec uses)
# - a TF-IDF keyword baseline (sklearn), to see how much the embeddings help vs simple word matching

# %%
rng = np.random.default_rng(42)
sample = rng.choice(len(df), size=1000, replace=False)
test_q = df.loc[sample, "Question"].tolist()

def evaluate(score_fn, name):
    ranks = []
    for qi, q in zip(sample, test_q):
        sims = score_fn(q)
        top = np.argsort(-sims)[:100]
        hit = np.where(top == qi)[0]
        ranks.append(hit[0] + 1 if len(hit) else np.inf)
    ranks = np.array(ranks)
    return {"method": name, "Recall@1": np.mean(ranks <= 1), "Recall@5": np.mean(ranks <= 5),
            "Recall@20": np.mean(ranks <= 20), "MRR": np.mean(np.where(np.isfinite(ranks), 1 / ranks, 0))}

from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(tokenizer=preprocess, lowercase=False, token_pattern=None)
tfidf_docs = tfidf.fit_transform(answers)

rows = [
    {"method": "random", "Recall@1": 1 / len(df), "Recall@5": 5 / len(df), "Recall@20": 20 / len(df), "MRR": np.nan},
    evaluate(lambda q: cosine_similarity(embed_texts([q], "mean")[0], doc_vectors_mean), "Word2Vec mean"),
    evaluate(lambda q: cosine_similarity(embed_texts([q], "idf")[0], doc_vectors), "Word2Vec IDF-weighted"),
    evaluate(lambda q: (tfidf_docs @ tfidf.transform([q]).T).toarray().ravel(), "TF-IDF baseline"),
]
eval_df = pd.DataFrame(rows).round(3)
eval_df.to_csv("../results/search_evaluation.csv", index=False)
eval_df

# %% [markdown]
# ### Discussion
#
# - Both Word2Vec versions are far above random (random Recall@5 is basically 0.0003).
# - **IDF weighting helps**: Recall@5 goes from 0.30 to 0.39 and MRR from 0.22 to 0.26. Without weighting, words like
#   "symptom" or "treatment" pull every query towards generic pages.
# - Honestly the **TF-IDF keyword baseline wins** on this test (Recall@5 about 0.60). That makes sense: every MedQuAD
#   question contains the exact disease name (often a rare syndrome name) and exact word matching is perfect for that.
#   Averaged Word2Vec vectors "blur" the query, so documents about similar diseases end up very close to each other.
# - Also this test is biased towards keyword matching, because the queries are the dataset's own questions which
#   use the same wording as the answers.
# - Where Word2Vec helps is when the user's words are **different from the document's words** (everyday language vs
#   medical terms). The examples below show this.

# %%
for q in ["sugar in urine and always thirsty", "cannot sleep at night", "sad all the time and no energy",
          "bones break easily", "yellow skin and eyes"]:
    print("\nQUERY:", q)
    print(" Word2Vec:", manual_search(q, k=3)["Question"].tolist())
    sims = (tfidf_docs @ tfidf.transform([q]).T).toarray().ravel()
    print(" TF-IDF  :", df.loc[np.argsort(-sims)[:3], "Question"].tolist())

# %% [markdown]
# - "cannot sleep at night" -> Word2Vec finds **Insomnia** first even though the query doesn't contain that word.
# - "sugar in urine and always thirsty" -> Word2Vec gets diabetes / dehydration pages, TF-IDF gets stuck on "sugar".
# - "sad all the time and no energy" -> seasonal affective disorder / depression.
# - "yellow skin and eyes" is a **failure** for Word2Vec: it should find jaundice / liver pages, but the word "yellow"
#   pulls it to "yellow nail syndrome" etc. Averaging can't understand that the whole phrase means jaundice. TF-IDF
#   at least gets Jaundice at #3.
#
# **Limitations:** averaging loses word order and negation ("no fever" ~ "fever"), unknown words are ignored, and long
# documents get averaged into a generic vector. Contextual embeddings (sentence transformers / BERT) would handle the
# jaundice example much better, and a hybrid (TF-IDF score + embedding score) would probably beat both methods here.
# For the app I still use the Word2Vec/Top2Vec search because that's the point of the assignment, and it's nicer for
# everyday-language questions.
