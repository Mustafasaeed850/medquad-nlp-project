"""
Turn text into vectors with my own Word2Vec model.

A document vector = weighted average of the Word2Vec vectors of its words.
Weights = IDF (inverse document frequency), so very common words like "disease"
count less than specific words like "glaucoma". Plain averaging is also
available for comparison (notebook 3).

This module is also what gets passed to Top2Vec as `embedding_model`.
Top2Vec does NOT save a custom embedding function with the model, so after
Top2Vec.load() you have to call model.set_embedding_model(w2v_embedding_model).
"""

import json
import os

import numpy as np
from gensim.models import KeyedVectors

from src.preprocess import preprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KV_PATH = os.path.join(ROOT, "models", "word2vec", "medquad_w2v.kv")
IDF_PATH = os.path.join(ROOT, "models", "word2vec", "idf.json")

_kv = None
_idf = None


def load_vectors():
    global _kv, _idf
    if _kv is None:
        _kv = KeyedVectors.load(KV_PATH)
    if _idf is None and os.path.exists(IDF_PATH):
        with open(IDF_PATH) as f:
            _idf = json.load(f)
    return _kv, _idf


def compute_idf(token_lists):
    """idf(w) = log(N / (1 + df(w))) + 1   (smoothed like sklearn)"""
    n = len(token_lists)
    df = {}
    for toks in token_lists:
        for w in set(toks):
            df[w] = df.get(w, 0) + 1
    return {w: float(np.log(n / (1 + c)) + 1) for w, c in df.items()}


def save_idf(idf):
    with open(IDF_PATH, "w") as f:
        json.dump(idf, f)


def tokens_to_vector(tokens, kv, idf=None):
    vecs, weights = [], []
    for t in tokens:
        if t in kv.key_to_index:
            vecs.append(kv[t])
            weights.append(idf.get(t, 1.0) if idf else 1.0)
    if not vecs:
        return None
    v = np.average(np.array(vecs), axis=0, weights=weights)
    return v / (np.linalg.norm(v) + 1e-9)


def embed_texts(texts, weighting="idf"):
    """List of raw strings -> (n, dim) array of L2-normalised vectors.
    Texts with no known words get the mean vector of the whole vocab
    (otherwise we would get a zero vector and NaNs in cosine similarity)."""
    kv, idf = load_vectors()
    use_idf = idf if weighting == "idf" else None
    fallback = kv.vectors.mean(axis=0)
    fallback = fallback / np.linalg.norm(fallback)
    out = np.zeros((len(texts), kv.vector_size), dtype=np.float32)
    for i, text in enumerate(texts):
        if text in kv.key_to_index:
            # already a vocab word (Top2Vec embeds its vocabulary one word at a time).
            # Don't run preprocess again, lemmatizing twice / stopwords can change or
            # remove the word and then it would get the fallback vector
            out[i] = kv[text] / np.linalg.norm(kv[text])
            continue
        v = tokens_to_vector(preprocess(text), kv, use_idf)
        out[i] = fallback if v is None else v
    return out


def w2v_embedding_model(texts, batch_size=None):
    """The callable I give to Top2Vec (list of strings -> numpy array).
    Top2Vec calls it with a batch_size argument, which we don't need."""
    return embed_texts(list(texts), weighting="idf")


def cosine_similarity(query_vec, doc_matrix):
    """Cosine similarity between one vector and every row of a matrix.
    cos(a, b) = a.b / (|a| |b|)"""
    q = query_vec / (np.linalg.norm(query_vec) + 1e-9)
    d = doc_matrix / (np.linalg.norm(doc_matrix, axis=1, keepdims=True) + 1e-9)
    return d @ q
