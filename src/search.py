"""
Semantic search engine used by the app.

Two ways to search (both use my Word2Vec embeddings):
  1. "Top2Vec"     -> model.query_documents(), the Top2Vec library does the cosine search
  2. "Manual"      -> my own cosine similarity over the saved document vectors

They should give (almost) the same top 5, notebook 3 checks this.
"""

import os

import numpy as np
import pandas as pd

from src.embeddings import ROOT, embed_texts, cosine_similarity, w2v_embedding_model

DOCS_PATH = os.path.join(ROOT, "data", "processed", "medquad_clean.csv")
DOC_VECS_PATH = os.path.join(ROOT, "models", "search", "doc_vectors.npy")
TOP2VEC_PATH = os.path.join(ROOT, "models", "search", "top2vec_medquad")


class SemanticSearch:
    def __init__(self, load_top2vec=True):
        self.docs = pd.read_csv(DOCS_PATH)
        self.doc_vectors = np.load(DOC_VECS_PATH)
        self.top2vec = None
        if load_top2vec and os.path.exists(TOP2VEC_PATH):
            from top2vec import Top2Vec
            self.top2vec = Top2Vec.load(TOP2VEC_PATH)
            # custom embedding functions are not saved inside the model file
            self.top2vec.set_embedding_model(w2v_embedding_model)

    def _result_table(self, ids, scores):
        res = self.docs.loc[ids, ["doc_id", "qtype", "Question", "Answer"]].copy()
        res.insert(0, "score", np.round(scores, 4))
        return res.reset_index(drop=True)

    def search_manual(self, query, k=5):
        q = embed_texts([query])[0]
        sims = cosine_similarity(q, self.doc_vectors)
        top = np.argsort(-sims)[:k]
        return self._result_table(top, sims[top])

    def search_top2vec(self, query, k=5):
        if self.top2vec is None:
            raise RuntimeError("Top2Vec model not found, run notebook 03 first")
        _, scores, ids = self.top2vec.query_documents(query, num_docs=k)
        return self._result_table(list(ids), scores)

    def search(self, query, k=5, method="top2vec"):
        if method == "top2vec" and self.top2vec is not None:
            return self.search_top2vec(query, k)
        return self.search_manual(query, k)
