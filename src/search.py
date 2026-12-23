"""
Semantic search engine used by the app.

Three ways to search (all use my Word2Vec embeddings):
  1. "Top2Vec"     -> model.query_documents(), the Top2Vec library does the cosine search
  2. "Manual"      -> my own cosine similarity over the saved document vectors

  3. "Hybrid"      -> my cosine similarity + TF-IDF keyword similarity

1 and 2 should give (almost) the same top 5, notebook 3 checks this.
3 finds exact disease names much better, src/evaluate_search.py measures it.
"""

import os

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.embeddings import ROOT, embed_texts, cosine_similarity, w2v_embedding_model
from src.preprocess import preprocess

DOCS_PATH = os.path.join(ROOT, "data", "processed", "medquad_clean.csv")
DOC_VECS_PATH = os.path.join(ROOT, "models", "search", "doc_vectors.npy")
TOP2VEC_PATH = os.path.join(ROOT, "models", "search", "top2vec_medquad")
W2V_WEIGHT = 0.2   # share of Word2Vec in the hybrid score, chosen by src/evaluate_search.py


class SemanticSearch:
    def __init__(self, load_top2vec=True, keywords_from_questions=True):
        self.docs = pd.read_csv(DOCS_PATH)
        self.doc_vectors = np.load(DOC_VECS_PATH)
        # "tokens" = the words of the question, then of the answer. The question helps users, because
        # some answers never write the full disease name. The evaluation has to leave it out: it
        # searches with the same questions, so the test would be too easy.
        tokens = self.docs["tokens"].str.split()
        if not keywords_from_questions:
            tokens = [t[len(preprocess(q)):] for q, t in zip(self.docs["Question"], tokens)]
        self.tfidf = TfidfVectorizer(analyzer=list)
        self.tfidf_docs = self.tfidf.fit_transform(tokens)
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

    def scores(self, query):
        """(Word2Vec similarity, TF-IDF similarity) of the query with every document."""
        w2v = cosine_similarity(embed_texts([query])[0], self.doc_vectors)
        keywords = self.tfidf.transform([preprocess(query)])
        return w2v, (self.tfidf_docs @ keywords.T).toarray().ravel()

    def search_hybrid(self, query, k=5):
        w2v, tfidf = self.scores(query)
        sims = W2V_WEIGHT * w2v + (1 - W2V_WEIGHT) * tfidf
        top = np.argsort(-sims)[:k]
        return self._result_table(top, sims[top])

    def search(self, query, k=5, method="hybrid"):
        if method == "hybrid":
            return self.search_hybrid(query, k)
        if method == "top2vec" and self.top2vec is not None:
            return self.search_top2vec(query, k)
        return self.search_manual(query, k)
