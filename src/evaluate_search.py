"""
Compare Word2Vec, keyword (TF-IDF) and hybrid search.

    python -m src.evaluate_search

Same test as notebook 3: each question should find its own answer, on the same
1,000 test questions. The hybrid weight is chosen on 1,000 OTHER questions.
"""

import os

import numpy as np
import pandas as pd

from src.embeddings import ROOT
from src.search import W2V_WEIGHT, SemanticSearch

WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)   # 0 = only keywords, 1 = only Word2Vec


def find_ranks(engine, ids):
    """Rank of the right answer for every question (rows) and weight (columns)."""
    ranks = np.zeros((len(ids), len(WEIGHTS)))
    for i, doc in enumerate(ids):
        w2v, tfidf = engine.scores(engine.docs.loc[doc, "Question"])
        for j, w in enumerate(WEIGHTS):
            sims = w * w2v + (1 - w) * tfidf
            ranks[i, j] = 1 + np.sum(sims > sims[doc])
    return ranks


def measures(ranks):
    return {"Recall@1": np.mean(ranks <= 1), "Recall@5": np.mean(ranks <= 5),
            "Recall@20": np.mean(ranks <= 20), "MRR": np.mean(np.where(ranks <= 100, 1 / ranks, 0))}


if __name__ == "__main__":
    engine = SemanticSearch(load_top2vec=False, keywords_from_questions=False)
    test = np.random.default_rng(42).choice(len(engine.docs), size=1000, replace=False)   # as in notebook 3
    others = np.setdiff1d(np.arange(len(engine.docs)), test)
    tuning = np.random.default_rng(0).choice(others, size=1000, replace=False)

    tuning_mrr = [measures(r)["MRR"] for r in find_ranks(engine, tuning).T]
    print("MRR on the tuning questions:", dict(zip(WEIGHTS.tolist(), np.round(tuning_mrr, 3).tolist())))
    best = WEIGHTS[int(np.argmax(tuning_mrr))]
    print(f"best weight: {best}, used in the app: {W2V_WEIGHT}")

    ranks = find_ranks(engine, test)
    rows = [{"method": name, **measures(ranks[:, WEIGHTS.tolist().index(w)])}
            for name, w in [("Word2Vec IDF-weighted", 1.0), ("TF-IDF", 0.0), (f"Hybrid ({best} Word2Vec)", best)]]
    table = pd.DataFrame(rows).round(3)
    table.to_csv(os.path.join(ROOT, "results", "hybrid_evaluation.csv"), index=False)
    print(table.to_string(index=False))
