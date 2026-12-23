"""The search with the saved models, without Top2Vec and without the LLM."""
import pytest

from src.search import SemanticSearch


@pytest.fixture(scope="module")
def engine():
    return SemanticSearch(load_top2vec=False)


@pytest.mark.parametrize("method", ["hybrid", "manual"])
def test_five_results_best_first(engine, method):
    scores = engine.search("What are the symptoms of glaucoma?", method=method)["score"].tolist()
    assert len(scores) == 5 and scores == sorted(scores, reverse=True)


def test_a_rare_disease_name_is_found(engine):
    questions = engine.search("What is Lymphocytic Choriomeningitis?")["Question"]
    assert questions.str.contains("Lymphocytic Choriomeningitis").any()


def test_the_evaluation_does_not_see_the_question(engine):
    # no answer writes this disease name in full, only the question does
    evaluation = SemanticSearch(load_top2vec=False, keywords_from_questions=False)
    assert "choriomeningitis" in engine.tfidf.vocabulary_
    assert "choriomeningitis" not in evaluation.tfidf.vocabulary_


def test_everyday_words_still_find_the_medical_name(engine):
    assert engine.search("cannot sleep at night")["Question"].str.contains("Insomnia|Sleep", case=False).any()


def test_unknown_words_do_not_crash(engine):
    assert len(engine.search("qwertyuiop")) == 5
