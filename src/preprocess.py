"""
Text preprocessing helpers for the MedQuAD project.

I put these in a .py file (instead of only in the notebook) because the
search engine and the Streamlit app need to clean user queries the exact
same way the training documents were cleaned. Otherwise the query words
won't match the Word2Vec vocabulary.
"""

import re
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import RegexpTokenizer


def download_nltk_data():
    # only needs to run once, nltk skips it if the data is already there
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)


download_nltk_data()

# keep words with letters/numbers and hyphens (e.g. "covid-19", "type-2")
_tokenizer = RegexpTokenizer(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_lemmatizer = WordNetLemmatizer()

# NLTK's list removes "no", "not", "nor" ... but in medical text negation
# actually matters ("no symptoms" vs "symptoms") so I keep them.
KEEP_WORDS = {"no", "not", "nor", "against", "before", "after", "during"}

# extra words that appear in almost every MedQuAD answer and don't help
# to tell documents apart (found these from the word frequency plot in EDA)
DOMAIN_STOPWORDS = {
    "also", "may", "can", "include", "including", "called", "usually",
    "often", "many", "some", "one", "two", "known", "people", "person",
    "information", "see", "use", "used", "cause", "causes", "common",
    "condition", "conditions", "affect", "affected", "affects", "however",
    "e", "g", "etc", "page", "would", "could", "might", "us",
}

STOPWORDS = (set(stopwords.words("english")) - KEEP_WORDS) | DOMAIN_STOPWORDS


# ~2200 GARD "symptoms" answers contain the same template paragraphs around a
# Human Phenotype Ontology table. They repeat thousands of times and pollute the
# word counts / Word2Vec ("sign symptom" was the top bigram by far), so I cut them.
_HPO_INTRO = re.compile(
    r"The Human Phenotype Ontology provides the following list of signs and symptoms for .*?"
    r"Approximate number of patients \(when available\)", re.S)
_HPO_OUTRO = re.compile(
    r"The Human Phenotype Ontology \(HPO\) has collected information.*?(?:rare or common\.?|$)", re.S)


def remove_boilerplate(text):
    if not isinstance(text, str):
        return ""
    text = _HPO_INTRO.sub(" ", text)
    text = _HPO_OUTRO.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_text(text):
    """Lowercase + remove urls, html leftovers, brackets, extra spaces."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)   # urls
    text = re.sub(r"<[^>]+>", " ", text)                 # html tags
    text = re.sub(r"\(.*?\)", " ", text)                 # stuff in brackets, mostly abbreviations
    text = re.sub(r"[^a-z0-9\-\s]", " ", text)           # punctuation
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text):
    return _tokenizer.tokenize(text)


def lemmatize(tokens):
    # wordnet lemmatizer defaults to nouns, which is fine for this domain
    # (most important words are diseases, organs, drugs = nouns)
    return [_lemmatizer.lemmatize(t) for t in tokens]


def preprocess(text, remove_stopwords=True, min_len=2):
    """Full pipeline: clean -> tokenize -> stopwords -> lemmatize."""
    tokens = tokenize(clean_text(text))
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    tokens = lemmatize(tokens)
    # drop 1 letter tokens and pure numbers
    tokens = [t for t in tokens if len(t) >= min_len and not t.isdigit()]
    return tokens


def build_vocab(token_lists, min_freq=3):
    """Count words over the whole corpus and keep the ones with freq >= min_freq.
    Returns (word2idx dict, Counter of all words)."""
    counts = Counter()
    for toks in token_lists:
        counts.update(toks)
    vocab_words = [w for w, c in counts.most_common() if c >= min_freq]
    word2idx = {"<unk>": 0}
    for i, w in enumerate(vocab_words, start=1):
        word2idx[w] = i
    return word2idx, counts
