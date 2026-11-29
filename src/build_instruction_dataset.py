"""
Builds the instruction -> response dataset for fine-tuning (Task 4).

Idea: MedQuAD already has expert written answers, but they are often super long
(whole web pages). For a small chat model I want short, clear answers, so the
response = the first few sentences of the official answer (max ~110 words).

To make the instructions less repetitive I:
  - rewrite the weird MedQuAD question format ("What is (are) X ?" -> "What is X?")
  - paraphrase part of the questions with templates ("Can you explain X in simple terms?")
  - add "context" examples where the full passage is given as input and the model
    has to answer from it (this is how the app uses the model after retrieval)

The test set uses diseases/topics that are NOT in the training set, so the
evaluation is on unseen questions.

Run from the repo root:
    python src/build_instruction_dataset.py
"""

import json
import os
import random
import re

import pandas as pd

SEED = 42
N_TRAIN = 600
N_TEST = 60
MAX_WORDS = 110

random.seed(SEED)

DATA = "data/processed/medquad_clean.csv"
OUT_DIR = "data/instructions"

# (regex on the original question, qtype-ish label)
# order matters: the generic "what is X" pattern has to be last, otherwise it also
# matches "what are the symptoms of X"
FOCUS_PATTERNS = [
    (r"^what are the symptoms of (.+?) \?$", "symptoms"),
    (r"^what causes (.+?) \?$", "causes"),
    (r"^what are the treatments for (.+?) \?$", "treatment"),
    (r"^how to diagnose (.+?) \?$", "diagnosis"),
    (r"^how to prevent (.+?) \?$", "prevention"),
    (r"^is (.+?) inherited \?$", "inheritance"),
    (r"^what are the genetic changes related to (.+?) \?$", "genetic changes"),
    (r"^what is the outlook for (.+?) \?$", "outlook"),
    (r"^who is at risk for (.+?)\? ?\?$", "susceptibility"),
    (r"^how many people are affected by (.+?) \?$", "frequency"),
    (r"^what are the stages of (.+?) \?$", "stages"),
    (r"^what (?:is|are) (?:\(are\) )?(?!the )(.+?) \?$", "information"),
]

PARAPHRASES = {
    "information": ["Can you explain what {f} is in simple terms?", "Give me a short overview of {f}.",
                    "I was just told about {f}. What is it?"],
    "symptoms": ["What signs and symptoms does {f} cause?", "How do I know if someone has {f}? What are the symptoms?"],
    "causes": ["Why does {f} happen?", "What is the cause of {f}?"],
    "treatment": ["How is {f} treated?", "What treatment options exist for {f}?"],
    "diagnosis": ["How do doctors diagnose {f}?", "What tests are used to find {f}?"],
    "prevention": ["Can {f} be prevented?", "What can I do to lower the risk of {f}?"],
    "inheritance": ["Can {f} be passed down in families?", "How is {f} inherited?"],
    "genetic changes": ["Which gene changes are behind {f}?"],
    "outlook": ["What is the prognosis for someone with {f}?"],
    "susceptibility": ["Who is more likely to get {f}?"],
    "frequency": ["How common is {f}?"],
    "stages": ["How is {f} staged?"],
}

CONTEXT_INSTRUCTIONS = [
    "Answer the question using only the information in the passage.\nQuestion: {q}",
    "Read the medical text and answer briefly.\nQuestion: {q}",
    "Using the reference text, give a short answer.\nQuestion: {q}",
]


def tidy_question(q):
    q = q.strip()
    q = q.replace("(are) ", "").replace(" (are)", "")
    q = re.sub(r"\s+\?", "?", q)
    q = re.sub(r"\?+", "?", q)
    return q[0].upper() + q[1:]


def extract_focus(q):
    q = q.strip()
    for pat, label in FOCUS_PATTERNS:
        m = re.match(pat, q, flags=re.I)   # ignore case but keep the original casing of the name
        if m:
            focus = m.group(1).strip()
            # skip page titles like "National Hormone and Pituitary Program (NHPP): Information for ..."
            if len(focus) > 60 or ":" in focus:
                return None, None
            return focus, label
    return None, None


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    # simple splitter, good enough for this data (abbreviations like "e.g." can break it)
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)


def short_answer(answer, max_words=MAX_WORDS):
    out, n = [], 0
    sents = split_sentences(answer)
    # a lot of GARD answers start by repeating the question ("What are the signs and symptoms of X?")
    if sents and sents[0].endswith("?"):
        sents = sents[1:]
    # NCI pages start with a "Key Points" header glued to the first sentence
    if sents and sents[0].startswith("Key Points "):
        sents[0] = sents[0][len("Key Points "):]
    for s in sents:
        w = len(s.split())
        if out and n + w > max_words:
            break
        out.append(s)
        n += w
    ans = " ".join(out)
    # if the very first sentence is already too long just cut it
    words = ans.split()
    if len(words) > max_words + 30:
        ans = " ".join(words[:max_words]).rstrip(",;:") + "..."
    return ans


def good_output(answer):
    """The short answer should be normal sentences, not a dash list of symptoms."""
    out = short_answer(answer)
    return out.count(" - ") < 4 and out.rstrip().endswith((".", ")")) and len(out.split()) >= 15


def mentions_focus(row):
    """Some MedQuAD pages are mislabeled, e.g. "What is Leukemia?" with an answer about
    chemotherapy. Simple check: the short answer must contain at least one word of the
    disease name (ignoring short words like "of", "and")."""
    out = " ".join(short_answer(row["Answer"]).lower().split()[:25])   # has to be near the start
    words = [w for w in re.findall(r"[a-z0-9]+", row["focus"].lower()) if len(w) >= 4]
    return any(w in out for w in words) if words else True


def truncate_words(text, n):
    words = re.sub(r"\s+", " ", text).split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def make_example(row, focus, label, use_context, use_paraphrase):
    question = tidy_question(row["Question"])
    if use_paraphrase and focus and label in PARAPHRASES:
        question = random.choice(PARAPHRASES[label]).format(f=focus)
    ex = {
        "instruction": question,
        "input": "",
        "output": short_answer(row["Answer"]),
        "qtype": row["qtype"],
        "focus": focus or "",
        "doc_id": int(row["doc_id"]),
    }
    if use_context:
        ex["instruction"] = random.choice(CONTEXT_INSTRUCTIONS).format(q=question)
        ex["input"] = truncate_words(row["Answer"], 250)
    return ex


def main():
    df = pd.read_csv(DATA)
    df = df[(df["n_words_raw"] >= 30)].copy()
    # skip the symptom tables (lists like "Abnormality of the femur 90% ...") - not real sentences
    df = df[df["Answer"].str.count("%") < 3]
    # skip answers that are mostly a list of links / "see these resources"
    df = df[~df["Answer"].str.contains("These resources address the diagnosis or management")]
    df[["focus", "label"]] = df["Question"].apply(lambda q: pd.Series(extract_focus(q)))
    df = df.dropna(subset=["focus"])
    print("candidate rows with a recognised question pattern:", len(df))

    # split by focus (disease) so test diseases never appear in training
    foci = sorted(df["focus"].unique())
    random.shuffle(foci)
    test_foci, train_foci = set(), set()
    n_test_rows = 0
    for f in foci:
        if n_test_rows < N_TEST * 3:      # take a pool, sample from it later
            test_foci.add(f)
            n_test_rows += (df["focus"] == f).sum()
        else:
            train_foci.add(f)

    train_pool = df[df["focus"].isin(train_foci)].sample(frac=1, random_state=SEED)
    test_pool = df[df["focus"].isin(test_foci)].sample(frac=1, random_state=SEED)

    # balance question types a bit: max 120 per type in train, 12 per type in test (done below,
    # after removing bad outputs)

    train = []
    ok = lambda d: d["Answer"].apply(good_output) & d.apply(mentions_focus, axis=1)
    train_pool = train_pool[ok(train_pool)]
    test_pool = test_pool[ok(test_pool)]
    train_pool = train_pool.groupby("label", group_keys=False).head(120).head(N_TRAIN)
    test_pool = test_pool.groupby("label", group_keys=False).head(12).head(N_TEST)
    for _, row in train_pool.iterrows():
        r = random.random()
        train.append(make_example(row, row["focus"], row["label"],
                                  use_context=r < 0.3, use_paraphrase=0.3 <= r < 0.6))
    # test questions: plain questions (no context) so we test what the model learned,
    # plus a few paraphrased ones
    test = [make_example(row, row["focus"], row["label"], use_context=False,
                         use_paraphrase=random.random() < 0.3)
            for _, row in test_pool.iterrows()]

    os.makedirs(OUT_DIR, exist_ok=True)
    for name, data in [("train", train), ("test", test)]:
        path = os.path.join(OUT_DIR, f"medquad_instruct_{name}.jsonl")
        with open(path, "w", encoding="utf8") as f:
            for ex in data:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"wrote {len(data)} examples -> {path}")

    overlap = set(e["focus"] for e in train) & set(e["focus"] for e in test)
    print("focus overlap between train and test:", len(overlap))


if __name__ == "__main__":
    main()
