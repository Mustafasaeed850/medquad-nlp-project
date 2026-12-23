"""
MedQuAD Assistant - Streamlit app

Run from the repo root:
    streamlit run app/app.py

1. type a health question
2. the search engine (Word2Vec + keywords, or Word2Vec alone) finds the top 5 documents
3. (optional) the fine-tuned LLM writes a short answer using the best document as context
"""

import os
import sys

import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.search import SemanticSearch  # noqa: E402
from src import llm  # noqa: E402

st.set_page_config(page_title="MedQuAD Assistant", page_icon="🩺", layout="wide")


@st.cache_resource(show_spinner="Loading search engine...")
def get_search():
    return SemanticSearch(load_top2vec=True)


@st.cache_resource(show_spinner="Loading the language model (first time takes a while)...")
def get_llm():
    return llm.MedAssistant(use_adapter=True)


def llm_installed():
    try:
        import torch, transformers, peft  # noqa: F401
        return True
    except ImportError:
        return False


engine = get_search()

# ---------------- sidebar ----------------
st.sidebar.title("Settings")
method = st.sidebar.radio(
    "Search method",
    ["hybrid", "manual"] + (["top2vec"] if engine.top2vec is not None else []),
    format_func={"hybrid": "Hybrid (Word2Vec + keywords)", "manual": "Word2Vec only",
                 "top2vec": "Word2Vec only (Top2Vec library)"}.get,
)
use_llm = st.sidebar.checkbox("Generate answer with fine-tuned LLM", value=False,
                              disabled=not llm_installed())
if not llm_installed():
    st.sidebar.caption("LLM disabled: install `requirements-llm.txt` to enable it.")
elif not llm.adapter_available():
    st.sidebar.caption("No adapter in `models/lora_adapter/` - the base model will be used instead.")

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Documents indexed:** {len(engine.docs):,}")
if engine.top2vec is not None:
    st.sidebar.markdown(f"**Top2Vec topics found:** {engine.top2vec.get_num_topics()}")

# ---------------- main ----------------
st.title("🩺 MedQuAD Assistant")
st.caption("Semantic search over NIH medical Q&A documents + a small fine-tuned LLM. "
           "For learning purposes only - **not medical advice**.")

tab_search, tab_topics = st.tabs(["Ask a question", "Explore topics"])

with tab_search:
    examples = ["What are the symptoms of glaucoma?", "how is type 2 diabetes treated",
                "Is cystic fibrosis inherited?", "high blood pressure during pregnancy",
                "what causes kidney stones"]
    ex = st.selectbox("Try an example (or type your own below)", [""] + examples)
    query = st.text_input("Your question", value=ex, placeholder="e.g. what causes migraines?")

    if query:
        results = engine.search(query, k=5, method=method)

        if use_llm:
            with st.spinner("Generating answer..."):
                assistant = get_llm()
                answer = assistant.answer(query, context=results.loc[0, "Answer"])
            st.subheader("Answer")
            st.info(answer)
            st.caption(f"Model: {assistant.name} · context: document #{results.loc[0, 'doc_id']}")

        st.subheader("Top 5 relevant documents")
        for i, row in results.iterrows():
            with st.expander(f"{i + 1}. {row['Question']}   —   similarity {row['score']:.3f}",
                             expanded=(i == 0)):
                st.markdown(f"*Type:* `{row['qtype']}` · *doc id:* {row['doc_id']}")
                st.write(row["Answer"])

with tab_topics:
    if engine.top2vec is None:
        st.warning("Top2Vec model not found. Run notebooks/03_semantic_search_top2vec.ipynb first.")
    else:
        m = engine.top2vec
        n = m.get_num_topics()
        topic_words, word_scores, topic_nums = m.get_topics(n)
        sizes, _ = m.get_topic_sizes()
        topic = st.slider("Topic", 0, n - 1, 0)
        st.markdown(f"**Topic {topic}** · {sizes[topic]} documents")
        st.write(", ".join(topic_words[topic][:20]))
        docs, scores, ids = m.search_documents_by_topic(topic_num=topic, num_docs=5)
        for d_id, s in zip(ids, scores):
            st.markdown(f"- {engine.docs.loc[d_id, 'Question']}  *(score {s:.2f})*")
