
import json
from pathlib import Path

import numpy as np
import streamlit as st

from guards import guard
from rag import create_chunks, embed_chunks, SYSTEM_PROMPT
from mock_llm import hash_embed, mock_answer, FALLBACK, REFUSAL


ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_chunk_store(strategy):
    chunks = create_chunks(strategy)
    embeddings = embed_chunks(chunks)
    return chunks, embeddings


def answer_from_store(question, chunks, embeddings, k, threshold):
    question_embedding = np.array(hash_embed(question))
    similarities = embeddings @ question_embedding

    ranked_indices = np.argsort(-similarities, kind="stable")
    top_indices = ranked_indices[:k]

    if len(top_indices) == 0 or similarities[top_indices[0]] < threshold:
        return FALLBACK

    facts = "\n".join(
        chunks[index]["chunk_text"]
        for index in top_indices
    )

    prompt = (
        SYSTEM_PROMPT
        + "\nFACTS:\n"
        + facts
        + "\nQUESTION: "
        + question
    )

    return mock_answer(prompt)


st.set_page_config(page_title="Airtel Care and Retention Desk")

st.title("Airtel Care and Retention Desk")

# Load the selected RAG configuration
with open(ROOT / "outputs" / "rag_choice.json", "r", encoding="utf-8") as file:
    config = json.load(file)

# Build the chunk store once and reuse it
chunks, embeddings = load_chunk_store(config["strategy"])

# Initialize conversation history
if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):

    decision = guard(question)

    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)

    else:
        answer = answer_from_store(
            question,
            chunks,
            embeddings,
            config["k"],
            config["threshold"]
        )

        outcome = answer

        if answer in (FALLBACK, REFUSAL):
            st.error(answer)
        else:
            st.success(answer)

    st.session_state.history.append({
        "question": question,
        "outcome": outcome
    })


# Display conversation history in the sidebar
st.sidebar.title("Question History")

for item in st.session_state.history:
    st.sidebar.markdown(f"**Question:** {item['question']}")
    st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
    st.sidebar.divider()
