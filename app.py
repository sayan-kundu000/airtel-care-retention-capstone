"""Part E4: Offline Airtel Care Assistant Streamlit console."""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_chunk_store


@st.cache_resource
def load_rag_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    chunks, embs = build_chunk_store(strategy=choice["strategy"])
    return choice, chunks, embs


def main():
    st.title("Airtel Care Assistant Console")
    if "history" not in st.session_state:
        st.session_state.history = []

    choice, chunks, embs = load_rag_resources()

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            outcome = answer_question(
                question,
                chunks,
                embs,
                k=choice["k"],
                threshold=choice["threshold"],
            )
            if outcome in (FALLBACK, REFUSAL):
                st.error(outcome)
            else:
                st.success(outcome)
        st.session_state.history.append({"question": question, "outcome": outcome})

    st.sidebar.header("Query History")
    for entry in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {entry['question']}\n\n**A:** {entry['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
