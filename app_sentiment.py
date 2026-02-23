import json
import streamlit as st

from sentiment.service import analyze

st.set_page_config(page_title="Sentiment Analyzer", layout="centered")

st.title("Multilingual Sentiment Analyzer")
st.caption("LangChain + Pydantic structured JSON | Modes: reasonable / reliable / reasoned")

mode = st.selectbox(
    "Mode",
    options=["reliable", "reasoned", "reasonable"],
    index=0,
    help="reliable: no reasoning | reasoned: includes reasoning | reasonable: cheaper/faster"
)

text = st.text_area(
    "Input text (Arabic / English / Mixed)",
    height=140,
    placeholder="اكتب النص هنا... / Type your text here..."
)

col1, col2 = st.columns(2)
with col1:
    run_btn = st.button("Run", type="primary")
with col2:
    clear_btn = st.button("Clear")

if clear_btn:
    st.session_state["text"] = ""
    st.rerun()

if run_btn:
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            out = analyze(text, mode=mode)

        st.subheader("Output JSON")
        st.json(out.model_dump())

        # download button
        json_str = json.dumps(out.model_dump(), ensure_ascii=False, indent=2)
        st.download_button(
            "Download JSON",
            data=json_str.encode("utf-8"),
            file_name=f"sentiment_{mode}.json",
            mime="application/json"
        )
