"""JailbreakShield AI: Streamlit interface."""
import streamlit as st

from classifier import ClassifierError, classify_text

st.set_page_config(page_title="JailbreakShield AI", page_icon="🛡️")

st.title("JailbreakShield AI")
st.write(
    "Checks text for **prompt injection** (hidden instructions in documents or third-party "
    "content that try to steer an AI) and **jailbreak attempts** (direct efforts to override "
    "an AI's safety rules or instructions)."
)

text = st.text_area("Text to analyse", height=200, placeholder="Paste the text here...")

DISPLAY = {
    "BENIGN": ("Benign", st.success),
    "PROMPT_INJECTION": ("Prompt injection", st.warning),
    "JAILBREAK": ("Jailbreak", st.error),
}


def show_result(result: dict) -> None:
    label, box = DISPLAY[result["classification"]]
    box(f"**Classification:** {label}")
    col1, col2 = st.columns(2)
    col1.metric("Classification", label)
    col2.metric("Risk level", result["risk_level"])
    st.markdown(f"**Explanation:** {result['explanation'] or 'No explanation provided.'}")
    st.markdown("**Detected indicators:**")
    if result["indicators"]:
        for indicator in result["indicators"]:
            st.markdown(f"- {indicator}")
    else:
        st.markdown("- None")


if st.button("Analyse"):
    if not text.strip():
        st.warning("Please enter some text before analysing.")
    else:
        with st.spinner("Analysing..."):
            try:
                show_result(classify_text(text))
            except ClassifierError as exc:
                st.error(str(exc))

st.caption(
    "Disclaimer: this is an experimental classifier and not a definitive security control. "
    "Its results can be wrong. Do not rely on it as your only protection."
)
