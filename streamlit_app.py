import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Emotion Detector", page_icon="🎭")

@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="j-hartmann/emotion-english-distilroberta-base",
        top_k=None
    )

classifier = load_model()

st.title("🎭 Emotion Detector")
st.write("Type a sentence and see the emotions it conveys — joy, sadness, anger, fear, surprise, disgust, or neutral.")

text = st.text_area("Your text", placeholder="Type a sentence here...", height=100)

if st.button("Analyze") and text.strip():
    with st.spinner("Analyzing..."):
        results = classifier(text)[0]
        results.sort(key=lambda x: x["score"], reverse=True)

    top = results[0]
    st.subheader(f"Dominant emotion: {top['label'].upper()} ({top['score']*100:.1f}%)")

    st.write("Full breakdown:")
    for r in results:
        st.write(f"**{r['label']}**")
        st.progress(r["score"])
        st.caption(f"{r['score']*100:.1f}%")

st.divider()
st.caption("Try: \"I am so excited about this project!\" or \"I can't believe this happened to me.\"")
