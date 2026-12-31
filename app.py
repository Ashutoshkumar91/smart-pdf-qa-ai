import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

st.set_page_config(page_title="Smart PDF Q&A Assistant", layout="wide")

st.title("📚 Smart PDF Q&A Assistant (Mini-RAG)")
st.write(
    "Upload any PDF (notes, report, or resume), type a question, and this AI app "
    "uses **TF-IDF & Cosine Similarity** to find the exact best answers inside your document."
)

# Helper: split text into clean chunks (sentences/paragraphs)
def split_into_chunks(text, chunk_size=3):
    sentences = re.split(r'(?<=[.!?])\s+', text.replace('\n', ' '))
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    chunks = []
    for i in range(0, len(sentences), chunk_size):
        chunk = " ".join(sentences[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# Upload PDF
uploaded_file = st.file_uploader("Step 1: Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    reader = PdfReader(uploaded_file)
    full_text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            full_text += page_text + " "

    if not full_text.strip():
        st.error("Could not extract text from this PDF. Try a text-based PDF (not a scanned photo).")
    else:
        chunks = split_into_chunks(full_text, chunk_size=3)
        st.success(f"✅ Read **{len(reader.pages)} pages** and split into **{len(chunks)} searchable chunks**!")

        # Ask a question
        question = st.text_input(
            "Step 2: Ask any question about your PDF:",
            placeholder="e.g., What are the main conclusions or skills mentioned?"
        )

        if st.button("Find Answer", type="primary") and question.strip():
            # Convert chunks + question into TF-IDF vectors
            vectorizer = TfidfVectorizer(stop_words="english")
            all_docs = chunks + [question]
            tfidf_matrix = vectorizer.fit_transform(all_docs)

            # Calculate similarity between question and every chunk
            similarities = cosine_similarity(tfidf_matrix[-1], tfidf_matrix[:-1]).flatten()
            top_indices = similarities.argsort()[::-1][:3]

            st.subheader("🎯 Top Matching Answers from your PDF:")
            for rank, idx in enumerate(top_indices, start=1):
                score = round(similarities[idx] * 100, 1)
                if score > 0:
                    with st.expander(f"Result #{rank} — Relevance Score: {score}%", expanded=(rank == 1)):
                        st.write(chunks[idx])
                elif rank == 1:
                    st.warning("No strong keyword match found. Try using simpler words from the document.")
else:
    st.info("👆 Upload any PDF file above to start asking questions!")
