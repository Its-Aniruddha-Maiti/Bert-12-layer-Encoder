from collections import Counter
import re
import os
import json
import streamlit as st

import torch
import pandas as pd
from transformers import BertModel, BertTokenizer

# ----------------------------------------
# CONFIG
# ----------------------------------------

DATA_DIR = "Satyajit Ray Books"
AUTHOR_NAME = "সত্যজিৎ রায়"

st.set_page_config(
    page_title="Satyajit Ray Text Explorer",
    layout="wide"
)

if not os.path.exists(DATA_DIR):
    st.error("DATA_DIR not found")
    st.code(DATA_DIR)
    st.stop()

# ----------------------------------------
# DATA LOADING
# ----------------------------------------

@st.cache_data
def load_all_books():
    books = {}
    story_index = []

    for fname in os.listdir(DATA_DIR):
        if not fname.endswith(".json"):
            continue

        path = os.path.join(DATA_DIR, fname)

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            st.error(f"Error loading {fname}")
            st.exception(e)
            continue

        book_title = data.get("book_title", "").strip()
        if not book_title:
            continue

        books[book_title] = data

        for story, lines in data.get("stories", {}).items():
            for line in lines:
                story_index.append({
                    "line": line.replace("<start>", "").replace("<end>", ""),
                    "story": story,
                    "book": book_title
                })

        for novel, chapters in data.get("novels", {}).items():
            for ch_no, lines in chapters.items():
                for line in lines:
                    story_index.append({
                        "line": line.replace("<start>", "").replace("<end>", ""),
                        "story": novel,
                        "book": book_title,
                        "chapter": ch_no
                    })

    return books, story_index


books, global_line_index = load_all_books()
book_titles = sorted(books.keys())

# ----------------------------------------
# WORD FREQUENCY HELPER
# ----------------------------------------

def get_word_frequencies(sentences):
    text = " ".join(
        s.replace("<start>", "").replace("<end>", "")
        for s in sentences
    )
    words = re.findall(r"[ঀ-৿A-Za-z]+", text)
    return Counter(words)

# Load BERT model (12 layers, output hidden states & attentions)
@st.cache_resource
def load_model():
    model = BertModel.from_pretrained(
        'bert-base-uncased',
        output_hidden_states=True,
        output_attentions=True
    )
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    model.eval()
    return model, tokenizer

# Load model and tokenizer
with st.spinner('Loading BERT model with 12 encoder layers...'):
    model, tokenizer = load_model()
st.success("✅ Model loaded successfully!")

# ----------------------------------------
# SIDEBAR
# ----------------------------------------

st.sidebar.title("📚 Navigation")

mode = st.sidebar.radio(
    "Choose mode",
    [
        "Browse by Book",
        "Search by Line",
        "Search for a Line",
        "Word Frequency",
        "Tokenization"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset:** 47 Satyajit Ray books")
st.sidebar.markdown("**Sentence unit:** Bengali sentence (। ? !)")
st.sidebar.markdown("**Viewer:** Read-only")

# ----------------------------------------
# MAIN TITLE
# ----------------------------------------

st.title("📖 Satyajit Ray Text Explorer")
st.caption("Explore the complete Bengali corpus line by line")

# =====================================================================
# MODE 1: BROWSE BY BOOK
# =====================================================================

if mode == "Browse by Book":
    st.subheader("📘 Browse by Book")

    book = st.sidebar.selectbox("Select Book", book_titles)
    book_data = books[book]

    items = list(book_data.get("stories", {})) + list(book_data.get("novels", {}))
    item = st.selectbox("Select Story / Novel", sorted(items))

    st.markdown(f"**Book:** {book}")
    st.markdown(f"**Title:** {item}")
    st.markdown("---")

    if item in book_data.get("stories", {}):
        all_lines = book_data["stories"][item]
    else:
        all_lines = []
        for ch in sorted(book_data["novels"][item], key=int):
            all_lines.extend(book_data["novels"][item][ch])

    for i, raw in enumerate(all_lines, 1):
        st.markdown(f"**{i}.** {raw.replace('<start>', '').replace('<end>', '')}")

# =====================================================================
# MODE 2: SEARCH BY LINE
# =====================================================================

elif mode == "Search by Line":
    st.subheader("🔍 Search by Line")

    query = st.text_input("Enter a line or part of a line")

    if query:
        results = [r for r in global_line_index if query in r["line"]]

        if not results:
            st.warning("No matches found.")
        else:
            st.success(f"Found {len(results)} results")
            for r in results[:50]:
                st.markdown(f"**{r['line']}**  \n_{r['story']} | {r['book']}_")

# =====================================================================
# MODE 3: SEARCH FOR A LINE
# =====================================================================

elif mode == "Search for a Line":
    st.subheader("🎯 Search for a Line")

    book = st.selectbox("Select Book", book_titles)
    book_data = books[book]

    items = list(book_data.get("stories", {})) + list(book_data.get("novels", {}))
    item = st.selectbox("Select Story / Novel", sorted(items))

    if item in book_data.get("stories", {}):
        sentences = book_data["stories"][item]
    else:
        chapter = st.selectbox(
            "Select Chapter",
            sorted(book_data["novels"][item], key=int)
        )
        sentences = book_data["novels"][item][chapter]

    line_no = st.number_input(
        f"Line number (1–{len(sentences)})",
        1, len(sentences)
    )

    line = sentences[int(line_no) - 1].replace("<start>", "").replace("<end>", "")
    st.markdown(f"### 📌 {line}")

# =====================================================================
# MODE 4: WORD FREQUENCY
# =====================================================================

elif mode == "Word Frequency":
    st.subheader("📊 Word Frequency Analysis")

    book = st.selectbox("Select Book", book_titles)
    book_data = books[book]

    items = list(book_data.get("stories", {})) + list(book_data.get("novels", {}))
    item = st.selectbox("Select Story / Novel", sorted(items))

    if item in book_data.get("stories", {}):
        sentences = book_data["stories"][item]
    else:
        sentences = []
        for ch in sorted(book_data["novels"][item], key=int):
            sentences.extend(book_data["novels"][item][ch])

    freq = get_word_frequencies(sentences)

    st.markdown("### 🔝 Most Frequent Words")
    for w, c in freq.most_common(15):
        st.markdown(f"**{w}** → {c}")

    st.markdown("---")
    st.markdown("### 🔽 Least Frequent Words")
    for w, c in sorted(freq.items(), key=lambda x: x[1])[:15]:
        st.markdown(f"**{w}** → {c}")

    st.markdown("---")
    word = st.text_input("Search a word")
    if word:
        st.success(f"'{word}' appears **{freq.get(word, 0)}** times")

# =====================================================================
# MODE 5: TOKENIZATION (12-LAYER ENCODER)
# =====================================================================

elif mode == "Tokenization":
    st.subheader("🔍 BERT 12-Layer Encoder Visualization")

    @st.cache_resource
    def load_model():
        model = BertModel.from_pretrained(
            "sagorsarker/bangla-bert-base",
            output_hidden_states=True,
            output_attentions=True
        )
        tokenizer = BertTokenizer.from_pretrained(
            "sagorsarker/bangla-bert-base"
        )
        model.eval()
        return model, tokenizer


    with st.spinner("Loading BERT model..."):
        model, tokenizer = load_model()

    user_input = st.text_area(
        "Enter a sentence:",
        value="আমি বাংলা ভাষা ভালোবাসি।",
        height=100
    )

    if st.button("🚀 Encode Through 12 Layers", type="primary"):
        if not user_input.strip():
            st.warning("Please enter a sentence.")
            st.stop()

        inputs = tokenizer(user_input,return_tensors="pt",padding=True,truncation=True)
        tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        with torch.no_grad():
            outputs = model(**inputs)

        hidden_states = outputs.hidden_states
        attentions = outputs.attentions

        st.subheader("🔤 Tokens")
        st.code(tokens)

        for layer_idx in range(1, 13):
            with st.expander(f"Encoder Layer {layer_idx}", expanded=(layer_idx == 1)):
                layer_output = hidden_states[layer_idx][0]

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Mean", f"{layer_output.mean():.4f}")
                c2.metric("Std", f"{layer_output.std():.4f}")
                c3.metric("Min", f"{layer_output.min():.4f}")
                c4.metric("Max", f"{layer_output.max():.4f}")

                df_hidden = pd.DataFrame(
                    layer_output[:, :10].numpy(),
                    index=tokens[:layer_output.shape[0]],
                    columns=[f"dim_{i}" for i in range(10)]
                )
                st.dataframe(df_hidden, use_container_width=True)

                attn = attentions[layer_idx - 1][0].mean(dim=0).numpy()
                df_attn = pd.DataFrame(
                    attn,
                    index=tokens[:attn.shape[0]],
                    columns=tokens[:attn.shape[1]]
                )
                st.dataframe(
                    df_attn.style.background_gradient(cmap="Blues"),
                    use_container_width=True
                )
        st.markdown("---")
        st.subheader("📈 Layer-by-Layer Comparison")
        # Compare statistics across layers
        layer_stats = []
        for layer_idx in range(1, 13):
            layer_output = hidden_states[layer_idx][0]
            layer_stats.append({
                'Layer': f"Layer {layer_idx}",
                'Mean': layer_output.mean().item(),
                'Std Dev': layer_output.std().item(),
                'Min': layer_output.min().item(),
                'Max': layer_output.max().item()
            })
        df_stats = pd.DataFrame(layer_stats)
        st.dataframe(df_stats.style.format({
            'Mean': '{:.4f}',
            'Std Dev': '{:.4f}',
            'Min': '{:.4f}',
            'Max': '{:.4f}'
        }), use_container_width=True)

        st.info("""
        💡 **Understanding the outputs:**
        - **Layer 1–4**: Capture **basic syntactic** and **surface-level word patterns**.
        - **Layer 5–8**: Learn **complex grammatical relationships** and **contextual dependencies** between tokens.
        - **Layer 9–12**: Encode **high-level semantic meanings**, where deeper layers tend to represent sentence-level or abstract concepts.

        Each successive layer refines the representation, transforming words into richer context-aware embeddings for downstream NLP tasks!
        """)
    
