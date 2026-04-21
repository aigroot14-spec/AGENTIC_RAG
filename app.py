import os
import tempfile
import streamlit as st
from dotenv import load_dotenv

# LangChain (latest)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from serpapi import GoogleSearch

# -----------------------------
# Load ENV
# -----------------------------
load_dotenv()

# -----------------------------
# UI Config
# -----------------------------
st.set_page_config(page_title="Agentic RAG", layout="wide")

st.markdown("""
<style>
.chat-box { padding: 15px; border-radius: 12px; margin-bottom: 10px; }
.user { background-color: #1f77b4; color: white; }
.bot { background-color: #2ca02c; color: white; }
</style>
""", unsafe_allow_html=True)

st.title("🧠 Agentic RAG (Honest + Smart Fallback)")
st.caption("📄 Uses your docs → 🌐 switches to web if irrelevant")

# -----------------------------
# Load Models
# -----------------------------
@st.cache_resource
def load_models():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings()
    return llm, embeddings

llm, embeddings = load_models()

# -----------------------------
# File Upload
# -----------------------------
uploaded_file = st.sidebar.file_uploader("📄 Upload your PDF", type="pdf")

# -----------------------------
# Build Vector DB
# -----------------------------
@st.cache_resource
def build_vectorstore(file_bytes):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )
    splits = splitter.split_documents(docs)

    return FAISS.from_documents(splits, embeddings)

if uploaded_file:
    vectordb = build_vectorstore(uploaded_file.read())
    st.sidebar.success("✅ Knowledge Base Ready")
else:
    vectordb = None
    st.warning("⚠️ Upload a PDF to start")

# -----------------------------
# Retrieval
# -----------------------------
def retrieve_fn(query):

    if vectordb is None:
        return {"text": "NO_DOCS", "docs": None}

    docs = vectordb.similarity_search(query, k=3)

    if not docs:
        return {"text": "NO_DOCS", "docs": None}

    text = "\n\n".join([d.page_content for d in docs])

    return {"text": text, "docs": docs}

# -----------------------------
# Web Search
# -----------------------------
def web_search_fn(query):

    params = {
        "q": query,
        "api_key": os.getenv("SERPAPI_API_KEY"),
        "num": 3
    }

    results = GoogleSearch(params).get_dict()

    snippets = [
        r.get("snippet", "")
        for r in results.get("organic_results", [])[:3]
    ]

    return "\n".join(snippets) if snippets else "No web results found"

# -----------------------------
# LCEL Setup
# -----------------------------
retrieve_chain = RunnableLambda(retrieve_fn)
web_chain = RunnableLambda(web_search_fn)

doc_prompt = ChatPromptTemplate.from_template("""
Answer ONLY from the document context.

If answer is not found, clearly say "NOT_FOUND".

Context:
{context}

Question:
{question}
""")

web_prompt = ChatPromptTemplate.from_template("""
Answer using the web search results.

Web Data:
{context}

Question:
{question}
""")

parser = StrOutputParser()

doc_chain = doc_prompt | llm | parser
web_llm_chain = web_prompt | llm | parser

# -----------------------------
# Agentic Logic (HONEST)
# -----------------------------
def agentic_rag(query):

    retrieved = retrieve_chain.invoke(query)

    # Try doc answer
    doc_answer = doc_chain.invoke({
        "context": retrieved["text"],
        "question": query
    })

    # Detect failure
    bad_phrases = ["NOT_FOUND", "no information", "not mentioned", "cannot find"]

    is_bad = any(p.lower() in doc_answer.lower() for p in bad_phrases)

    if retrieved["text"] == "NO_DOCS" or is_bad:

        web_data = web_chain.invoke(query)

        web_answer = web_llm_chain.invoke({
            "context": web_data,
            "question": query
        })

        return {
            "source": "web",
            "answer": web_answer,
            "docs": None,
            "web": web_data
        }

    return {
        "source": "docs",
        "answer": doc_answer,
        "docs": retrieved["text"],
        "web": None
    }

# -----------------------------
# Session State
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = []

# -----------------------------
# Input
# -----------------------------
query = st.text_input("💬 Ask your question:")

if st.button("Ask") and query:
    result = agentic_rag(query)
    st.session_state.history.append((query, result))

# -----------------------------
# Chat UI
# -----------------------------
for q, res in reversed(st.session_state.history):

    st.markdown(f'<div class="chat-box user">🧑 {q}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="chat-box bot">🤖 {res["answer"]}</div>', unsafe_allow_html=True)

    # 🔥 Smart Source Display
    if res["source"] == "docs":
        st.success("📄 Answered from Document Knowledge Base")
    else:
        st.warning("🌐 No relevant document found → Used Web Search")

    # Info message
    if res["source"] == "web":
        st.info("⚡ AI detected insufficient document context and switched to live web search")

    # Expanders
    with st.expander("📄 Document Evidence"):
        st.write(res["docs"] or "❌ No relevant content found")

    with st.expander("🌐 Web Evidence"):
        st.write(res["web"] or "✔️ Not needed")

    st.divider()