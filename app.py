import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from sentence_transformers import CrossEncoder

# --- 1. APP CONFIGURATION & CUSTOM CSS ---
st.set_page_config(page_title="Policy Insight AI", page_icon="🛡️", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #F8F9FA; }
    .main-header { font-size: 2.5rem !important; font-weight: 700; color: #1E3A8A; margin-bottom: 0px; }
    .sub-header { font-size: 1.1rem; color: #6B7280; margin-bottom: 30px; }
    .summary-box { background-color: #ffffff; border-left: 5px solid #0284C7; padding: 25px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); margin-bottom: 30px; }
    .interactive-header { font-size: 1.5rem; font-weight: 600; color: #1E3A8A; margin-top: 20px; margin-bottom: 15px;}
    </style>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None
if "policy_coverages" not in st.session_state:
    st.session_state.policy_coverages = None
if "doc_stats" not in st.session_state:
    st.session_state.doc_stats = {}

# --- SECURE API KEY LOAD ---
# Automatically fetch the API key from the hidden secrets.toml file
try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except FileNotFoundError:
    st.error("🚨 API Key missing! Please set up your .streamlit/secrets.toml file.")
    st.stop()

# --- 2. SIDEBAR NAVIGATION & SETTINGS ---
with st.sidebar:
    st.header("⚙️ Agent Dashboard")
    st.success("✅ Secure API Connection Active")
    
    st.divider()
    
    if st.session_state.uploaded_filename:
        st.subheader("📊 Document Pipeline Stats")
        col1, col2 = st.columns(2)
        with col1:
            st.metric(label="Pages Parsed", value=st.session_state.doc_stats.get('pages', 0))
        with col2:
            st.metric(label="Vector Chunks", value=st.session_state.doc_stats.get('chunks', 0))
        st.caption(f"**Active File:** {st.session_state.uploaded_filename[:20]}...")
    
    st.divider()
    
    if st.button("🗑️ Clear Chat History", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# --- 3. HELPER FUNCTIONS FOR RAG PIPELINE ---
@st.cache_resource(show_spinner=False)
def get_embedding_model():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource(show_spinner=False)
def get_reranker_model():
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

@st.cache_resource(show_spinner=False)
def get_vectorstore(file_name, file_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_bytes)
        tmp_path = tmp_file.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()
    os.remove(tmp_path)

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    
    return Chroma.from_documents(chunks, get_embedding_model()), {"pages": len(documents), "chunks": len(chunks)}

# --- 4. MAIN APPLICATION UI ---
st.markdown('<p class="main-header">🛡️ Policy Insight AI</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload an insurance policy or contract to instantly extract coverages, exclusions, and hidden clauses.</p>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Drop your PDF document here", type=["pdf"])

if not uploaded_file:
    st.info("👋 Welcome! Please upload a PDF in the box above to get started.")
else:
    with st.spinner("Processing document and initializing vector database..."):
        vectorstore, stats = get_vectorstore(uploaded_file.name, uploaded_file.getvalue())
        st.session_state.doc_stats = stats
    
    # Trigger Expanded Auto-Summary
    if st.session_state.uploaded_filename != uploaded_file.name:
        st.session_state.uploaded_filename = uploaded_file.name
        st.session_state.messages = [] 
        
        with st.spinner("Analyzing policy for comprehensive overview..."):
            summary_retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
            summary_docs = summary_retriever.invoke("What are the main coverages, exclusions, deductibles, and limits?")
            summary_context = "\n".join([doc.page_content for doc in summary_docs])
            
            # UPGRADED PROMPT FOR RICHER SUMMARY
            summary_prompt = ChatPromptTemplate.from_template("""
            You are an expert insurance analyst. Based on the document excerpts below, provide a comprehensive summary of this policy.
            You MUST include at least 6 to 8 bullet points. Group them cleanly under these three bold headings:
            - 🛡️ Core Coverages
            - 🚫 Key Exclusions
            - 💰 Limits & Conditions
            
            Excerpts: {context}
            """)
            
            summary_llm = ChatGroq(groq_api_key=groq_api_key, model_name="openai/gpt-oss-20b", temperature=0.1)
            st.session_state.policy_coverages = (summary_prompt | summary_llm).invoke({"context": summary_context}).content

    # --- RENDER SUMMARY ---
    if st.session_state.policy_coverages:
        st.markdown('<div class="summary-box">', unsafe_allow_html=True)
        st.markdown("### 📋 Executive Policy Summary")
        st.markdown(st.session_state.policy_coverages)
        st.markdown('</div>', unsafe_allow_html=True)

    # --- RENDER INTERACTIVE SESSION ---
    st.markdown('<p class="interactive-header">💬 Interactive Q&A Session</p>', unsafe_allow_html=True)
    
    st.write("💡 **Suggested Questions:**")
    col1, col2, col3 = st.columns(3)
    if col1.button("💰 What is the deductible?", use_container_width=True):
        st.session_state.quick_prompt = "What is the deductible?"
    if col2.button("🌪️ Are natural disasters covered?", use_container_width=True):
        st.session_state.quick_prompt = "Are natural disasters or acts of God covered?"
    if col3.button("🚫 What are the main exclusions?", use_container_width=True):
        st.session_state.quick_prompt = "What are the main exclusions or things absolutely NOT covered?"
        
    st.divider()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📌 View Referenced Policy Clauses"):
                    st.markdown(f"**Referenced Pages:** {msg['citations']}")
                    st.text(msg["context"])

    user_input = st.chat_input("Ask a follow-up question about your policy...")
    query = getattr(st.session_state, "quick_prompt", None) or user_input

    if query:
        if "quick_prompt" in st.session_state:
            del st.session_state.quick_prompt

        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching document and ranking clauses..."):
                    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
                    initial_docs = retriever.invoke(query)

                    reranker = get_reranker_model()
                    pairs = [[query, doc.page_content] for doc in initial_docs]
                    scores = reranker.predict(pairs)
                    
                    scored_docs = sorted(zip(scores, initial_docs), key=lambda x: x[0], reverse=True)
                    top_3_docs = [doc for score, doc in scored_docs[:3]]

                    context_text = ""
                    citations_list = []
                    for doc in top_3_docs:
                        page_num = doc.metadata.get("page", 0) + 1
                        context_text += f"\n--- [Clause from Page {page_num}] ---\n" + doc.page_content
                        citations_list.append(page_num)
                    
                    formatted_citations = ', '.join([str(p) for p in set(citations_list)])

                    prompt = ChatPromptTemplate.from_messages([
                        ("system", "You are an expert insurance advisor. Answer the user's question using ONLY the policy clauses below. Consider the chat history for context.\n\nPolicy Context:\n{context}"),
                        MessagesPlaceholder(variable_name="chat_history"),
                        ("human", "{question}")
                    ])
                    
                    llm = ChatGroq(groq_api_key=groq_api_key, model_name="openai/gpt-oss-20b", temperature=0.1, streaming=True)
                    
                    formatted_history = [
                        ("human" if msg["role"] == "user" else "ai", msg["content"]) 
                        for msg in st.session_state.messages[:-1]
                    ]

                    stream = (prompt | llm).stream({"context": context_text, "chat_history": formatted_history, "question": query})
                
                def generate_response():
                    for chunk in stream:
                        if chunk.content:
                            yield chunk.content
                            
                response_content = st.write_stream(generate_response())

                with st.expander("📌 View Referenced Policy Clauses"):
                    st.markdown(f"**Referenced Pages:** {formatted_citations}")
                    st.text(context_text)

                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": response_content,
                    "citations": formatted_citations,
                    "context": context_text
                })

            except Exception as e:
                st.error(f"🚨 Something went wrong with the AI connection: {e}")