# import (python built-ins)
import os

# Disable ChromaDB telemetry to silence warnings
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import tempfile
import streamlit as st
from dotenv import load_dotenv

## imports langchain
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# setup : env + streamlit page
load_dotenv()

# Define available Groq models
GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "llama3-70b-8192",
    "llama3-8b-8192",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "gemma2-9b-it",
    "gemma-7b-it",
    "openai/gpt-oss-120b",
]

st.set_page_config(
    page_title="RAG Q&A Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS for Modern UI ──────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    }
    
    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.5rem;
        font-weight: 800;
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 1rem;
    }
    
    .sub-header {
        color: #a0aec0;
        text-align: center;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e2740 0%, #151b2b 100%);
        border-right: 1px solid #2d3748;
    }
    
    [data-testid="stSidebar"] .stMarkdown {
        color: #e2e8f0;
    }
    
    /* Card styling for sections */
    .info-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
    }
    
    /* Chat message styling */
    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 1rem;
        margin: 0.5rem 0;
    }
    
    /* File uploader styling */
    [data-testid="stFileUploader"] {
        background: rgba(102, 126, 234, 0.1);
        border: 2px dashed rgba(102, 126, 234, 0.4);
        border-radius: 12px;
        padding: 1rem;
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
    
    /* Success/Info/Warning messages */
    .stSuccess, .stInfo, .stWarning {
        border-radius: 8px;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: rgba(255, 255, 255, 0.05);
        border-radius: 8px;
    }
    
    /* Metrics styling */
    [data-testid="stMetric"] {
        background: rgba(102, 126, 234, 0.1);
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid rgba(102, 126, 234, 0.2);
    }
    
    /* Text input styling */
    .stTextInput > div > div > input {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        color: #e2e8f0;
    }
    
    /* Chat input */
    [data-testid="stChatInput"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(102, 126, 234, 0.3);
        border-radius: 12px;
    }
    
    /* Divider */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.3), transparent);
        margin: 2rem 0;
    }
    
    /* Scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
    }
    
    ::-webkit-scrollbar-track {
        background: #1a1a2e;
    }
    
    ::-webkit-scrollbar-thumb {
        background: #667eea;
        border-radius: 4px;
    }
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown('<h1 class="main-header">📚 RAG Document Assistant</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload PDFs • Ask Questions • Get AI-Powered Answers</p>', unsafe_allow_html=True)

# ── Sidebar Configuration ─────────────────────────────────────────────────────
with st.sidebar:
    # Help section at the top
    with st.expander("❓ Help & Instructions", expanded=False):
        st.markdown("""
        **Quick Start:**
        1. 🔑 Enter your Groq API Key below
        2. 📄 Upload PDF files in the main area
        3. 💬 Ask questions in the chat
        
        **Tips:**
        - Use different Session IDs for separate chats
        - Click "Clear Session" to reset history
        - Check "Debug Information" for retrieval details
        
        **Get API Key:** [console.groq.com](https://console.groq.com/keys)
        """)
    
    st.markdown("---")
    st.markdown("## ⚙️ Configuration")
    
    # API Key section (REMOVED - now using main key from environment)
    # api_key_input = st.text_input(...)

    st.markdown("### 🧠 Model Selection")
    selected_model = st.selectbox(
        "Choose a model",
        GROQ_MODELS,
        index=0,
        help="Select the AI model to use for generating answers."
    )

    st.markdown("### ⚙️ advanced setting")
    enable_ocr = st.checkbox(
        "Enable OCR (Slow)",
        value=False,
        help="Check this if your PDF is a scanned image. OCR is slow!"
    )
    
    st.markdown("---")
    
    # Session management
    st.markdown("### 💬 Chat Session")
    session_id = st.text_input(
        "Session ID",
        value="default",
        help="Use different session IDs to maintain separate conversation histories"
    )
    
    if st.button("🗑️ Clear Session", use_container_width=True):
        if "chathistory" in st.session_state and session_id in st.session_state.chathistory:
            st.session_state.chathistory[session_id] = ChatMessageHistory()
            st.success("Session cleared!")
            st.rerun()
    
    st.markdown("---")
    
    # Stats section (will be populated later)
    st.markdown("### 📊 Index Stats")
    stats_placeholder = st.empty()

# Accept key from .env or venv environment
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("❌ Configuration Error: `GROQ_API_KEY` is not set in the environment.")
    st.info("💡 **Tip:** Ensure you have activated the virtual environment or configured your `.env` file correctly.")
    st.stop()

# ── Model Initialization (cached) ─────────────────────────────────────────────
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

@st.cache_resource(show_spinner=False)
def get_embeddings():
    """Cache the embedding model to avoid reloading on every interaction."""
    try:
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"local_files_only": True},
            encode_kwargs={"normalize_embeddings": True}
        )
    except Exception:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            encode_kwargs={"normalize_embeddings": True}
        )

@st.cache_resource(show_spinner=False)
def get_llm(_api_key: str, model_name: str):
    """Cache the LLM client."""
    return ChatGroq(
        groq_api_key=_api_key,
        model_name=model_name
    )

with st.spinner("🚀 Loading AI models..."):
    embeddings = get_embeddings()
    llm = get_llm(api_key, selected_model)

# ── File Upload Section ───────────────────────────────────────────────────────
st.markdown("### 📄 Upload Documents")

uploaded_files = st.file_uploader(
    "Drop your PDF, Word, or Excel files here",
    type=["pdf", "docx", "xlsx", "xls"],
    accept_multiple_files=True,
    help="Upload PDF, Word (.docx), or Excel (.xlsx, .xls) files to query"
)

if not uploaded_files:
    # Welcome state with instructions
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="info-card">
            <h4>📤 Step 1: Upload</h4>
            <p style="color: #a0aec0;">Upload your PDF documents using the uploader above.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="info-card">
            <h4>💬 Step 2: Ask</h4>
            <p style="color: #a0aec0;">Type your questions in the chat below.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="info-card">
            <h4>✨ Step 3: Get Answers</h4>
            <p style="color: #a0aec0;">Receive AI-powered answers from your documents.</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.stop()

# ── Document Processing ───────────────────────────────────────────────────────
file_key = "_".join(sorted([f.name + str(f.size) for f in uploaded_files]))

if "doc_cache_key" not in st.session_state or st.session_state.doc_cache_key != file_key:
    with st.spinner("📖 Processing documents..."):
        all_docs = []
        progress_bar = st.progress(0)
        
        for idx, pdf in enumerate(uploaded_files):
            # Debug info
            # st.write(f"Processing `{pdf.name}` ({pdf.size} bytes)...")
            
            # Create a temp file
            try:
                ext = os.path.splitext(pdf.name)[1].lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                    tmp.write(pdf.getvalue())
                    tmp.flush()  # Ensure data is written
                    tmp_path = tmp.name
                
                # Load with PyPDFLoader
                docs = []
                extraction_method = "None"
                
                # Strategy 1: PyPDFLoader (LangChain default)
                try:
                    loader = PyPDFLoader(tmp_path)
                    docs = loader.load()
                    # Check if ANY page has text, not just the first one
                    if docs and any(d.page_content.strip() for d in docs):
                        extraction_method = "PyPDFLoader"
                    else:
                        docs = [] # Reset if no text found
                except:
                    pass
                
                # Strategy 2: PyMuPDFLoader (Fitz) - Very robust
                if not docs:
                    try:
                        from langchain_community.document_loaders import PyMuPDFLoader
                        loader = PyMuPDFLoader(tmp_path)
                        docs = loader.load()
                        if docs and any(d.page_content.strip() for d in docs):
                            extraction_method = "PyMuPDFLoader"
                        else:
                            docs = []
                    except ImportError:
                        pass
                    except Exception:
                        pass
                
                # Strategy 3: pdfplumber (Great for text extraction)
                if not docs:
                    try:
                        import pdfplumber
                        from langchain_core.documents import Document
                        with pdfplumber.open(tmp_path) as pdf_file:
                            for i, page in enumerate(pdf_file.pages):
                                text = page.extract_text()
                                if text and text.strip():
                                    docs.append(Document(page_content=text, metadata={"page": i}))
                        if docs:
                            extraction_method = "pdfplumber"
                    except ImportError:
                        pass
                    except Exception:
                        pass

                # Strategy 4: pypdf (Low-level fallback)
                if not docs:
                    try:
                        import pypdf
                        from langchain_core.documents import Document
                        reader = pypdf.PdfReader(tmp_path)
                        for i, page in enumerate(reader.pages):
                            text = page.extract_text()
                            if text and text.strip():
                                docs.append(Document(page_content=text, metadata={"page": i}))
                        if docs:
                            extraction_method = "pypdf"
                    except Exception:
                        pass

                # Strategy 5: OCR (Last Resort) - ONLY if enabled
                if not docs and ext == ".pdf" and enable_ocr:
                    st.info(f"👀 No text found in {pdf.name}. Attempting OCR (this will take a while)...")
                    try:
                        import pytesseract
                        from pdf2image import convert_from_path
                        from langchain_core.documents import Document

                        # Convert pages to images with optimized settings for speed
                        # dpi=150 is usually sufficient for OCR, grayscale reduces memory, thread_count speeds up conversion
                        images = convert_from_path(tmp_path, dpi=150, grayscale=True, thread_count=4)
                        
                        import concurrent.futures
                        
                        def process_page(args):
                            idx, img = args
                            # small delay to prevent ui freeze not needed in threads but good practice if heavy
                            return idx, pytesseract.image_to_string(img)

                        # Run OCR in parallel
                        results = []
                        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                            # Submit all pages
                            future_to_page = {executor.submit(process_page, (i, img)): i for i, img in enumerate(images)}
                            
                            for i, future in enumerate(concurrent.futures.as_completed(future_to_page)):
                                # Update progress
                                st.toast(f"Scanning pages... ({i+1}/{len(images)})")
                                try:
                                    page_idx, text = future.result()
                                    if text and text.strip():
                                        results.append((page_idx, text))
                                except Exception as exc:
                                    st.warning(f"Page {future_to_page[future]} generated an exception: {exc}")

                        # Sort results by page index to maintain order
                        results.sort(key=lambda x: x[0])
                        
                        for i, text in results:
                            docs.append(Document(page_content=text, metadata={"page": i}))
                        
                        if docs:
                            extraction_method = "OCR (Tesseract)"
                    except ImportError as e:
                        st.error(f"Import Error: {e}")
                        st.caption("Debug: " + str(sys.path))
                    except Exception as e:
                        if "poppler" in str(e).lower():
                            st.error("⚠️ OCR failed: **Poppler** is not installed or not in PATH.")
                            st.markdown("""
                            **To fix this (Windows):**
                            1. Download [Poppler for Windows](https://github.com/oschwartz10612/poppler-windows/releases/) (ZIP file).
                            2. Extract it to `C:\\Program Files\\Poppler`.
                            3. Add `C:\\Program Files\\Poppler\\Library\\bin` to your System **PATH**.
                            4. **Restart** your terminal/VS Code.
                            """)
                        elif "tesseract" in str(e).lower():
                            st.error("⚠️ OCR failed: **Tesseract** is not installed or not in PATH.")
                            st.markdown("""
                            **To fix this (Windows):**
                            1. Download [Tesseract Installer](https://github.com/UB-Mannheim/tesseract/wiki).
                            2. Install it to `C:\\Program Files\\Tesseract-OCR`.
                            3. Add `C:\\Program Files\\Tesseract-OCR` to your System **PATH**.
                            4. **Restart** your terminal/VS Code.
                            """)
                        else:
                            st.warning(f"OCR failed: {e}")
                
                # Handling Word and Excel fallback if not docs
                if not docs:
                    if ext == ".docx":
                        try:
                            from langchain_community.document_loaders import Docx2txtLoader
                            loader = Docx2txtLoader(tmp_path)
                            docs = loader.load()
                            if docs:
                                extraction_method = "Docx2txt"
                        except Exception as e:
                            st.error(f"Failed to process Word file: {e}")
                    elif ext in [".xlsx", ".xls"]:
                        try:
                            import pandas as pd
                            from langchain_core.documents import Document
                            # Load all sheets
                            excel_data = pd.read_excel(tmp_path, sheet_name=None)
                            for sheet_name, df in excel_data.items():
                                text = df.to_string(index=False)
                                if text.strip():
                                    docs.append(Document(page_content=f"Sheet: {sheet_name}\n{text}", metadata={"sheet": sheet_name}))
                            if docs:
                                extraction_method = "Pandas"
                        except Exception as e:
                            st.error(f"Failed to process Excel file: {e}")

                if not docs:
                    if ext == ".pdf" and not enable_ocr:
                        st.error(f"⚠️ Could not extract text from **{pdf.name}**. If this is a scanned document, please check **'Enable OCR'** in the sidebar and try again.")
                    else:
                        st.warning(f"⚠️ Could not extract text from **{pdf.name}**. The file might be corrupted, empty, or unsupported.")
                else:
                    st.toast(f"✅ Loaded {pdf.name} using {extraction_method}")
                
                # Add metadata
                for d in docs:
                    d.metadata["source_file"] = pdf.name
                
                all_docs.extend(docs)
                
            except Exception as e:
                st.error(f"Failed to process {pdf.name}: {str(e)}")
            
            finally:
                # Cleanup
                if 'tmp_path' in locals():
                    try:
                        os.unlink(tmp_path)
                    except Exception:
                        pass
            
            progress_bar.progress((idx + 1) / len(uploaded_files))
        
        progress_bar.empty()
        
        st.session_state.doc_cache_key = file_key
        st.session_state.all_docs = all_docs
        st.session_state.needs_reindex = True
else:
    all_docs = st.session_state.all_docs
    st.session_state.needs_reindex = False

# Check if documents were loaded successfully
if not all_docs:
    st.error("❌ No text could be extracted from the uploaded PDFs. Please ensure your PDFs contain readable text (not scanned images).")
    st.stop()

# Show uploaded files summary
with st.expander(f"📁 **{len(uploaded_files)} Documents Loaded** ({len(all_docs)} pages)", expanded=False):
    for pdf in uploaded_files:
        st.markdown(f"- 📄 `{pdf.name}` ({pdf.size / 1024:.1f} KB)")

# ── Chunking & Indexing ───────────────────────────────────────────────────────
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=120
)
splits = text_splitter.split_documents(all_docs)

# Filter out empty chunks to prevent ChromaDB errors
splits = [s for s in splits if s.page_content.strip()]

# Check if any text chunks were created
if not splits:
    st.error("❌ No text chunks could be created from your documents. The PDFs may be empty or contain only images.")
    st.stop()

INDEX_DIR = "chroma_index"

if st.session_state.get("needs_reindex", True):
    with st.spinner("🔍 Building search index..."):
        vectorstore = Chroma.from_documents(
            splits,
            embeddings,
            persist_directory=INDEX_DIR
        )
        st.session_state.vectorstore = vectorstore
else:
    if "vectorstore" in st.session_state:
        vectorstore = st.session_state.vectorstore
    else:
        vectorstore = Chroma(
            persist_directory=INDEX_DIR,
            embedding_function=embeddings
        )
        st.session_state.vectorstore = vectorstore

# Update sidebar stats
with stats_placeholder.container():
    st.metric("� Pages", len(all_docs))
    st.metric("🧩 Chunks", len(splits))
    st.metric("📚 Documents", len(uploaded_files))

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20}
)

# ── Helper Functions ──────────────────────────────────────────────────────────
def _join_docs(docs, max_chars=7000):
    chunks, total = [], 0
    for d in docs:
        piece = d.page_content
        if total + len(piece) > max_chars:
            break
        chunks.append(piece)
        total += len(piece)
    return "\n\n---\n\n".join(chunks)

# ── Prompts ───────────────────────────────────────────────────────────────────
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Rewrite the user's latest question into a standalone search query using the chat history for context. "
     "Return only the rewritten query, no extra text."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

qa_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a helpful RAG assistant. Answer questions using ONLY the provided context.\n"
     "If the context does NOT contain the answer, say: 'I couldn't find this information in the uploaded documents.'\n"
     "Be concise but thorough. Use markdown formatting when helpful.\n\n"
     "Context:\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# ── Session State for Chat History ────────────────────────────────────────────
if "chathistory" not in st.session_state:
    st.session_state.chathistory = {}

if "messages" not in st.session_state:
    st.session_state.messages = {}

def get_history(session_id: str):
    if session_id not in st.session_state.chathistory:
        st.session_state.chathistory[session_id] = ChatMessageHistory()
    return st.session_state.chathistory[session_id]

def get_messages(session_id: str):
    if session_id not in st.session_state.messages:
        st.session_state.messages[session_id] = []
    return st.session_state.messages[session_id]

# ── Chat Interface ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 💬 Chat with Your Documents")

# Display chat history
messages = get_messages(session_id)
for message in messages:
    with st.chat_message(message["role"], avatar="🧑" if message["role"] == "user" else "🤖"):
        st.markdown(message["content"])

# Chat input
if user_q := st.chat_input("Ask a question about your documents..."):
    history = get_history(session_id)
    messages = get_messages(session_id)
    
    # Add user message to display
    messages.append({"role": "user", "content": user_q})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(user_q)
    
    # Generate response
    with st.chat_message("assistant", avatar="🤖"):
        with st.spinner("Thinking..."):
            # Rewrite question with history
            rewrite_msgs = contextualize_q_prompt.format_messages(
                chat_history=history.messages,
                input=user_q
            )
            standalone_q = llm.invoke(rewrite_msgs).content.strip()
            
            # Retrieve chunks
            docs = retriever.invoke(standalone_q)
            
            if not docs:
                answer = "I couldn't find relevant information in the uploaded documents. Please try rephrasing your question."
            else:
                context_str = _join_docs(docs)
                qa_msgs = qa_prompt.format_messages(
                    chat_history=history.messages,
                    input=user_q,
                    context=context_str
                )
                answer = llm.invoke(qa_msgs).content
        
        st.markdown(answer)
        
        # Show sources in a subtle way
        if docs:
            sources = list(set([d.metadata.get('source_file', 'Unknown') for d in docs]))
            st.caption(f"📎 Sources: {', '.join(sources)}")
    
    # Update history
    messages.append({"role": "assistant", "content": answer})
    history.add_user_message(user_q)
    history.add_ai_message(answer)

# ── Debug Section (collapsed by default) ──────────────────────────────────────
if messages:
    with st.expander("🔧 Debug Information", expanded=False):
        st.markdown("**Last Query Details:**")
        if 'standalone_q' in dir():
            st.code(standalone_q, language="text")
        if 'docs' in dir() and docs:
            st.markdown(f"**Retrieved {len(docs)} relevant chunks**")
            for i, doc in enumerate(docs, 1):
                st.markdown(f"- **{doc.metadata.get('source_file', 'Unknown')}** (page {doc.metadata.get('page', '?')})")