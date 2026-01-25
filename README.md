# 📚 Advanced RAG Document Assistant

A powerful, high-performance Retrieval-Augmented Generation (RAG) assistant built with **Streamlit**, **LangChain**, and **Groq**. This application enables zero-config querying of multiple document formats with a sleek, futuristic interface.

## ✨ New Features

- **Multi-Format Support**: Now supports **PDF**, **Word (.docx)**, and **Excel (.xlsx, .xls)** files.
- **Image-Free Extraction**: Automatically removes/ignores images during processing to focus on pure text content.
- **Zero-Config UI**: API key input removed from the sidebar. The app is pre-configured to work out of the box using a shared main key.
- **Smart Formatting**: Excel files are indexed by sheet name, and Word documents are parsed for maximum textual accuracy.

## 🛠️ Features

- **Multi-Model Intelligence**: Choose from Groq's latest models like **Llama 3.3**, **Gemma 2**, and more.
- **Robust PDF Processing**:
  - Multi-strategy extraction (PyPDF, PyMuPDF, pdfplumber).
  - **OCR Fallback**: Automated Tesseract/Poppler integration for scanned documents.
- **Modern UI/UX**: Premium dark-mode design with glassmorphism and smooth animations.
- **Session Intelligence**: Per-session chat history and debug views for retrieval analysis.

## 🚀 Quick Start

### Installation

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running Locally

```bash
streamlit run Rag_chatbot.py
```

## ⚙️ Configuration

The app is designed to be plug-and-play. However, for local development:
- The API key is pre-set in the `.env` file and `venv` activation scripts.
- To use your own key, update the `GROQ_API_KEY` in `.env`.

## ☁️ Deployment

1. Push your code to GitHub.
2. Log in to [Streamlit Cloud](https://streamlit.io/cloud).
3. In your app settings, add your `GROQ_API_KEY` to the **Secrets** section:
   ```toml
   GROQ_API_KEY = "your_api_key_here"
   ```

## 📄 License

MIT
