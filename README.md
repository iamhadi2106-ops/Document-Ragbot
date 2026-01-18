# 📚 RAG Chatbot with Groq

A powerful Retrieval-Augmented Generation (RAG) chatbot built with Streamlit, LangChain, and Groq. This application allows users to upload PDF documents and ask questions about them, leveraging advanced LLMs like Llama 3 and Mixtral for accurate answers.

## ✨ Features

- **Multi-Model Support**: Choose from various Groq models (Llama 3, Mixtral, Gemma, etc.).
- **Robust PDF Processing**:
  - Uses `PyPDFLoader` as the primary extractor.
  - Fallback to `PyMuPDF` and `pdfplumber` for complex PDFs.
  - **OCR Capabilities**: Built-in support for scanned documents using Tesseract and Poppler.
- **Modern UI**: A sleek, dark-themed user interface with responsiveness.
- **Session Management**: Maintain chat history and clear sessions easily.

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- [Groq API Key](https://console.groq.com/keys)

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

3. **(Optional) Install System Dependencies for OCR:**
   - **Windows:**
     - Install [Poppler](https://github.com/oschwartz10612/poppler-windows/releases/) and add to PATH.
     - Install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and add to PATH.
   - **Linux (Debian/Ubuntu):**
     ```bash
     sudo apt-get install poppler-utils tesseract-ocr
     ```

### Running the App

```bash
streamlit run Rag_chatbot.py
```

## 🛠️ Configuration

You can configure the application using environment variables or the sidebar in the app.

- Create a `.env` file in the root directory:
  ```env
  GROQ_API_KEY=your_groq_api_key_here
  ```

## ☁️ Deployment on Streamlit Cloud

1. Push your code to GitHub.
2. Log in to [Streamlit Cloud](https://streamlit.io/cloud).
3. Connect your repository.
4. Add your `GROQ_API_KEY` in the "Secrets" section of the app settings.

## 📄 License

MIT
