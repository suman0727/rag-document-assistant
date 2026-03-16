# 📄 Enterprise Document Intelligence System

> An AI-powered document QA assistant built with RAG (Retrieval-Augmented Generation).
> Upload any company document and ask questions in plain English.

---

## 🎯 What It Does

- Upload PDFs, Word documents, or text files
- Ask natural language questions about their content  
- Get accurate answers sourced directly from your documents
- See exactly which document sections were used

---

## 🏗️ Architecture
```
Documents (PDF / DOCX / TXT)
       ↓
[Document Loader]   — LangChain loaders
       ↓
[Text Chunker]      — RecursiveCharacterTextSplitter
       ↓
[Embedding Model]   — sentence-transformers/all-MiniLM-L6-v2
       ↓
[FAISS Vector DB]   — persisted locally
       ↑
[Similarity Search] ← User question (embedded)
       ↓
[Prompt Builder]    — context + question
       ↓
[Groq LLM]          — Llama 3.1 8B
       ↓
[Streamlit UI]      — answer + source attribution
```

---

## 🛠️ Tech Stack

| Component        | Technology                              |
|------------------|-----------------------------------------|
| Framework        | LangChain 0.3.x                         |
| Embeddings       | sentence-transformers/all-MiniLM-L6-v2  |
| Vector Database  | FAISS (CPU)                             |
| LLM              | Llama 3.1 8B via Groq API (free)        |
| UI               | Streamlit                               |
| Language         | Python 3.10+                            |

---

## 🚀 Installation

### Prerequisites
- Python 3.10+
- Free Groq API key from https://console.groq.com

### Setup
```bash
# Clone the repository
git clone https://github.com/yourusername/rag-document-assistant.git
cd rag-document-assistant

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set your API key
# Windows:
$env:GROQ_API_KEY="gsk_your_key_here"
# Mac/Linux:
export GROQ_API_KEY="gsk_your_key_here"
```

---

## 📖 Usage

### Option 1 — Streamlit UI
```bash
streamlit run app/streamlit_app.py
```

1. Click **Load AI Model** in sidebar
2. Upload your documents (PDF, TXT, DOCX)
3. Click **Index Documents**
4. Ask questions in the chat box

### Option 2 — Command Line
```bash
# Place documents in data/ folder
python main.py

# Force rebuild index
python main.py --reindex
```

---

## 📁 Project Structure
```
rag-document-assistant/
├── data/                    # Your documents go here
├── vector_store/            # Auto-created FAISS index
├── app/
│   └── streamlit_app.py     # Streamlit UI
├── utils/
│   ├── document_loader.py   # PDF/TXT/DOCX loading
│   ├── chunker.py           # Text splitting
│   ├── embedder.py          # Sentence embeddings
│   ├── vector_store.py      # FAISS management
│   └── rag_pipeline.py      # RAG chain
├── models/
│   └── llm_loader.py        # Groq LLM loader
├── config.py                # All settings
├── main.py                  # CLI entry point
└── requirements.txt
```

---

## ⚙️ Configuration

Edit `config.py` to customize:

| Setting          | Default                  | Description                    |
|------------------|--------------------------|--------------------------------|
| `CHUNK_SIZE`     | 800                      | Characters per chunk           |
| `CHUNK_OVERLAP`  | 150                      | Overlap between chunks         |
| `TOP_K`          | 6                        | Chunks retrieved per query     |
| `LLM_MODEL`      | llama-3.1-8b-instant     | Groq model                     |
| `TEMPERATURE`    | 0.1                      | Lower = more factual           |

---

## 📊 Test Results

Tested against 3 enterprise documents — HR Policy, Refund Policy, Contract:
```
HR Policy Questions     14/14   100% ✅
Refund Policy Questions 10/10   100% ✅
Contract Questions      10/10   100% ✅
Out-of-Scope Refusals    3/3    100% ✅

Overall Accuracy        37/37   100% 🏆
```

---

## 🔬 Key Features

- ✅ Multi-format support (PDF, DOCX, TXT)
- ✅ Persistent FAISS index (no re-embedding on restart)
- ✅ Source attribution (see which file answered your question)
- ✅ Out-of-scope detection (refuses to hallucinate)
- ✅ Cloud LLM via Groq (zero RAM on local machine)
- ✅ Production-style modular codebase

---

## 👤 Author

**Suman Kumari**
Data Scientist | 
[LinkedIn](https://linkedin.com/in/yourprofile) | [GitHub](https://github.com/yourusername)