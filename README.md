# Document-QA-RAG 📄✨

A powerful **Retrieval Augmented Generation (RAG)** system for intelligent document question-answering. Upload PDFs, ask questions, and get accurate answers backed by source citations using local LLMs and vector embeddings.

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8+-blue.svg" alt="Python 3.8+">
  <img src="https://img.shields.io/badge/FastAPI-0.111.0-green.svg" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangChain-0.2.0-orange.svg" alt="LangChain">
  <img src="https://img.shields.io/badge/ChromaDB-0.5.0-purple.svg" alt="ChromaDB">
</p>

---

## 🚀 Features

✅ **PDF Document Ingestion** - Load and process PDF documents into a vector database  
✅ **Semantic Search** - Find relevant content using embeddings with ChromaDB  
✅ **Local LLM Integration** - Use Ollama with Llama 3.2 for privacy-first inference  
✅ **Source Attribution** - Get answers with citations showing source documents and page numbers  
✅ **RESTful API** - FastAPI backend with CORS support for easy integration  
✅ **Modern Web UI** - Interactive frontend for document upload and Q&A  
✅ **Performance Evaluation** - Built-in evaluation framework with precision metrics  
✅ **Low Latency** - Optimized retrieval and inference for fast responses  

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Web Frontend (UI)                     │
│                  (index.html)                           │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP/REST
┌──────────────────────▼──────────────────────────────────┐
│              FastAPI Backend (api.py)                   │
│          • Query Endpoint (/query)                      │
│          • Health Check (/health)                       │
│          • CORS Middleware                             │
└──────────┬──────────────────────────────┬───────────────┘
           │                              │
    ┌──────▼────────┐           ┌─────────▼──────────┐
    │  RAG Chain    │           │   LangChain        │
    │ (Retriever +  │           │  • Prompts         │
    │  LLM + Parser)│           │  • Output Parsers  │
    └──────┬────────┘           └─────────────────────┘
           │
    ┌──────▼──────────────────────────────────────────┐
    │  ChromaDB Vector Store (chroma_db/)            │
    │  • PDF Chunks                                   │
    │  • Embeddings (nomic-embed-text)               │
    └──────┬──────────────────────────────────────────┘
           │
    ┌──────▼──────────────────────────────────────────┐
    │    Ollama Local Models                         │
    │  • nomic-embed-text (embeddings)              │
    │  • llama3.2 (LLM inference)                   │
    └───────────────────────────────────────────────┘
```

---

## 📋 Prerequisites

- **Python** 3.8 or higher
- **Ollama** ([Download](https://ollama.ai)) with models:
  - `nomic-embed-text` (for embeddings)
  - `llama3.2:latest` (for LLM responses)
- **pip** for package management

---

## 🔧 Installation

### 1. Clone the Repository
```bash
git clone https://github.com/himanshuy08/Document-QA-RAG.git
cd Document-QA-RAG
```

### 2. Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Up Ollama Models
```bash
# Make sure Ollama is running
ollama serve

# In another terminal, pull required models
ollama pull nomic-embed-text
ollama pull llama3.2
```

---

## 📖 Usage

### Step 1: Ingest PDF Documents

Place your PDF files in the `docs/` directory, then run:

```bash
python ingest.py --pdf_dir ./docs
```

**Output:**
```
=== PDF Ingestion Pipeline ===

Loading: os.pdf
  -> 50 pages loaded

Total chunks after splitting: 250
Embedding with Ollama model: nomic-embed-text
Stored 250 chunks in ChromaDB at './chroma_db'
Embedding time: 45.3s

Ingestion complete.
```

### Step 2: Start the API Server

```bash
python -m uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

API will be available at: `http://localhost:8000`

**Health Check:**
```bash
curl http://localhost:8000/health
# {"status": "ok", "chunks_indexed": 250}
```

### Step 3: Query via API

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is a process?"}'
```

**Response:**
```json
{
  "answer": "A process is a program in execution...",
  "sources": [
    {
      "source": "os.pdf",
      "page": 5,
      "content": "A process is a program during execution..."
    }
  ],
  "latency_ms": 2500
}
```

### Step 4: Open Web UI

```bash
# Simply open index.html in your browser
open index.html
```

Or use Python's built-in server:
```bash
python -m http.server 8001
# Visit http://localhost:8001
```

### Step 5: Evaluate Performance

Run the evaluation suite to test retrieval quality and latency:

```bash
python evaluate.py
```

**Output:**
```json
{
  "summary": {
    "total_questions": 25,
    "avg_precision_at_3": 0.6933,
    "avg_latency_ms": 2619.5
  },
  "per_question": [...]
}
```

---

## 📁 Project Structure

```
Document-QA-RAG/
├── api.py                 # FastAPI server with RAG endpoints
├── ingest.py             # PDF ingestion pipeline
├── evaluate.py           # Performance evaluation suite
├── index.html            # Web UI (HTML/CSS/JS)
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore rules
├── docs/                # PDF documents folder
│   └── os.pdf          # Sample Operating Systems PDF
└── chroma_db/           # Vector database (auto-created)
    └── *.sqlite3        # ChromaDB storage
```

---

## ⚙️ Configuration

Edit these parameters in `api.py` and `ingest.py`:

```python
# Vector Database
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_docs"

# Models
EMBED_MODEL = "nomic-embed-text"      # Embedding model
LLM_MODEL = "llama3.2:latest"         # Language model

# Retrieval
TOP_K = 3                              # Number of chunks to retrieve

# Chunking
CHUNK_SIZE = 500                       # Characters per chunk
CHUNK_OVERLAP = 50                     # Overlap between chunks
```

---

## 📊 Performance Metrics

Based on evaluation with 25 operating system questions:

| Metric | Value |
|--------|-------|
| Avg Precision@3 | 69.3% |
| Avg Latency | 2,619.5 ms |
| Total Questions | 25 |
| Chunks Indexed | 250 |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI 0.111.0 |
| Server | Uvicorn 0.29.0 |
| RAG Framework | LangChain 0.2.0 |
| Vector DB | ChromaDB 0.5.0 |
| Embeddings | Nomic Embed Text |
| LLM | Llama 3.2 (via Ollama) |
| HTTP Client | Requests 2.31.0 |
| PDF Processing | PyPDF 4.2.0 |
| Validation | Pydantic 2.7.1 |

---

## 🚨 Troubleshooting

### Issue: "Ollama connection refused"
**Solution:** Ensure Ollama is running:
```bash
ollama serve
```

### Issue: "Model not found: nomic-embed-text"
**Solution:** Pull the model:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

### Issue: "ChromaDB directory not found"
**Solution:** Run the ingestion script first:
```bash
python ingest.py --pdf_dir ./docs
```

### Issue: "CORS error in browser"
**Solution:** Already configured in `api.py`. Make sure API server is running.

---

## 📚 API Documentation

Once the server is running, visit:
- **Interactive Docs:** `http://localhost:8000/docs` (Swagger UI)
- **ReDoc:** `http://localhost:8000/redoc`

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Server status |
| GET | `/health` | Health check with chunk count |
| POST | `/query` | Query documents (main endpoint) |

---

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest improvements
- Submit pull requests
- Improve documentation

---

## 📝 License

This project is open source and available under the MIT License.

---

## 👨‍💻 Author

Created by **Himanshu** - RAG & AI enthusiast

**GitHub:** [@himanshuy08](https://github.com/himanshuy08)

---

## 🎯 Roadmap

- [ ] Multi-document comparison
- [ ] Chat history & context persistence
- [ ] Support for more file formats (DOCX, TXT, MD)
- [ ] Fine-tuning capabilities
- [ ] Query expansion & rewriting
- [ ] Hybrid search (BM25 + Vector)
- [ ] Docker deployment
- [ ] Cost optimization for large-scale deployments

---

**Star ⭐ this repository if you find it useful!**
