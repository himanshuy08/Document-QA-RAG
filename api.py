from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import time

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ── Config ────────────────────────────────────────────────────────────────────
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "pdf_docs"
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:latest"          
TOP_K = 3                       

# ── Prompt ────────────────────────────────────────────────────────────────────
PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer is not in the context, say "I could not find relevant information in the uploaded documents."
Do not make up information.

Context:
{context}

Question: {question}

Answer:"""

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(title="PDF RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load vectorstore and chain once at startup ────────────────────────────────
print("Loading embedding model and vectorstore...")
embeddings = OllamaEmbeddings(model=EMBED_MODEL)
vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings
)
retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

llm = ChatOllama(model=LLM_MODEL)
prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

def format_docs(docs):
    return "\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}, Page {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print(f"RAG chain ready. LLM: {LLM_MODEL}, Retriever top_k: {TOP_K}")

# ── Request / Response models ─────────────────────────────────────────────────
class QueryRequest(BaseModel):
    question: str

class SourceChunk(BaseModel):
    source: str
    page: int
    content: str

class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    latency_ms: float

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "running", "model": LLM_MODEL, "top_k": TOP_K}

@app.get("/health")
def health():
    count = vectorstore._collection.count()
    return {"status": "ok", "chunks_indexed": count}

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    start = time.time()

    # Retrieve source chunks
    source_docs = retriever.invoke(req.question)

    # Generate answer
    answer = rag_chain.invoke(req.question)

    latency_ms = round((time.time() - start) * 1000, 1)

    sources = [
        SourceChunk(
            source=d.metadata.get("source", "unknown"),
            page=int(d.metadata.get("page", 0)),
            content=d.page_content[:300]
        )
        for d in source_docs
    ]

    return QueryResponse(answer=answer, sources=sources, latency_ms=latency_ms)