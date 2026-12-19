# ==============================================================================
# BLOCK: Imports & Environment Setup
# Imports standard-library utilities, FastAPI, Pydantic, and LangChain modules,
# then loads variables from a local .env file when running outside Docker.
# ==============================================================================
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

load_dotenv()

# ==============================================================================
# BLOCK: Configuration & In-Memory Cache
# Reads API keys, model names, PDF path, and FAISS output directory from the
# environment, creates the FastAPI app, and caches the loaded vectorstore.
# ==============================================================================
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
PDF_PATH = Path(os.getenv("PDF_PATH", "/app/docs/spotify_web_app_architecture.pdf"))
FAISS_DIR = Path(os.getenv("FAISS_DIR", "/app/artifacts/faiss_index"))

app = FastAPI(title="RAG Backend", version="1.0.0")

_vectorstore: FAISS | None = None


# ==============================================================================
# CLASS: QueryRequest
# Validates the incoming JSON payload for /query (non-empty question and
# bounded top_k retrieval count).
# ==============================================================================
class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=4, ge=1, le=8)


# ==============================================================================
# CLASS: SourceChunk
# Represents a single retrieved PDF chunk returned alongside the final answer.
# ==============================================================================
class SourceChunk(BaseModel):
    page: int | str
    content: str


# ==============================================================================
# CLASS: QueryResponse
# Defines the outgoing JSON response schema containing the answer and sources.
# ==============================================================================
class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


# ==============================================================================
# FUNCTION: _get_or_build_vectorstore
# Returns the cached FAISS store if already in memory; otherwise loads it from
# FAISS_DIR or builds it from PDF_PATH, chunks it, embeds it, and saves it.
# ==============================================================================
def _get_or_build_vectorstore() -> FAISS:
    global _vectorstore

    if _vectorstore is not None:
        return _vectorstore
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is not set.")
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at {PDF_PATH}")

    embeddings = OpenAIEmbeddings(model=EMBED_MODEL, api_key=OPENAI_API_KEY)
    index_file = FAISS_DIR / "index.faiss"

    if index_file.exists():
        store = FAISS.load_local(str(FAISS_DIR), embeddings, allow_dangerous_deserialization=True)
    else:
        pages = PyPDFLoader(str(PDF_PATH)).load()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
        chunks = splitter.split_documents(pages)
        store = FAISS.from_documents(chunks, embeddings)
        FAISS_DIR.mkdir(parents=True, exist_ok=True)
        store.save_local(str(FAISS_DIR))

    _vectorstore = store
    return store


# ==============================================================================
# FUNCTION: _get_rag_chain
# Builds a retrieval-augmented generation chain using a FAISS similarity
# retriever, a grounded context-only prompt, and ChatOpenAI.
# ==============================================================================
def _get_rag_chain(top_k: int):
    store = _get_or_build_vectorstore()
    retriever = store.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
    llm = ChatOpenAI(model=OPENAI_MODEL, temperature=0.1, api_key=OPENAI_API_KEY)

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer strictly using the retrieved PDF context. If the answer is not in the context, "
            "say you cannot find it in the document.\n\nContext:\n{context}",
        ),
        ("human", "{input}"),
    ])
    doc_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
    return create_retrieval_chain(retriever=retriever, combine_docs_chain=doc_chain)


# ==============================================================================
# ENDPOINT: GET /health
# Reports service liveness, whether the target PDF is present, the FAISS
# directory path, and whether LangSmith tracing is enabled.
# ==============================================================================
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "pdf_exists": PDF_PATH.exists(),
        "faiss_dir": str(FAISS_DIR),
        "langsmith_tracing": os.getenv("LANGSMITH_TRACING", "false"),
    }


# ==============================================================================
# ENDPOINT: POST /query
# Runs the RAG chain for the user's question, maps errors to HTTP status codes,
# and returns the answer with 1-based page citations.
# ==============================================================================
@app.post("/query", response_model=QueryResponse)
def query_rag(payload: QueryRequest) -> QueryResponse:
    try:
        chain = _get_rag_chain(top_k=payload.top_k)
        result = chain.invoke({"input": payload.question})
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sources = [
        SourceChunk(
            page=doc.metadata.get("page", 0) + 1 if isinstance(doc.metadata.get("page"), int) else "N/A",
            content=doc.page_content,
        )
        for doc in result.get("context", [])
    ]
    return QueryResponse(answer=result["answer"], sources=sources)