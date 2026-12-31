import os
from functools import lru_cache
from urllib.parse import urlparse

import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pinecone import PineconeError

import rag

load_dotenv()

app = FastAPI(title="FAQ Document RAG API")


def _configured_origins() -> list[str]:
    return [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "").split(",")
        if origin.strip()
    ]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_configured_origins(),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@lru_cache(maxsize=4)
def _connect_index(api_key: str, index_name: str):
    return rag.connect_pinecone(api_key, index_name)


@lru_cache(maxsize=4)
def _create_ollama_client(host: str, api_key: str | None):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    return ollama.Client(host=host, headers=headers)


def get_index():
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Pinecone is not configured on the backend.",
        )
    index_name = os.getenv("PINECONE_INDEX_NAME", "faq-embeddings")
    return _connect_index(api_key, index_name)


def get_document_namespace() -> str:
    return os.getenv("PINECONE_DOCUMENT_NAMESPACE", "documents")


def get_ollama_client():
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    api_key = os.getenv("OLLAMA_API_KEY")
    if urlparse(host).hostname in {"localhost", "127.0.0.1", "::1"}:
        api_key = None
    if urlparse(host).hostname == "ollama.com" and not api_key:
        raise HTTPException(
            status_code=503,
            detail="OLLAMA_API_KEY is required for the hosted Ollama endpoint.",
        )
    return _create_ollama_client(host, api_key)


def get_ollama_model() -> str:
    return os.getenv("OLLAMA_MODEL", "gemma4:31b")


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "RAG API is running"}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename.strip():
        raise HTTPException(status_code=400, detail="Choose a named document.")

    try:
        content = await file.read(rag.MAX_FILE_SIZE_BYTES + 1)
        if len(content) > rag.MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{filename} exceeds the 20 MB upload limit.",
            )
        count = rag.index_document(
            get_index(), get_document_namespace(), filename, content
        )
        return {
            "message": "Document indexed successfully",
            "filename": filename,
            "chunks": count,
        }
    except rag.DocumentProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except rag.DocumentIndexingError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except PineconeError:
        raise HTTPException(status_code=502, detail="Pinecone indexing failed.")
    finally:
        await file.close()


@app.post("/api/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")

    try:
        chunks = rag.retrieve_document_chunks(
            get_index(), question, get_document_namespace()
        )

        if not chunks:
            return {"answer": "No relevant document passages found.", "sources": []}

        response = get_ollama_client().chat(
            model=get_ollama_model(),
            messages=rag.build_rag_messages(question, chunks),
        )
        answer = (response.message.content or "").strip()
        if not answer:
            raise HTTPException(status_code=502, detail="Ollama returned an empty answer.")

        return {
            "answer": answer,
            "sources": [
                {
                    "source_name": chunk.source_name,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                }
                for chunk in chunks
            ],
        }
    except (ConnectionError, ollama.RequestError):
        raise HTTPException(
            status_code=503,
            detail=(
                "Could not connect to Ollama. Check OLLAMA_HOST and verify "
                "that the Ollama service is reachable."
            ),
        )
    except ollama.ResponseError:
        raise HTTPException(
            status_code=502,
            detail=(
                "Ollama rejected the request. Check OLLAMA_MODEL and, for hosted "
                "Ollama, verify OLLAMA_API_KEY."
            ),
        )
    except PineconeError:
        raise HTTPException(status_code=502, detail="Pinecone search failed.")


@app.post("/api/faq")
def search_faq(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")

    try:
        chunks = rag.search_faqs(get_index(), question)

        if not chunks:
            return {"answer": "No matching FAQ records found.", "sources": []}

        response = get_ollama_client().chat(
            model=get_ollama_model(),
            messages=rag.build_rag_messages(question, chunks),
        )
        answer = (response.message.content or "").strip()
        if not answer:
            raise HTTPException(status_code=502, detail="Ollama returned an empty answer.")

        return {
            "answer": answer,
            "sources": [
                {
                    "source_name": chunk.source_name,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                }
                for chunk in chunks
            ],
        }
    except (ConnectionError, ollama.RequestError):
        raise HTTPException(
            status_code=503,
            detail=(
                "Could not connect to Ollama. Check OLLAMA_HOST and verify "
                "that the Ollama service is reachable."
            ),
        )
    except ollama.ResponseError:
        raise HTTPException(
            status_code=502,
            detail=(
                "Ollama rejected the request. Check OLLAMA_MODEL and, for hosted "
                "Ollama, verify OLLAMA_API_KEY."
            ),
        )
    except PineconeError:
        raise HTTPException(status_code=502, detail="Pinecone search failed.")