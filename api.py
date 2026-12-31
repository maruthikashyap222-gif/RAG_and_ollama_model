import os
import logging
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

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("rag_api")

app = FastAPI(title="FAQ Document RAG API")


# -------------------------------
# CORS CONFIGURATION
# -------------------------------

def configured_origins():
    origins = [
        origin.strip().rstrip("/")
        for origin in os.getenv("CORS_ORIGINS", "").split(",")
        if origin.strip()
    ]
    return origins


app.add_middleware(
    CORSMiddleware,
    allow_origins=configured_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


# -------------------------------
# PINECONE CONNECTION
# -------------------------------

@lru_cache(maxsize=4)
def connect_index(api_key: str, index_name: str):
    return rag.connect_pinecone(api_key, index_name)


def get_index():
    api_key = os.getenv("PINECONE_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="PINECONE_API_KEY is missing."
        )

    index_name = os.getenv(
        "PINECONE_INDEX_NAME",
        "faq-embeddings"
    )

    try:
        return connect_index(api_key, index_name)
    except PineconeError:
        logger.exception("Pinecone connection failed")
        raise HTTPException(
            status_code=502,
            detail="Could not connect to Pinecone. Check Render logs."
        )


def get_document_namespace():
    return os.getenv(
        "PINECONE_DOCUMENT_NAMESPACE",
        "documents"
    )


# -------------------------------
# OLLAMA CONNECTION
# -------------------------------

@lru_cache(maxsize=4)
def create_ollama_client(host: str, api_key: str | None):
    headers = {}

    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    return ollama.Client(
        host=host,
        headers=headers
    )


def get_ollama_client():
    host = os.getenv(
        "OLLAMA_HOST",
        "http://localhost:11434"
    ).rstrip("/")

    api_key = os.getenv("OLLAMA_API_KEY")

    hostname = urlparse(host).hostname

    if hostname in {"localhost", "127.0.0.1", "::1"}:
        api_key = None

    if hostname == "ollama.com" and not api_key:
        raise HTTPException(
            status_code=503,
            detail="OLLAMA_API_KEY is required."
        )

    return create_ollama_client(host, api_key)


def get_ollama_model():
    return os.getenv(
        "OLLAMA_MODEL",
        "gemma4:31b"
    )


# -------------------------------
# REQUEST MODEL
# -------------------------------

class QuestionRequest(BaseModel):
    question: str


# -------------------------------
# COMMON AI ANSWER FUNCTION
# -------------------------------

def generate_answer(question, chunks):

    if not chunks:
        return {
            "answer": "No relevant document passages found.",
            "sources": []
        }

    messages = rag.build_rag_messages(
        question,
        chunks
    )

    response = get_ollama_client().chat(
        model=get_ollama_model(),
        messages=messages
    )

    answer = (response.message.content or "").strip()

    if not answer:
        raise HTTPException(
            status_code=502,
            detail="Ollama returned an empty answer."
        )

    return {
        "answer": answer,
        "sources": [
            {
                "source_name": chunk.source_name,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text
            }
            for chunk in chunks
        ]
    }


# -------------------------------
# ERROR HANDLING
# -------------------------------

def handle_ollama_error(exc):

    logger.exception("Ollama request failed")

    if isinstance(exc, ollama.ResponseError):
        raise HTTPException(
            status_code=502,
            detail=(
                "Ollama rejected the request. Check "
                "OLLAMA_MODEL and your Ollama API key."
            )
        )

    raise HTTPException(
        status_code=503,
        detail=(
            "Could not connect to Ollama. Check "
            "OLLAMA_HOST and Render environment variables."
        )
    )


# -------------------------------
# HOME
# -------------------------------

@app.get("/")
def home():
    return {
        "message": "RAG API is running",
        "status": "online"
    }


# -------------------------------
# HEALTH CHECK
# -------------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "pinecone_configured": bool(
            os.getenv("PINECONE_API_KEY")
        ),
        "ollama_configured": bool(
            os.getenv("OLLAMA_API_KEY")
        ),
        "ollama_model": get_ollama_model()
    }


# -------------------------------
# DOCUMENT UPLOAD
# -------------------------------

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):

    filename = file.filename or ""

    if not filename.strip():
        raise HTTPException(
            status_code=400,
            detail="Choose a document."
        )

    try:
        content = await file.read(
            rag.MAX_FILE_SIZE_BYTES + 1
        )

        if len(content) > rag.MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="File exceeds the 20 MB limit."
            )

        index = get_index()

        count = rag.index_document(
            index,
            get_document_namespace(),
            filename,
            content
        )

        logger.info(
            "Document indexed: %s, chunks: %s",
            filename,
            count
        )

        return {
            "message": "Document indexed successfully",
            "filename": filename,
            "chunks": count
        }

    except HTTPException:
        raise

    except rag.DocumentProcessingError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except rag.DocumentIndexingError as exc:
        logger.exception("Document indexing failed")
        raise HTTPException(
            status_code=500,
            detail=str(exc)
        )

    except PineconeError:
        logger.exception("Pinecone upload failed")
        raise HTTPException(
            status_code=502,
            detail="Pinecone indexing failed. Check Render logs."
        )

    finally:
        await file.close()


# -------------------------------
# DOCUMENT RAG QUESTION
# -------------------------------

@app.post("/api/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Enter a question."
        )

    try:
        index = get_index()

        logger.info("Searching document namespace")

        chunks = rag.retrieve_document_chunks(
            index,
            question,
            get_document_namespace()
        )

        logger.info(
            "Retrieved %s document chunks",
            len(chunks)
        )

        return generate_answer(question, chunks)

    except HTTPException:
        raise

    except PineconeError:
        logger.exception("Pinecone document search failed")
        raise HTTPException(
            status_code=502,
            detail=(
                "Pinecone document search failed. "
                "Check Render logs for the actual error."
            )
        )

    except (ConnectionError, ollama.RequestError) as exc:
        handle_ollama_error(exc)

    except ollama.ResponseError as exc:
        handle_ollama_error(exc)


# -------------------------------
# FAQ SEARCH
# -------------------------------

@app.post("/api/faq")
def search_faq(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Enter a question."
        )

    try:
        index = get_index()

        logger.info("Searching FAQ collection")

        chunks = rag.search_faqs(
            index,
            question
        )

        logger.info(
            "Retrieved %s FAQ chunks",
            len(chunks)
        )

        if not chunks:
            return {
                "answer": "No matching FAQ records found.",
                "sources": []
            }

        return generate_answer(question, chunks)

    except HTTPException:
        raise

    except PineconeError:
        logger.exception("Pinecone FAQ search failed")
        raise HTTPException(
            status_code=502,
            detail=(
                "Pinecone FAQ search failed. "
                "Check Render logs for the actual error."
            )
        )

    except (ConnectionError, ollama.RequestError) as exc:
        handle_ollama_error(exc)

    except ollama.ResponseError as exc:
        handle_ollama_error(exc)