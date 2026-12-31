import os
import logging
from functools import lru_cache
from urllib.parse import urlparse

import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pinecone import PineconeError

import rag

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("document-rag")

app = FastAPI(
    title="Document RAG Chatbot API",
    description="Upload documents and ask questions using Pinecone and Ollama.",
    version="1.0.0",
)

# CORS configuration
origins = [
    item.strip()
    for item in os.getenv("CORS_ORIGINS", "").split(",")
    if item.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins or ["*"],
    allow_credentials=bool(origins),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


# Request model
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)


# Pinecone connection
@lru_cache(maxsize=4)
def connect_index(api_key: str, index_name: str):
    return rag.connect_pinecone(api_key, index_name)


def get_index():
    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv(
        "PINECONE_INDEX_NAME", "faq-embeddings"
    )

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="PINECONE_API_KEY is missing."
        )

    try:
        return connect_index(api_key, index_name)
    except PineconeError:
        logger.exception("Pinecone connection failed")
        raise HTTPException(
            status_code=502,
            detail="Pinecone connection failed. Check Render logs."
        )


def get_namespace():
    return os.getenv(
        "PINECONE_DOCUMENT_NAMESPACE", "documents"
    )


# Ollama connection
@lru_cache(maxsize=4)
def create_ollama_client(host: str, api_key: str):
    headers = {
        "Authorization": f"Bearer {api_key}"
    } if api_key else {}

    return ollama.Client(
        host=host,
        headers=headers
    )


def get_ollama_client():
    host = os.getenv(
        "OLLAMA_HOST", "https://ollama.com"
    ).rstrip("/")

    api_key = os.getenv("OLLAMA_API_KEY", "")

    if urlparse(host).hostname == "ollama.com" and not api_key:
        raise HTTPException(
            status_code=503,
            detail="OLLAMA_API_KEY is missing."
        )

    return create_ollama_client(host, api_key)


def get_ollama_model():
    model = os.getenv("OLLAMA_MODEL", "").strip()

    if not model:
        raise HTTPException(
            status_code=503,
            detail="Set OLLAMA_MODEL in Render Environment."
        )

    return model


# Generate AI response
def generate_answer(question, chunks):
    try:
        client = get_ollama_client()
        model = get_ollama_model()

        response = client.chat(
            model=model,
            messages=rag.build_rag_messages(
                question, chunks
            )
        )

        answer = (
            response.message.content or ""
        ).strip()

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="Ollama returned an empty answer."
            )

        return answer

    except ollama.ResponseError as exc:
        logger.exception("Ollama rejected the request")
        raise HTTPException(
            status_code=502,
            detail=f"Ollama error: {exc.error}"
        )

    except ollama.RequestError:
        logger.exception("Ollama connection failed")
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Check host and API key."
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception("Unexpected Ollama error")
        raise HTTPException(
            status_code=502,
            detail="AI answer generation failed. Check Render logs."
        )


# Health check
@app.get("/")
def home():
    return {
        "status": "running",
        "message": "Document RAG API is working"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "pinecone_configured": bool(
            os.getenv("PINECONE_API_KEY")
        ),
        "ollama_configured": bool(
            os.getenv("OLLAMA_API_KEY")
            and os.getenv("OLLAMA_MODEL")
        )
    }


# Upload document
@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):

    filename = file.filename or ""

    if not filename.strip():
        raise HTTPException(
            status_code=400,
            detail="Please select a document."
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
            get_namespace(),
            filename,
            content
        )

        return {
            "success": True,
            "message": "Document uploaded and indexed successfully.",
            "filename": filename,
            "chunks": count
        }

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
            detail="Pinecone indexing failed."
        )

    finally:
        await file.close()


# Ask questions about uploaded documents
@app.post("/api/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    try:
        index = get_index()

        chunks = rag.retrieve_document_chunks(
            index,
            question,
            get_namespace()
        )

        if not chunks:
            return {
                "answer": "No relevant information found in your uploaded documents.",
                "sources": []
            }

        answer = generate_answer(question, chunks)

        return {
            "success": True,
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

    except HTTPException:
        raise

    except PineconeError:
        logger.exception("Pinecone document search failed")
        raise HTTPException(
            status_code=502,
            detail="Pinecone search failed."
        )

    except Exception:
        logger.exception("Question processing failed")
        raise HTTPException(
            status_code=500,
            detail="Question processing failed. Check Render logs."
        )


# Search existing FAQ collection
@app.post("/api/faq")
def search_faq(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Please enter a question."
        )

    try:
        chunks = rag.search_faqs(
            get_index(),
            question
        )

        if not chunks:
            return {
                "answer": "No matching FAQ records found.",
                "sources": []
            }

        answer = generate_answer(question, chunks)

        return {
            "success": True,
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

    except HTTPException:
        raise

    except PineconeError:
        logger.exception("Pinecone FAQ search failed")
        raise HTTPException(
            status_code=502,
            detail="Pinecone FAQ search failed."
        )

    except Exception:
        logger.exception("FAQ processing failed")
        raise HTTPException(
            status_code=500,
            detail="FAQ processing failed. Check Render logs."
        )