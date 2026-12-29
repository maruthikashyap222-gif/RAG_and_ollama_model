import os

import ollama
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pinecone import PineconeError

import rag

load_dotenv()

app = FastAPI(title="FAQ Document RAG API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your Netlify URL before production
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = os.getenv("PINECONE_API_KEY")
index_name = os.getenv("PINECONE_INDEX_NAME", "faq-embeddings")
namespace = os.getenv("PINECONE_DOCUMENT_NAMESPACE", "documents")
ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2")

if not api_key:
    raise RuntimeError("PINECONE_API_KEY is missing.")

index = rag.connect_pinecone(api_key, index_name)
ollama_client = ollama.Client(host=ollama_host)


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "RAG API is running"}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        count = rag.index_document(
            index, namespace, file.filename, content
        )
        return {
            "message": "Document indexed successfully",
            "filename": file.filename,
            "chunks": count,
        }
    except rag.DocumentProcessingError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except rag.DocumentIndexingError as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    except PineconeError:
        raise HTTPException(status_code=502, detail="Pinecone indexing failed.")


@app.post("/api/ask")
def ask_question(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")

    try:
        chunks = rag.retrieve_document_chunks(index, question, namespace)

        if not chunks:
            return {"answer": "No relevant document passages found.", "sources": []}

        response = ollama_client.chat(
            model=ollama_model,
            messages=rag.build_rag_messages(question, chunks),
        )

        return {
            "answer": response.message.content.strip(),
            "sources": [
                {
                    "source_name": chunk.source_name,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                }
                for chunk in chunks
            ],
        }
    except (ConnectionError, ollama.RequestError, ollama.ResponseError):
        raise HTTPException(
            status_code=503,
            detail="Could not connect to the Ollama service.",
        )
    except PineconeError:
        raise HTTPException(status_code=502, detail="Pinecone search failed.")


@app.post("/api/faq")
def search_faq(request: QuestionRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400, detail="Enter a question.")

    try:
        chunks = rag.search_faqs(index, question)

        if not chunks:
            return {"answer": "No matching FAQ records found.", "sources": []}

        response = ollama_client.chat(
            model=ollama_model,
            messages=rag.build_rag_messages(question, chunks),
        )

        return {
            "answer": response.message.content.strip(),
            "sources": [
                {
                    "source_name": chunk.source_name,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                }
                for chunk in chunks
            ],
        }
    except (ConnectionError, ollama.RequestError, ollama.ResponseError):
        raise HTTPException(status_code=503, detail="Ollama connection failed.")
    except PineconeError:
        raise HTTPException(status_code=502, detail="Pinecone search failed.")