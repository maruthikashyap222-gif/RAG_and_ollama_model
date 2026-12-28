import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone

load_dotenv()

BASE_PATH = Path(__file__).resolve().parent
CSV_PATH = BASE_PATH / "faq.csv"
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "faq-embeddings")

api_key = os.getenv("PINECONE_API_KEY")
if not api_key:
    raise ValueError("PINECONE_API_KEY is not set in the environment or .env file.")

faq_rows = pd.read_csv(CSV_PATH)

pc = Pinecone(api_key=api_key)
index = pc.Index(INDEX_NAME)
documents = [
    {
        "_id": str(row_index),
        "chunk_text": (
            f"Question: {row['question']} Answer: {row['answer']}"
        ),
        "title": str(row["question"]),
    }
    for row_index, row in faq_rows.iterrows()
]

response = index.documents.upsert(namespace="faq", documents=documents)
print(f"Uploaded {response.upserted_count} FAQ records to namespace 'faq'.")
