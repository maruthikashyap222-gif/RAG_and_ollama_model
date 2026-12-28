# Document RAG chatbot

A beginner-friendly document question-answering app built with Streamlit, Pinecone, and Ollama. Upload PDF, TXT, or DOCX files, index their text in Pinecone, and chat with an Ollama model using retrieved passages as grounded context.

## What RAG means

RAG stands for **Retrieval-Augmented Generation**:

1. **Extract** readable text from an uploaded file.
2. **Chunk** long text into smaller, overlapping passages.
3. **Index** each passage in Pinecone. The configured Pinecone index embeds its `chunk_text` field.
4. **Retrieve** the passages most related to a question.
5. **Generate** an answer with Ollama using those passages.
6. **Show sources** so you can check which document chunks informed the answer.

Pinecone performs retrieval and embedding for its configured text field. Ollama generates the answer; it is not used to embed documents.

## Project requirements

- Python 3.10 or newer
- A Pinecone API key and an existing compatible Pinecone document index
- Ollama installed and running locally (or a reachable Ollama server)
- An Ollama chat model, such as `llama3.2`

The app defaults to the existing index name `faq-embeddings`. It uses namespace `documents` for uploaded files and leaves existing FAQ records in namespace `faq`.

The index must support the Pinecone **documents API** and have a searchable, integrated-embedding string field named `chunk_text`. The existing FAQ search uses `EmbedQuery(field="chunk_text", ...)`, and the repository's recorded Pinecone error confirms this index uses the documents API rather than vector upsert. Do not recreate the index to fix a configuration mismatch; check its schema and configure an appropriate index before uploading.

## 1. Open the project and activate its environment

In PowerShell:

```powershell
cd D:\project\Embeddings_mini_project
.\.venv\Scripts\Activate.ps1
python --version
```

Use the project's `.venv` interpreter in VS Code when prompted to select Python.

## 2. Install Python dependencies

```powershell
python -m pip install -r requirements.txt
```

`pypdf` extracts text from PDFs and `python-docx` extracts paragraphs and tables from DOCX files. Scanned/image-only PDFs need OCR and are not supported by this starter app.

## 3. Install and start Ollama

Install Ollama from [ollama.com](https://ollama.com/), then download the default model:

```powershell
ollama pull llama3.2
```

Ollama must be running when you ask a question. On Windows it generally runs as a background service after installation. If it is not running, start it using Ollama's Windows instructions. To check the local API, open `http://localhost:11434` in a browser.

## 4. Configure Pinecone and Ollama

Create or edit a local `.env` file in the project root:

```text
PINECONE_API_KEY=your-pinecone-api-key
PINECONE_INDEX_NAME=faq-embeddings
PINECONE_DOCUMENT_NAMESPACE=documents
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

Replace the API key placeholder with your real Pinecone key. Keep it private. The project `.gitignore` excludes `.env`; do not commit credentials or paste them into source code.

The index name and document namespace can be changed through environment variables. The FAQ search mode continues to use the `faq` namespace.

## 5. Start the Streamlit app

From the activated environment and project directory:

```powershell
streamlit run app.py
```

Streamlit opens the app in a browser. Use **Document chatbot** mode to upload documents, or **FAQ search** mode to search the existing FAQ collection.

## 6. Upload documents and ask a question

1. In the sidebar, choose one or more PDF, TXT, or DOCX files.
2. Select **Index documents** and wait for each success/error message.
3. Ask a question in the chat input.
4. Read the answer and expand **Sources used** to inspect the retrieved passages.

Uploads are limited to 20 MB per file. Re-uploading a file with the same name replaces its previous chunks in the configured document namespace. If several files with the same name are selected together, they are skipped to avoid ambiguity. Pinecone processes writes asynchronously, so a newly indexed document may take a short time to appear in search results.

## Configuration and data handling

- PDF, TXT, and DOCX contents are extracted in the app process.
- Extracted chunks and source metadata are sent to the configured Pinecone index. Pinecone handles embeddings for the index's `chunk_text` field.
- Questions and retrieved document context are sent to the configured Ollama server for answer generation.
- Chat history is held in Streamlit session state and is temporary; it is not saved to a database.
- The app tells Ollama to treat document contents as reference material, answer from retrieved context, and cite source filename/chunk labels. Generated answers can still be wrong; inspect the displayed source passages.

## FAQ upload utility

The existing FAQ CSV is still separate from document uploads. To upload those FAQ records to the `faq` namespace:

```powershell
python upload_to_pinecone.py
```

The FAQ uploader uses Pinecone's documents API and requires the configured index to have a compatible `chunk_text` document field. Pinecone creates the integrated embeddings when the text documents are upserted; the uploader does not use the local `faq_embeddings.npy` file or write vectors through the vector API.

## Tests

Run the local tests without Pinecone credentials or a running Ollama service:

```powershell
python -m unittest discover -s tests -v
```

## Troubleshooting

| Message or symptom | What to check |
| --- | --- |
| `PINECONE_API_KEY is missing` | Add the key to the root `.env` file and restart Streamlit. |
| Pinecone reports a missing/invalid field or document schema | Confirm the selected index uses the documents API and its integrated searchable text field is `chunk_text`. Do not recreate an index without checking its existing data and schema. |
| Pinecone upsert fails | Confirm the API key, index, namespace permissions, and index schema. The app keeps old chunks if a replacement upload is only partially accepted. |
| Ollama connection error | Start Ollama and verify `OLLAMA_HOST` is reachable. |
| Ollama says model not found | Run `ollama pull llama3.2`, or set `OLLAMA_MODEL` to a model already installed. |
| No text found in a PDF | It may be scanned or image-only. OCR is not included. |
| The chatbot says no passages were found | Confirm the upload succeeded, check the configured namespace, and wait briefly for Pinecone indexing. |
| Answers are inaccurate | Inspect **Sources used**. Improve the source document or ask a more specific question; RAG does not guarantee correctness. |
