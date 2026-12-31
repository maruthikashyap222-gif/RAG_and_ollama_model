import os
from collections import Counter

import ollama
import streamlit as st
from dotenv import load_dotenv
from pinecone import PineconeError

import rag

load_dotenv()

st.set_page_config(
    page_title="Document RAG chatbot",
    page_icon=":material/menu_book:",
    layout="centered",
)

st.title("Document RAG chatbot")
st.write(
    "Upload documents, then ask questions answered from their contents. "
    "You can also search the existing FAQ collection."
)

api_key = os.getenv("PINECONE_API_KEY")
if not api_key:
    st.error(
        "PINECONE_API_KEY is missing. Add it to your local .env file to connect "
        "to Pinecone."
    )
    st.stop()

index_name = os.getenv("PINECONE_INDEX_NAME", "faq-embeddings")
document_namespace = os.getenv("PINECONE_DOCUMENT_NAMESPACE", "documents")
ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2:latest")

@st.cache_resource
def get_pinecone_index(key: str, name: str):
    return rag.connect_pinecone(key, name)


@st.cache_resource
def get_ollama_client(host: str):
    return ollama.Client(host=host)


try:
    index = get_pinecone_index(api_key, index_name)
except PineconeError as exc:
    st.error(f"Could not connect to Pinecone index '{index_name}': {exc}")
    st.stop()

ollama_client = get_ollama_client(ollama_host)

mode = st.segmented_control(
    "Chat mode",
    ["Document chatbot", "FAQ search"],
    default="Document chatbot",
    key="chat_mode",
)


def render_sources(sources):
    if not sources:
        return
    with st.expander("Sources used"):
        for source in sources:
            st.markdown(
                f"**{source['source_name']} · chunk {source['chunk_index']}**"
            )
            st.write(source["text"])


def answer_from_chunks(question, chunks, history=()):
    response = ollama_client.chat(
        model=ollama_model,
        messages=rag.build_rag_messages(question, chunks, history),
    )
    return response.message.content.strip()


if mode == "FAQ search":
    st.subheader("Search existing FAQs")
    faq_question = st.text_input("Enter your FAQ question", key="faq_question")
    if st.button("Search FAQs", key="search_faq"):
        if not faq_question.strip():
            st.warning("Enter a question before searching.")
        else:
            try:
                with st.spinner("Searching the FAQ collection..."):
                    faq_chunks = rag.search_faqs(index, faq_question.strip())
                if not faq_chunks:
                    st.warning("No matching FAQ records were found.")
                else:
                    with st.spinner(f"Generating an answer with {ollama_model}..."):
                        answer = answer_from_chunks(faq_question.strip(), faq_chunks)
                    if answer:
                        st.subheader("Answer")
                        st.write(answer)
                    else:
                        st.error("Ollama returned an empty answer.")
                    render_sources(
                        [
                            {
                                "source_name": chunk.source_name,
                                "chunk_index": chunk.chunk_index,
                                "text": chunk.text,
                            }
                            for chunk in faq_chunks
                        ]
                    )
            except PineconeError as exc:
                st.error(f"Pinecone FAQ search failed: {exc}")
            except (ConnectionError, ollama.RequestError, ollama.ResponseError) as exc:
                st.error(
                    f"Could not get an answer from Ollama: {exc}. Check that "
                    f"Ollama is running and '{ollama_model}' is installed."
                )
else:
    st.sidebar.subheader("Add documents")
    st.sidebar.write(
        f"Files are stored in Pinecone index **{index_name}**, namespace "
        f"**{document_namespace}**. Re-uploading a file with the same name replaces "
        "its chunks."
    )
    with st.sidebar.form("document_upload_form"):
        uploaded_files = st.file_uploader(
            "Choose PDF, CSV, TXT, or DOCX files",
            type=["pdf", "csv", "txt", "docx"],
            accept_multiple_files=True,
            max_upload_size=20,
            help="Files are limited to 20 MB each.",
        )
        submit_upload = st.form_submit_button("Index documents")

    if submit_upload:
        if not uploaded_files:
            st.sidebar.warning("Choose at least one document.")
        else:
            name_counts = Counter(
                file.name.replace("\\", "/").rsplit("/", 1)[-1].casefold()
                for file in uploaded_files
            )
            for file in uploaded_files:
                normalized_name = (
                    file.name.replace("\\", "/").rsplit("/", 1)[-1].casefold()
                )
                if name_counts[normalized_name] > 1:
                    st.sidebar.error(
                        f"Skipped {file.name}: select only one upload per filename."
                    )
                    continue
                try:
                    with st.sidebar.spinner(f"Indexing {file.name}..."):
                        count = rag.index_document(
                            index,
                            document_namespace,
                            file.name,
                            file.getvalue(),
                        )
                    st.sidebar.success(f"Indexed {count} chunks from {file.name}.")
                except rag.DocumentProcessingError as exc:
                    st.sidebar.error(str(exc))
                except rag.DocumentIndexingError as exc:
                    st.sidebar.error(str(exc))
                except PineconeError as exc:
                    st.sidebar.error(f"Pinecone could not index {file.name}: {exc}")

    st.subheader("Chat with your documents")
    st.caption(
        "Answers use retrieved passages from the documents indexed in Pinecone. "
        "CSV rows are indexed with their column names. "
        "Scanned PDFs without selectable text are not supported."
    )
    st.session_state.setdefault("messages", [])

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            render_sources(message.get("sources", []))

    question = st.chat_input("Ask a question about your documents")
    if question and question.strip():
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Finding relevant document passages..."):
                    chunks = rag.retrieve_document_chunks(
                        index,
                        question.strip(),
                        document_namespace,
                    )
                if not chunks:
                    answer = (
                        "I couldn't find relevant passages in the indexed documents. "
                        "Upload and index a document, or ask a question covered by "
                        "the documents."
                    )
                    sources = []
                else:
                    with st.spinner(f"Generating an answer with {ollama_model}..."):
                        answer = answer_from_chunks(
                            question.strip(),
                            chunks,
                            history[-6:],
                        )
                    sources = [
                        {
                            "source_name": chunk.source_name,
                            "chunk_index": chunk.chunk_index,
                            "text": chunk.text,
                        }
                        for chunk in chunks
                    ]
                    if not answer:
                        st.error("Ollama returned an empty answer.")

                if answer:
                    st.markdown(answer)
                    render_sources(sources)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        }
                    )
            except PineconeError as exc:
                st.error(f"Pinecone document search failed: {exc}")
            except (ConnectionError, ollama.RequestError, ollama.ResponseError) as exc:
                st.error(
                    f"Could not get an answer from Ollama: {exc}. Check that "
                    f"Ollama is running and '{ollama_model}' is installed."
                )
