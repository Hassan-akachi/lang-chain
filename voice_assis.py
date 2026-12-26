"""
Ask questions about your own documents by voice.

    streamlit run voice_assis.py
"""

import hashlib
import os
import tempfile
from typing import List

import streamlit as st
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from model_config import (
    CHAT_MODELS,
    EMBEDDING_MODELS,
    KOKORO_VOICES,
    PROVIDERS,
    collection_name,
    elevenlabs_key,
    get_embeddings,
    get_llm,
    speak,
    transcribe,
)
from rag_chat import RAGChat

KNOWLEDGE_BASE_DIR = "knowledge_base"


class DocumentProcessor:
    def __init__(self, embedding_type: str = "ollama"):
        self.embedding_type = embedding_type
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, separators=["\n\n", "\n", ". ", " ", ""]
        )

    def load_document(self, path: str, name: str) -> List[Document]:
        """Load one .pdf, .txt or .md file"""
        if name.lower().endswith(".pdf"):
            texts = [page.extract_text() for page in PdfReader(path).pages]
        else:
            with open(path, encoding="utf-8") as f:
                texts = [f.read()]
        return [
            Document(page_content=text, metadata={"source": name, "page": number})
            for number, text in enumerate(texts, 1)
            if text.strip()
        ]

    def process_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks"""
        return self.text_splitter.split_documents(documents)

    def open_vector_store(self) -> Chroma:
        """Open the saved knowledge base, creating it if needed"""
        return Chroma(
            collection_name=collection_name("documents", self.embedding_type),
            embedding_function=get_embeddings(self.embedding_type),
            persist_directory=KNOWLEDGE_BASE_DIR,
        )

    def add_documents(self, chunks: List[Document]) -> Chroma:
        """Add chunks. Uploading the same file twice does not duplicate it."""
        by_id = {
            hashlib.sha256(
                (chunk.metadata["source"] + chunk.page_content).encode()
            ).hexdigest(): chunk
            for chunk in chunks
        }
        vector_store = self.open_vector_store()
        vector_store.add_documents(list(by_id.values()), ids=list(by_id))
        return vector_store


def elevenlabs_speak(text: str, voice_id: str) -> str:
    """Text to speech with the paid ElevenLabs API. Returns an mp3 path."""
    from elevenlabs.client import ElevenLabs

    audio = ElevenLabs(api_key=elevenlabs_key()).text_to_speech.convert(
        text=text, voice_id=voice_id, model_id="eleven_multilingual_v2"
    )
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as temp_audio:
        temp_audio.write(b"".join(audio))
        return temp_audio.name


@st.cache_data(ttl=3600)
def elevenlabs_voices() -> dict:
    """Voices available to this ElevenLabs account, as {name: id}"""
    from elevenlabs.client import ElevenLabs

    voices = ElevenLabs(api_key=elevenlabs_key()).voices.get_all().voices
    return {voice.name: voice.voice_id for voice in voices}


def setup_knowledge_base(embedding_type: str):
    st.title("Knowledge Base Setup")

    uploaded_files = st.file_uploader(
        "Upload your documents", accept_multiple_files=True, type=["pdf", "txt", "md"]
    )

    if uploaded_files and st.button("Process Documents"):
        with st.spinner("Processing documents..."):
            processor = DocumentProcessor(embedding_type)
            documents = []
            with tempfile.TemporaryDirectory() as temp_dir:
                for number, file in enumerate(uploaded_files):
                    suffix = os.path.splitext(file.name)[1]
                    path = os.path.join(temp_dir, f"{number}{suffix}")
                    with open(path, "wb") as f:
                        f.write(file.getbuffer())
                    try:
                        documents.extend(processor.load_document(path, file.name))
                    except Exception as e:
                        st.error(f"Could not read {file.name}: {e}")

            chunks = processor.process_documents(documents)
            if not chunks:
                st.error("No text was found in those documents.")
                return
            try:
                processor.add_documents(chunks)
                st.success(f"Processed {len(chunks)} document chunks!")
            except Exception as e:
                st.error(f"Error processing documents: {e}")


def voice_assistant(llm_type: str, embedding_type: str):
    st.title("Voice Assistant RAG System")

    vector_store = DocumentProcessor(embedding_type).open_vector_store()
    if not vector_store.get(limit=1)["ids"]:
        st.error("Please setup knowledge base first!")
        return

    # Keep one assistant per model choice, so it remembers the conversation.
    models = (llm_type, embedding_type)
    if st.session_state.get("assistant_models") != models:
        st.session_state.assistant = RAGChat(get_llm(llm_type), vector_store)
        st.session_state.assistant_models = models
        st.session_state.chat_history = []

    engines = ["Kokoro (open source, local)"]
    if elevenlabs_key():
        engines.append("ElevenLabs (paid API)")
    engine = st.sidebar.selectbox("Voice engine", engines)
    use_kokoro = engine == engines[0]
    try:
        voices = KOKORO_VOICES if use_kokoro else elevenlabs_voices()
    except Exception as e:
        st.error(f"Error loading voices: {e}")
        return
    voice = voices[st.sidebar.selectbox("Select Voice", list(voices))]

    # The browser records the audio, so no system audio library is needed.
    # The form clears both boxes after each question.
    with st.form("question", clear_on_submit=True):
        recording = st.audio_input("Record your question")
        typed = st.text_input("Or type it")
        asked = st.form_submit_button("Ask")

    if asked:
        query = typed.strip()
        if not query and recording:
            with st.spinner("Transcribing..."):
                with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
                    audio.write(recording.getbuffer())
                    audio.flush()
                    query = transcribe(audio.name)
        if not query:
            st.error("Please record or type a question first!")
            return
        st.write("You said:", query)

        with st.spinner("Generating response..."):
            try:
                response = st.session_state.assistant.ask(query)
            except Exception as e:
                st.error(f"Error generating response: {e}")
                return
        st.write("Response:", response)
        st.session_state.chat_history.append((query, response))

        with st.spinner("Converting to speech..."):
            try:
                make_audio = speak if use_kokoro else elevenlabs_speak
                audio_file = make_audio(response, voice)
                with open(audio_file, "rb") as f:
                    st.audio(f.read(), format="audio/wav" if use_kokoro else "audio/mpeg")
                os.unlink(audio_file)
            except Exception as e:
                st.error(f"Failed to generate voice response: {e}")

    if st.session_state.chat_history:
        st.subheader("Chat History")
        for q, a in st.session_state.chat_history:
            st.write("Q:", q)
            st.write("A:", a)
            st.write("---")


def main():
    st.set_page_config(page_title="Voice RAG Assistant", layout="wide")

    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Setup Knowledge Base", "Voice Assistant"])

    st.sidebar.title("Models")
    llm_type = st.sidebar.selectbox(
        "Chat model", PROVIDERS, format_func=lambda p: f"{p}: {CHAT_MODELS[p]}"
    )
    embedding_type = st.sidebar.selectbox(
        "Embedding model", PROVIDERS, format_func=lambda p: f"{p}: {EMBEDDING_MODELS[p]}"
    )

    if page == "Setup Knowledge Base":
        setup_knowledge_base(embedding_type)
    else:
        voice_assistant(llm_type, embedding_type)


if __name__ == "__main__":
    main()
