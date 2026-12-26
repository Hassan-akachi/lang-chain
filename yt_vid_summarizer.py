"""
Summarize a YouTube video, then answer questions about it.

    python yt_vid_summarizer.py

Needs ffmpeg:
    Ubuntu   sudo apt install ffmpeg
    MacOS    brew install ffmpeg
    Windows  https://www.hostinger.com/tutorials/how-to-install-ffmpeg
"""

import os
from typing import Dict, List, Optional

import yt_dlp
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from model_config import (
    CHAT_MODELS,
    EMBEDDING_MODELS,
    choose_provider,
    collection_name,
    get_embeddings,
    get_llm,
    transcribe,
)
from rag_chat import RAGChat
from text_summary import summarize_text


class YoutubeVideoSummarizer:
    def __init__(
        self,
        llm_type: str = "ollama",
        llm_model_name: Optional[str] = None,
        embedding_type: str = "ollama",
    ):
        """Initialize with different LLM and embedding options"""
        self.llm_type = llm_type
        self.llm_model_name = llm_model_name or CHAT_MODELS[llm_type]
        self.embedding_type = embedding_type
        self.llm = get_llm(llm_type, llm_model_name)
        self.embeddings = get_embeddings(embedding_type)

    def get_model_info(self) -> Dict:
        """Return current model configuration"""
        return {
            "llm_type": self.llm_type,
            "llm_model": self.llm_model_name,
            "embedding_type": self.embedding_type,
            "embedding_model": EMBEDDING_MODELS[self.embedding_type],
        }

    def download_video(self, url: str) -> tuple[str, str]:
        """Download a video's audio track as mp3"""
        print("Downloading video...")
        ydl_opts = {
            "format": "bestaudio/best",
            "noplaylist": True,
            # YouTube needs a JavaScript engine; use whichever is installed
            "js_runtimes": {"deno": {}, "node": {}},
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "mp3",
                    "preferredquality": "192",
                }
            ],
            "outtmpl": "downloads/%(id)s.%(ext)s",
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            # The download can be .webm, .m4a and so on; ffmpeg makes it .mp3.
            audio_path = os.path.splitext(ydl.prepare_filename(info))[0] + ".mp3"
            return audio_path, info.get("title", "Unknown Title")

    def transcribe_audio(self, audio_path: str) -> str:
        """Transcribe audio using Whisper"""
        print("Transcribing audio...")
        return transcribe(audio_path)

    def create_documents(self, text: str, video_title: str) -> List[Document]:
        """Split text into chunks and create Document objects"""
        print("Creating documents...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=100, separators=["\n\n", "\n", ". ", " ", ""]
        )
        return [
            Document(page_content=chunk, metadata={"source": video_title})
            for chunk in text_splitter.split_text(text)
        ]

    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """Create an in-memory vector store from documents"""
        print(f"Creating vector store using {self.embedding_type} embeddings...")
        return Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            collection_name=collection_name("youtube", self.embedding_type),
        )

    def generate_summary(self, transcript: str) -> str:
        """Summarize the transcript"""
        print("Generating summary...")
        return summarize_text(
            self.llm,
            transcript,
            map_prompt='Write a concise summary of the following transcript section:\n"{text}"\n\nCONCISE SUMMARY:',
            combine_prompt="""Write a detailed summary of the following video transcript:
"{text}"

Include:
- Main topics and key points
- Important details and examples
- Any conclusions or call to action

DETAILED SUMMARY:""",
        )

    def process_video(self, url: str) -> Optional[Dict]:
        """Process video and return its summary and a Q&A chat"""
        audio_path = None
        try:
            os.makedirs("downloads", exist_ok=True)
            audio_path, video_title = self.download_video(url)
            transcript = self.transcribe_audio(audio_path)
            summary = self.generate_summary(transcript)
            documents = self.create_documents(transcript, video_title)
            qa_chat = RAGChat(self.llm, self.create_vector_store(documents))
            return {
                "summary": summary,
                "qa_chat": qa_chat,
                "title": video_title,
                "full_transcript": transcript,
            }
        except Exception as e:
            print(f"Error processing video: {e}")
            return None
        finally:
            if audio_path and os.path.exists(audio_path):
                os.remove(audio_path)


def main():
    # Videos for testing:
    #   https://www.youtube.com/watch?v=v48gJFQvE1Y
    #   https://www.youtube.com/watch?v=XwZkNaTYBQI
    # Ask which models to use
    llm_type = choose_provider("Available LLM models", CHAT_MODELS)
    embedding_type = choose_provider("Available embeddings", EMBEDDING_MODELS)

    try:
        summarizer = YoutubeVideoSummarizer(
            llm_type=llm_type, embedding_type=embedding_type
        )
        model_info = summarizer.get_model_info()
        print("\nCurrent Configuration:")
        print(f"LLM: {model_info['llm_type']} ({model_info['llm_model']})")
        print(
            f"Embeddings: {model_info['embedding_type']} ({model_info['embedding_model']})"
        )

        url = input("\nEnter YouTube URL: ").strip()
        print("\nProcessing video...")
        result = summarizer.process_video(url)

        if result:
            print(f"\nVideo Title: {result['title']}")
            print("\nSummary:")
            print(result["summary"])

            print("\nYou can now ask questions about the video (type 'quit' to exit)")
            # Keep answering until the user types 'quit'
            while True:
                query = input("\nYour question: ").strip()
                if query.lower() == "quit":
                    break
                if query:
                    print("\nAnswer:", result["qa_chat"].ask(query))

            if input("\nWant to see the full transcript? (y/n): ").lower() == "y":
                print("\nFull Transcript:")
                print(result["full_transcript"])

    except Exception as e:
        print(f"Error: {e}")
        print("Make sure required models and APIs are properly configured.")


if __name__ == "__main__":
    main()
