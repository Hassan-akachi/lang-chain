"""
One place that decides which AI models the projects use.

Every script asks this file for a chat model, an embedding model, a transcriber
or a voice, and names a provider:

    "ollama"  open source, runs on this computer, free   (default)
    "gemini"  Google API, needs GEMINI_API_KEY
    "openai"  OpenAI API, needs OPENAI_API_KEY and paid credits

To change a default model, set the matching variable in .env, for example:
    OLLAMA_CHAT_MODEL=llama3.2
"""

import os
import re
import tempfile
import urllib.request
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

PROVIDERS = ["ollama", "gemini", "openai"]

CHAT_MODELS = {
    "ollama": os.getenv("OLLAMA_CHAT_MODEL", "granite4.1:3b"),
    "gemini": os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite"),
    "openai": os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
}

EMBEDDING_MODELS = {
    "ollama": os.getenv("OLLAMA_EMBED_MODEL", "qwen3-embedding:0.6b"),
    "gemini": os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001"),
    "openai": os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
}

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")


def _require_key(name: str) -> str:
    key = (os.getenv(name) or "").strip()
    if not key:
        raise ValueError(f"{name} is missing from the .env file")
    return key


def elevenlabs_key() -> str | None:
    """The .env file spells this ELVEN_LAB, so accept that name as well."""
    return os.getenv("ELEVEN_LABS_API_KEY") or os.getenv("ELVEN_LAB")


def choose_provider(title: str, models: dict) -> str:
    """Ask the user for a provider. Pressing Enter picks the open source one."""
    labels = {
        "ollama": "open source, runs on this computer",
        "gemini": "Google API",
        "openai": "OpenAI API, needs credits",
    }
    print(f"\n{title}:")
    for number, provider in enumerate(PROVIDERS, 1):
        print(f"{number}. {models[provider]} ({labels[provider]})")
    while True:
        answer = input(f"Choose 1-{len(PROVIDERS)} [1]: ").strip() or "1"
        if answer in [str(n) for n in range(1, len(PROVIDERS) + 1)]:
            return PROVIDERS[int(answer) - 1]
        print("Please type one of the numbers above.")


def get_llm(provider: str = "ollama", model: str | None = None):
    """Return a LangChain chat model. All providers share the same interface."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}. Use one of {PROVIDERS}")
    model = model or CHAT_MODELS[provider]

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=OLLAMA_URL,
            temperature=0,
            # Ollama's default window is small and silently drops older text.
            num_ctx=8192,
            # Skip the hidden "thinking" step, which is slow on a CPU.
            reasoning=False,
        )
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model, google_api_key=_require_key("GEMINI_API_KEY")
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model, temperature=0, api_key=_require_key("OPENAI_API_KEY")
    )


def get_embeddings(provider: str = "ollama", model: str | None = None):
    """Return a LangChain embedding model."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider: {provider}. Use one of {PROVIDERS}")
    model = model or EMBEDDING_MODELS[provider]

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=model, base_url=OLLAMA_URL)
    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        return GoogleGenerativeAIEmbeddings(
            model=model, google_api_key=_require_key("GEMINI_API_KEY")
        )

    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=model, api_key=_require_key("OPENAI_API_KEY"))


def collection_name(prefix: str, provider: str) -> str:
    """
    Name a Chroma collection after its embedding model.

    Vectors from different embedding models have different sizes and meanings,
    so they must never share a collection.
    """
    safe = re.sub(r"[^a-zA-Z0-9]+", "-", EMBEDDING_MODELS[provider]).strip("-")
    return f"{prefix}-{provider}-{safe}"[:63].strip("-")


# ---------------------------------------------------------------- speech to text


@lru_cache(maxsize=1)
def _whisper():
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    # int8 keeps the model small and fast on a CPU
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    return BatchedInferencePipeline(model)


def transcribe(audio_path: str) -> str:
    """Turn an audio file into text with the open source Whisper model."""
    # Silence is skipped, and speech is processed 4 pieces at a time
    segments, _ = _whisper().transcribe(audio_path, batch_size=4)
    return " ".join(segment.text.strip() for segment in segments)


# ---------------------------------------------------------------- text to speech

KOKORO_VOICES = {
    "Heart (US, female)": "af_heart",
    "Bella (US, female)": "af_bella",
    "Michael (US, male)": "am_michael",
    "Emma (UK, female)": "bf_emma",
    "George (UK, male)": "bm_george",
}

_KOKORO_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"
)
_KOKORO_DIR = Path.home() / ".cache" / "kokoro-onnx"


def _kokoro_file(name: str) -> str:
    path = _KOKORO_DIR / name
    if not path.exists():
        _KOKORO_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {name} (first run only)...")
        partial = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(_KOKORO_URL + name, partial)
        partial.rename(path)
    return str(path)


@lru_cache(maxsize=1)
def _kokoro():
    from kokoro_onnx import Kokoro

    # The full model is faster on this CPU than the smaller int8 one
    return Kokoro(_kokoro_file("kokoro-v1.0.onnx"), _kokoro_file("voices-v1.0.bin"))


def speak(text: str, voice: str = "af_heart") -> str:
    """Turn text into a .wav file with the open source Kokoro model."""
    import soundfile as sf

    language = "en-gb" if voice.startswith("b") else "en-us"
    samples, sample_rate = _kokoro().create(text, voice=voice, speed=1.0, lang=language)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as audio:
        sf.write(audio.name, samples, sample_rate)
        return audio.name
