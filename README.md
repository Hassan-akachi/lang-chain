# LangChain AI Apps

Three small AI apps built with Python and LangChain:

- **News summarizer:** paste an article link and get a summary.
- **YouTube summarizer:** paste a video link, get a summary, then ask questions about the video.
- **Voice assistant:** upload your documents, ask a question out loud and hear the answer.

Every app lets you choose the AI model: **open source** (free, runs on your computer), **Gemini** or **OpenAI**.

## How it works

![Steps each app follows, from input to result](images/how-it-works.png)

The voice assistant answering a question from an uploaded document:

![Voice assistant screenshot](images/voice-assistant.png)

## Setup

You need Python 3.11 to 3.13, [Ollama](https://ollama.com), [ffmpeg](https://ffmpeg.org) and [Node.js](https://nodejs.org). ffmpeg and Node.js are only for the YouTube app.

**1. Install the libraries**

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Download the open source models**

```bash
ollama pull granite4.1:3b
ollama pull qwen3-embedding:0.6b
```

The speech models download by themselves the first time you use them.

**3. Add API keys (optional)**

Create a file named `.env` with only the keys you want to use:

```
GEMINI_API_KEY=your-key
OPENAI_API_KEY=your-key
ELEVEN_LABS_API_KEY=your-key
```

## How to use

| App | Command | Then |
|---|---|---|
| News | `python news_summarizer.py` | Pick a model and paste an article link |
| YouTube | `python yt_vid_summarizer.py` | Pick the models, paste a video link and ask questions. Type `quit` to stop |
| Voice | `streamlit run voice_assis.py` | Upload a PDF, TXT or MD file, open **Voice Assistant**, then record or type a question |

In the first two apps, press Enter at a model question to use the open source one.

## Methodology

**Summarizing (map-reduce).** Short text goes to the model in one request. Long text is split into parts, each part is summarized, and the summaries are merged into one.

**Answering questions (RAG).** RAG means the model looks things up before it answers:

1. Split the document or transcript into small chunks.
2. Turn each chunk into numbers that capture its meaning (an *embedding*) and store them in Chroma.
3. Find the chunks closest in meaning to the question.
4. Ask the model to answer from those chunks only, and to say when it doesn't know.

Follow-up questions such as "who leads it?" are first rewritten to make sense on their own.

**Choosing models.** The open source models are small enough to run without a graphics card.

| Job | Open source | Other options |
|---|---|---|
| Chat | Granite 4.1 3B | Gemini, OpenAI |
| Embeddings | Qwen3 Embedding 0.6B | Gemini, OpenAI |
| Speech to text | Whisper small | |
| Text to speech | Kokoro | ElevenLabs |

## Project files

| File | Purpose |
|---|---|
| `news_summarizer.py`, `yt_vid_summarizer.py`, `voice_assis.py` | The three apps |
| `model_config.py` | Chooses and loads the models |
| `text_summary.py` | Summarizes text of any length |
| `rag_chat.py` | Answers questions from stored text |

## Good to know

- Open source models are slower on a laptop. A 5-minute video took about 5 minutes, against under 1 minute with Gemini.
- Small models can miss details, so check important answers.
