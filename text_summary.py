"""Map-reduce summarizing, shared by the news and YouTube projects."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# About 3,000 tokens of English, which leaves room in an 8,192 token window
# for the instructions and the answer.
MAX_CHARS = 12_000


def summarize_text(llm, text: str, map_prompt: str, combine_prompt: str) -> str:
    """
    Summarize text of any length. Both prompts must contain {text}.

    Short text goes to the model once. Long text is split, each part is
    summarized (map), and the summaries are merged into one (reduce).
    """
    if not text.strip():
        raise ValueError("There is no text to summarize")

    map_chain = ChatPromptTemplate.from_template(map_prompt) | llm | StrOutputParser()
    combine_chain = (
        ChatPromptTemplate.from_template(combine_prompt) | llm | StrOutputParser()
    )
    splitter = RecursiveCharacterTextSplitter(chunk_size=MAX_CHARS, chunk_overlap=400)

    # Repeat the map step while the merged summaries are still too long.
    while len(text) > MAX_CHARS:
        parts = splitter.split_text(text)
        print(f"Summarizing {len(parts)} parts...")
        shorter = "\n\n".join(
            map_chain.batch(
                [{"text": part} for part in parts], config={"max_concurrency": 1}
            )
        )
        if len(shorter) >= len(text):
            text = shorter[:MAX_CHARS]
            break
        text = shorter

    return combine_chain.invoke({"text": text})
