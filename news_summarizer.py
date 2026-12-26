"""
Summarize a news article from its web address.

    python news_summarizer.py
"""

import warnings
from typing import Optional

# Hide a notice about an optional extra this project does not need
warnings.filterwarnings("ignore", message="nltk is not installed")

from newspaper import Article

from model_config import CHAT_MODELS, choose_provider, get_llm
from text_summary import summarize_text

DEFAULT_URL = "https://www.artificialintelligence-news.com/news/us-china-ai-chip-race-cambricons-first-profit-lands/"


class NewsArticleSummarizer:
    def __init__(self, model_type: str = "ollama", model_name: Optional[str] = None):
        """
        Args:
            model_type: 'ollama' (open source, local), 'gemini' or 'openai'
            model_name: a specific model, or None for the default in model_config.py
        """
        self.model_type = model_type
        self.model_name = model_name or CHAT_MODELS.get(model_type)
        self.llm = get_llm(model_type, model_name)

    def fetch_article(self, url: str) -> Optional[Article]:
        """Download the page and pull out the article text"""
        try:
            article = Article(url)
            article.download()
            article.parse()
            return article
        except Exception as e:
            print(f"Error fetching article: {e}")
            return None

    def summarize(self, url: str, summary_type: str = "detailed") -> dict:
        """Main summarization pipeline"""
        article = self.fetch_article(url)
        if not article or not article.text.strip():
            return {"error": "Failed to fetch article"}

        # Prompts for long articles (map) and for the final summary (combine)
        style = "detailed" if summary_type == "detailed" else "concise"
        map_prompt = (
            f"Write a {style} summary of this part of a news article. "
            'Use only facts from the text.\n\n"{text}"\n\nSUMMARY:'
        )
        combine_prompt = (
            f"Write a {style} summary of the following news article. "
            'Use only facts from the text.\n\n"{text}"\n\nSUMMARY:'
        )

        return {
            "title": article.title,
            "authors": article.authors,
            "publish_date": article.publish_date,
            "summary": summarize_text(
                self.llm, article.text, map_prompt, combine_prompt
            ),
            "url": url,
            "model_info": {"type": self.model_type, "name": self.model_name},
        }


def main():
    # Ask which model, article and style to use
    provider = choose_provider("Available LLM models", CHAT_MODELS)
    url = input("\nArticle URL (press Enter for the sample): ").strip() or DEFAULT_URL
    style = input("Summary type, detailed or concise [detailed]: ").strip().lower()

    print("\nGenerating summary...")
    try:
        result = NewsArticleSummarizer(provider).summarize(url, style or "detailed")
    except Exception as e:
        print(f"Error: {e}")
        return

    if "error" in result:
        print(result["error"])
        return

    print("-" * 50)
    print(f"Title: {result['title']}")
    print(f"Authors: {', '.join(result['authors'])}")
    print(f"Published: {result['publish_date']}")
    print(f"Model: {result['model_info']['type']} - {result['model_info']['name']}")
    print(f"\n{result['summary']}")


if __name__ == "__main__":
    main()
