"""Answer questions from a vector store and remember the conversation (RAG)."""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Turns "who leads it?" into a question that makes sense on its own
REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """Given this conversation and a follow-up question, rewrite the follow-up \
question so it can be understood on its own. If it is a new topic, repeat it \
unchanged. Reply with the question only.

Conversation:
{history}

Follow-up question: {question}
Standalone question:"""
)

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """Answer the question using only the context below. If the answer is not in \
the context, say you don't know. Keep the answer short.

Context:
{context}

Question: {question}
Answer:"""
)

MAX_TURNS = 3  # past questions kept, so the prompt stays small


class RAGChat:
    def __init__(self, llm, vector_store, top_k: int = 4):
        self.retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
        self.rewrite_chain = REWRITE_PROMPT | llm | StrOutputParser()
        self.answer_chain = ANSWER_PROMPT | llm | StrOutputParser()
        self.history = []

    def ask(self, question: str) -> str:
        history = "\n".join(self.history[-MAX_TURNS:])

        # Only follow-up questions need rewriting
        search_text = question
        if history:
            # str() is needed: Gemini embeddings reject LangChain's own text type
            search_text = str(
                self.rewrite_chain.invoke({"history": history, "question": question})
            )

        # Find the closest chunks, then answer from them
        documents = self.retriever.invoke(search_text)
        answer = self.answer_chain.invoke(
            {
                "context": "\n\n".join(d.page_content for d in documents),
                "question": search_text,
            }
        )
        self.history.append(f"User: {question}\nAssistant: {answer}")
        return answer
