import sys
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from ollama import ResponseError
from retrieve import retrieve

load_dotenv()

SYSTEM_PROMPT = """You are a helpful RAG assistant.
Answer the user's question using ONLY the provided context.
If the context does not contain enough information, clearly state that.
Keep your answer concise and accurate."""


def _format_context(context_or_chunks, question):
    """Normalize retrieved documents, strings, tuples, or vector stores into a prompt context."""
    if context_or_chunks is None:
        context_or_chunks = retrieve(question)
    elif hasattr(context_or_chunks, "similarity_search"):
        context_or_chunks = retrieve(question, vector_store=context_or_chunks)

    if isinstance(context_or_chunks, str):
        return context_or_chunks

    parts = []
    for item in context_or_chunks:
        doc = item[0] if isinstance(item, tuple) else item
        parts.append(doc.page_content if hasattr(doc, "page_content") else str(doc))
    return "\n\n".join(parts)


def ask(question, context_or_chunks=None, model="llama3.2", llm=None):
    """Generate a grounded answer for a question using retrieved context."""
    context = _format_context(context_or_chunks, question)
    if not context.strip():
        return "No relevant context was found to answer this question."

    chat_model = llm if llm is not None else ChatOllama(model=model)
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{context}\n\nQuestion:\n{question}"),
    ]

    try:
        response = chat_model.invoke(messages)
    except ConnectionError as exc:
        raise RuntimeError(
            "Could not connect to Ollama. Start it with `ollama serve` "
            f"and ensure `{model}` is pulled (`ollama pull {model}`)."
        ) from exc
    except ResponseError as exc:
        raise RuntimeError(
            f"Ollama failed to generate with model `{model}`: {exc}. "
            f"Try pulling it with `ollama pull {model}`."
        ) from exc

    content = response.content if hasattr(response, "content") else str(response)
    return content.strip() if isinstance(content, str) else str(content)


if __name__ == "__main__":
    user_question = (
        " ".join(sys.argv[1:]).strip()
        if len(sys.argv) > 1
        else "What is Retrieval-Augmented Generation?"
    )
    print(f"Question: {user_question}\n")
    print("Answer:", ask(user_question))
