"""Streamlit chat UI for the College Help Assistant LangGraph RAG flow."""

from typing import Any

import streamlit as st
from google.genai import errors as genai_errors
from langchain_google_genai import chat_models as lg_chat_models

from config import Settings, get_settings
from rag import create_default_chain


def format_api_error(exc: Exception) -> str:
    """Convert Gemini, Chroma, and configuration exceptions into clear user messages."""
    if isinstance(exc, ValueError):
        return f"Configuration error: {exc}"
    if isinstance(exc, RuntimeError):
        return f"Knowledge base not ready: {exc}"

    if isinstance(
        exc,
        (
            lg_chat_models.GoogleAuthenticationError,
            lg_chat_models.GooglePermissionDeniedError,
        ),
    ):
        return (
            "Gemini API authentication failed. Verify that `GOOGLE_API_KEY` in `.env` "
            "is valid and has access to the Gemini API."
        )

    if isinstance(exc, lg_chat_models.GoogleRateLimitError):
        return (
            "Gemini API rate limit reached (free-tier quota exceeded). "
            "Wait a moment and try your question again."
        )

    if isinstance(exc, lg_chat_models.GoogleModelNotFoundError):
        return (
            "Configured Gemini model was not found. Check `GEMINI_MODEL` and "
            "`GEMINI_EMBEDDING_MODEL` in `.env`."
        )

    if isinstance(
        exc,
        (lg_chat_models.GoogleTimeoutError, lg_chat_models.GoogleConnectionError),
    ):
        return (
            "Could not reach the Gemini API due to a network or timeout error. "
            "Check your internet connection and try again."
        )

    if isinstance(exc, lg_chat_models.GoogleContextOverflowError):
        return "The retrieved context exceeded the model's token limit. Try a narrower question."

    if isinstance(exc, genai_errors.APIError):
        status_code = getattr(exc, "code", None)
        if status_code in (401, 403):
            return (
                "Gemini API authentication/permission error. Verify `GOOGLE_API_KEY` in `.env`."
            )
        if status_code == 429:
            return (
                "Gemini API rate limit reached (HTTP 429). Please wait a moment and retry."
            )
        if status_code == 404:
            return "Requested Gemini model was not found (HTTP 404). Check `.env`."
        if status_code and status_code >= 500:
            return f"Gemini API server error (HTTP {status_code}). Please try again shortly."
        return f"Gemini API error: {exc}"

    if isinstance(
        exc,
        (
            lg_chat_models.GoogleInvalidRequestError,
            lg_chat_models.GoogleAPIError,
            lg_chat_models.ChatGoogleGenerativeAIError,
            lg_chat_models.GoogleGenerativeAIError,
        ),
    ):
        return f"Gemini API error: {exc}"

    return f"Unexpected error: {exc}"


@st.cache_resource(show_spinner="Loading Chroma vector store and Gemini models...")
def load_chain(
    google_api_key: str,
    gemini_model: str,
    gemini_embedding_model: str,
    prompt_version: str,
):
    """Build and cache the LangGraph retrieval chain for the active configuration."""
    base = get_settings()
    settings = Settings(
        google_api_key=google_api_key,
        gemini_model=gemini_model,
        gemini_embedding_model=gemini_embedding_model,
        prompt_version=prompt_version,
        data_dir=base.data_dir,
        chroma_db_dir=base.chroma_db_dir,
        prompts_dir=base.prompts_dir,
        chroma_collection_name=base.chroma_collection_name,
    )
    return create_default_chain(settings=settings)


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Render deduplicated file name and page number citations."""
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})", expanded=True):
        for src in sources:
            st.markdown(f"- `{src['file_name']}` — page {src['page']}")


def render_assistant_body(message: dict[str, Any]) -> None:
    """Render assistant answer text, sources, and retry metadata."""
    st.markdown(message["content"])
    render_sources(message.get("sources", []))
    if message.get("retry_count"):
        st.caption(
            f"Search rewritten and retried once with query: `{message.get('search_query', '')}`"
        )


def render_message(message: dict[str, Any]) -> None:
    """Render a single chat turn from session state."""
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
            return

        if message["role"] == "assistant":
            render_assistant_body(message)
        else:
            st.markdown(message["content"])


def init_session_state() -> None:
    """Ensure chat history list exists in Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []


def main() -> None:
    """Render the Streamlit College Help Assistant chat application."""
    st.set_page_config(page_title="College Help Assistant", page_icon="🎓")
    st.title("College Help Assistant")
    st.caption("Answers questions strictly from your stored college PDFs with citations.")

    init_session_state()
    settings = get_settings()

    with st.sidebar:
        st.subheader("Configuration")
        st.markdown(f"- **Chat model:** `{settings.gemini_model}`")
        st.markdown(f"- **Embeddings:** `{settings.gemini_embedding_model}`")
        st.markdown(f"- **Prompts:** `{settings.prompt_version}`")
        if not settings.google_api_key:
            st.warning("`GOOGLE_API_KEY` is missing in `.env`.")
        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        if st.button("Reload knowledge base", use_container_width=True):
            load_chain.clear()
            st.rerun()

    for message in st.session_state.messages:
        render_message(message)

    prompt = st.chat_input("Ask a question about your college documents...")
    if not prompt:
        return

    user_message = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_message)
    render_message(user_message)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                chain = load_chain(
                    settings.google_api_key,
                    settings.gemini_model,
                    settings.gemini_embedding_model,
                    settings.prompt_version,
                )
                result = chain.invoke(prompt)

            assistant_message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "retry_count": result.get("retry_count", 0),
                "search_query": result.get("search_query", prompt),
            }
            render_assistant_body(assistant_message)
            st.session_state.messages.append(assistant_message)
        except Exception as exc:
            error_text = format_api_error(exc)
            st.error(error_text)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "error": error_text,
                }
            )


if __name__ == "__main__":
    main()
