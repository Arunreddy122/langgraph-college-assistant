"""LangGraph retrieval flow: route -> retrieve -> check relevance -> answer/rewrite/decline."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph

from config import DEFAULT_PROMPT_VERSION, PROMPTS_DIR, Settings, get_settings
from ingest import build_vector_store

NOT_FOUND_MESSAGE = "I could not find the answer in the stored documents."
DEFAULT_TOP_K = 4
MAX_RETRIES = 1


class GraphState(TypedDict):
    """State passed between LangGraph nodes during a retrieval query."""

    question: str
    search_query: str
    route: Literal["retrieve", "decline"]
    documents: list[Document]
    is_relevant: bool
    retry_count: int
    answer: str
    sources: list[dict[str, Any]]


def load_prompt(
    name: str,
    version: str = DEFAULT_PROMPT_VERSION,
    prompts_dir: Path = PROMPTS_DIR,
) -> str:
    """Load a versioned prompt template from the prompts directory."""
    prompt_path = prompts_dir / f"{name}_{version}.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def format_docs(docs: Sequence[Document]) -> str:
    """Format retrieved documents with file name and page number for prompts."""
    sections: list[str] = []
    for doc in docs:
        file_name = doc.metadata.get("file_name", "unknown")
        page = doc.metadata.get("page", "?")
        sections.append(f"[File: {file_name} | Page: {page}]\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


def extract_sources(docs: Sequence[Document]) -> list[dict[str, Any]]:
    """Return deduplicated file name and page number citations in retrieval order."""
    seen: set[tuple[str, Any]] = set()
    sources: list[dict[str, Any]] = []
    for doc in docs:
        file_name = str(doc.metadata.get("file_name", "unknown"))
        page = doc.metadata.get("page", "?")
        key = (file_name, page)
        if key not in seen:
            seen.add(key)
            sources.append({"file_name": file_name, "page": page})
    return sources


def build_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    """Create the Gemini chat model configured from .env settings."""
    if not settings.google_api_key:
        raise ValueError(
            "Missing GOOGLE_API_KEY in .env. Copy .env.example to .env and add your Gemini API key."
        )
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.google_api_key,
        temperature=0,
    )


def build_retrieval_graph(
    retriever: BaseRetriever,
    llm: BaseChatModel,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompts_dir: Path = PROMPTS_DIR,
):
    """Compile the LangGraph flow for routing, retrieval, grading, rewriting, and answering."""
    router_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("router", prompt_version, prompts_dir)),
            ("human", "Question:\n{question}"),
        ]
    )
    relevance_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("relevance", prompt_version, prompts_dir)),
            ("human", "Question:\n{question}\n\nRetrieved excerpts:\n{context}"),
        ]
    )
    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("rewrite", prompt_version, prompts_dir)),
            ("human", "Original question:\n{question}\n\nPrevious search query:\n{previous_query}"),
        ]
    )
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("answer", prompt_version, prompts_dir)),
            ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
        ]
    )
    decline_template = load_prompt("decline", prompt_version, prompts_dir)

    parser = StrOutputParser()
    router_chain = router_prompt | llm | parser
    relevance_chain = relevance_prompt | llm | parser
    rewrite_chain = rewrite_prompt | llm | parser
    answer_chain = answer_prompt | llm | parser

    def route_question(state: GraphState) -> dict[str, Any]:
        cleaned = state["question"].strip()
        if not cleaned:
            return {
                "question": cleaned,
                "search_query": "",
                "route": "decline",
                "documents": [],
                "is_relevant": False,
                "retry_count": 0,
            }

        decision = router_chain.invoke({"question": cleaned}).strip().lower()
        route: Literal["retrieve", "decline"] = "decline" if "decline" in decision else "retrieve"
        return {
            "question": cleaned,
            "search_query": cleaned,
            "route": route,
            "documents": [],
            "is_relevant": False,
            "retry_count": 0,
        }

    def retrieve(state: GraphState) -> dict[str, Any]:
        docs = retriever.invoke(state["search_query"])
        return {"documents": list(docs)}

    def check_relevance(state: GraphState) -> dict[str, Any]:
        docs = state.get("documents", [])
        if not docs:
            return {"is_relevant": False}

        decision = (
            relevance_chain.invoke(
                {"question": state["question"], "context": format_docs(docs)}
            )
            .strip()
            .lower()
        )
        # Check "irrelevant" before "relevant" because "relevant" is a substring of "irrelevant".
        is_relevant = "irrelevant" not in decision and "relevant" in decision
        return {"is_relevant": is_relevant}

    def rewrite_query(state: GraphState) -> dict[str, Any]:
        rewritten = (
            rewrite_chain.invoke(
                {
                    "question": state["question"],
                    "previous_query": state["search_query"],
                }
            )
            .strip()
            .strip("\"'")
        )
        return {
            "search_query": rewritten or state["question"],
            "retry_count": state["retry_count"] + 1,
        }

    def generate_answer(state: GraphState) -> dict[str, Any]:
        docs = state["documents"]
        answer = answer_chain.invoke(
            {"context": format_docs(docs), "question": state["question"]}
        ).strip()

        if not answer or NOT_FOUND_MESSAGE.lower() in answer.lower():
            return {"answer": NOT_FOUND_MESSAGE, "sources": []}

        return {"answer": answer, "sources": extract_sources(docs)}

    def decline(state: GraphState) -> dict[str, Any]:
        reason = (
            " This question appears outside the scope of the stored college documents."
            if state.get("route") == "decline"
            else ""
        )
        return {
            "answer": decline_template.format(reason=reason).strip(),
            "sources": [],
        }

    def decide_after_route(state: GraphState) -> str:
        return state["route"]

    def decide_after_relevance(state: GraphState) -> str:
        if state["is_relevant"]:
            return "answer"
        if state["retry_count"] < MAX_RETRIES:
            return "rewrite"
        return "decline"

    graph = StateGraph(GraphState)
    graph.add_node("route_question", route_question)
    graph.add_node("retrieve", retrieve)
    graph.add_node("check_relevance", check_relevance)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("decline", decline)

    graph.add_edge(START, "route_question")
    graph.add_conditional_edges(
        "route_question",
        decide_after_route,
        {"retrieve": "retrieve", "decline": "decline"},
    )
    graph.add_edge("retrieve", "check_relevance")
    graph.add_conditional_edges(
        "check_relevance",
        decide_after_relevance,
        {
            "answer": "generate_answer",
            "rewrite": "rewrite_query",
            "decline": "decline",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)
    graph.add_edge("decline", END)

    return graph.compile()


def build_retrieval_chain(
    retriever: BaseRetriever,
    llm: BaseChatModel,
    prompt_version: str = DEFAULT_PROMPT_VERSION,
    prompts_dir: Path = PROMPTS_DIR,
) -> Runnable[str, dict[str, Any]]:
    """Wrap the compiled LangGraph flow as a string-input Runnable."""
    compiled_graph = build_retrieval_graph(
        retriever=retriever,
        llm=llm,
        prompt_version=prompt_version,
        prompts_dir=prompts_dir,
    )

    def run_graph(question: str) -> dict[str, Any]:
        final_state = compiled_graph.invoke({"question": question})
        return {
            "answer": final_state["answer"],
            "sources": final_state["sources"],
            "route": final_state["route"],
            "retry_count": final_state["retry_count"],
            "search_query": final_state["search_query"],
        }

    return RunnableLambda(run_graph)


def create_default_chain(
    settings: Settings | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> Runnable[str, dict[str, Any]]:
    """Initialize Chroma retriever + Gemini LLM from .env and return the LangGraph chain."""
    cfg = settings or get_settings()
    vector_store = build_vector_store(cfg)
    if vector_store._collection.count() == 0:
        raise RuntimeError(
            f"No documents found in Chroma at {cfg.chroma_db_dir}. Run `python ingest.py` first."
        )

    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    llm = build_llm(cfg)
    return build_retrieval_chain(
        retriever=retriever,
        llm=llm,
        prompt_version=cfg.prompt_version,
        prompts_dir=cfg.prompts_dir,
    )


def ask_question(
    question: str,
    settings: Settings | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Convenience helper to query the stored documents via the LangGraph flow."""
    chain = create_default_chain(settings=settings, top_k=top_k)
    return chain.invoke(question)
