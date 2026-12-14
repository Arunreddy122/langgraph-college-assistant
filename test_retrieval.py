"""Simple terminal test and interactive CLI for the LangGraph retrieval flow."""

import argparse
import sys

from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.retrievers import BaseRetriever

from rag import NOT_FOUND_MESSAGE, build_retrieval_chain, create_default_chain


class QueryMappedRetriever(BaseRetriever):
    """In-memory retriever returning documents mapped by search query for tests."""

    docs_by_query: dict[str, list[Document]]
    queries_seen: list[str] = []

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        self.queries_seen.append(query)
        return self.docs_by_query.get(query, [])


def print_result(result: dict) -> None:
    """Display the LangGraph answer, trace summary, and citations in the terminal."""
    print(f"\nAnswer:\n{result['answer']}")
    sources = result.get("sources", [])
    if sources:
        print("\nSources:")
        for src in sources:
            print(f"- {src['file_name']} (page {src['page']})")
    else:
        print("\nSources: None")
    print(
        f"\n[route={result.get('route')}, retries={result.get('retry_count')}, "
        f"search_query={result.get('search_query')!r}]"
    )


def run_self_test() -> None:
    """Verify all LangGraph branches offline: answer, rewrite+retry, and decline."""
    library_docs = [
        Document(
            page_content="The library is open Monday through Friday from 8:00 AM to 10:00 PM.",
            metadata={"file_name": "handbook.pdf", "page": 4},
        ),
        Document(
            page_content="Weekend hours are 10:00 AM to 6:00 PM.",
            metadata={"file_name": "handbook.pdf", "page": 4},
        ),
        Document(
            page_content="Study rooms can be reserved up to 7 days in advance.",
            metadata={"file_name": "library_guide.pdf", "page": 2},
        ),
    ]
    irrelevant_doc = [
        Document(
            page_content="Parking permits are issued at the campus security office.",
            metadata={"file_name": "parking.pdf", "page": 1},
        )
    ]

    # 1. Direct route -> retrieve -> relevant -> answer
    direct_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="retrieve"),
                AIMessage(content="relevant"),
                AIMessage(
                    content="The library is open Monday to Friday from 8:00 AM to 10:00 PM (handbook.pdf, page 4)."
                ),
            ]
        )
    )
    direct_retriever = QueryMappedRetriever(
        docs_by_query={"What are the library hours?": library_docs},
        queries_seen=[],
    )
    direct_chain = build_retrieval_chain(retriever=direct_retriever, llm=direct_llm)
    direct_result = direct_chain.invoke("What are the library hours?")
    assert direct_result["route"] == "retrieve"
    assert direct_result["retry_count"] == 0
    assert "handbook.pdf" in direct_result["answer"]
    assert direct_result["sources"] == [
        {"file_name": "handbook.pdf", "page": 4},
        {"file_name": "library_guide.pdf", "page": 2},
    ]

    # 2. Irrelevant first search -> rewrite -> retry once -> relevant -> answer
    retry_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="retrieve"),
                AIMessage(content="irrelevant"),
                AIMessage(content="library hours schedule"),
                AIMessage(content="relevant"),
                AIMessage(
                    content="Study rooms can be reserved up to 7 days in advance (library_guide.pdf, page 2)."
                ),
            ]
        )
    )
    retry_retriever = QueryMappedRetriever(
        docs_by_query={
            "When can I study?": irrelevant_doc,
            "library hours schedule": library_docs,
        },
        queries_seen=[],
    )
    retry_chain = build_retrieval_chain(retriever=retry_retriever, llm=retry_llm)
    retry_result = retry_chain.invoke("When can I study?")
    assert retry_result["retry_count"] == 1
    assert retry_result["search_query"] == "library hours schedule"
    assert retry_retriever.queries_seen == ["When can I study?", "library hours schedule"]
    assert "library_guide.pdf" in retry_result["answer"]

    # 3. Irrelevant twice -> rewrite once, retry once, then decline (no infinite loop)
    exhausted_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="retrieve"),
                AIMessage(content="irrelevant"),
                AIMessage(content="tuition fees summer"),
                AIMessage(content="irrelevant"),
            ]
        )
    )
    exhausted_retriever = QueryMappedRetriever(
        docs_by_query={
            "Summer tuition?": irrelevant_doc,
            "tuition fees summer": irrelevant_doc,
        },
        queries_seen=[],
    )
    exhausted_chain = build_retrieval_chain(retriever=exhausted_retriever, llm=exhausted_llm)
    exhausted_result = exhausted_chain.invoke("Summer tuition?")
    assert exhausted_result["retry_count"] == 1
    assert exhausted_result["answer"] == NOT_FOUND_MESSAGE
    assert exhausted_result["sources"] == []

    # 4. Router declines out-of-scope question without calling retriever
    decline_llm = GenericFakeChatModel(messages=iter([AIMessage(content="decline")]))
    decline_retriever = QueryMappedRetriever(docs_by_query={}, queries_seen=[])
    decline_chain = build_retrieval_chain(retriever=decline_retriever, llm=decline_llm)
    decline_result = decline_chain.invoke("Tell me a joke about cats")
    assert decline_result["route"] == "decline"
    assert decline_result["retry_count"] == 0
    assert decline_retriever.queries_seen == []
    assert decline_result["sources"] == []
    assert NOT_FOUND_MESSAGE in decline_result["answer"]

    print("Self-test passed (router, retrieve, relevance check, single rewrite+retry, answer/decline).")


def run_live_terminal(question: str | None) -> int:
    """Query the live Chroma + Gemini LangGraph flow from the terminal."""
    try:
        chain = create_default_chain()
    except (ValueError, RuntimeError) as exc:
        print(f"Setup required: {exc}", file=sys.stderr)
        return 1

    if question:
        print_result(chain.invoke(question))
        return 0

    print("College Help Assistant Terminal Test (type 'exit' or 'quit' to stop)")
    while True:
        try:
            user_input = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break

        print_result(chain.invoke(user_input))

    return 0


def main() -> int:
    """Parse CLI arguments and run either the offline self-test or live terminal Q&A."""
    parser = argparse.ArgumentParser(description="Terminal test for the LangGraph retrieval flow.")
    parser.add_argument("question", nargs="?", help="Optional single question to ask.")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline self-tests without requiring .env or Chroma data.",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    return run_live_terminal(args.question)


if __name__ == "__main__":
    raise SystemExit(main())
