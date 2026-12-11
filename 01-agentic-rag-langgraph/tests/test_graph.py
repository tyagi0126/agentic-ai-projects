"""Offline tests: a scripted fake LLM drives the graph down each branch."""

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from rag.graph import MAX_REWRITES, build_graph, parse_json
from rag.retriever import HybridRetriever, reciprocal_rank_fusion

DOCS = [
    Document(page_content="Employees accrue 24 days of annual leave. Up to 10 days carry forward.", metadata={"source": "hr.md"}),
    Document(page_content="Error NI-429 means the query rate limit was hit; retry after one minute.", metadata={"source": "faq.md"}),
    Document(page_content="Remote work requires the corporate VPN and a managed laptop.", metadata={"source": "sec.md"}),
]


def make_retriever() -> HybridRetriever:
    r = HybridRetriever(embeddings=DeterministicFakeEmbedding(size=64), k=2)
    r.add_documents(DOCS)
    return r


def run(responses: list[str], question: str, history=None):
    graph = build_graph(FakeListChatModel(responses=responses), make_retriever())
    return graph.invoke({"question": question, "chat_history": history or []})


def test_parse_json_tolerates_prose_and_fences():
    assert parse_json('Sure!\n```json\n{"route": "direct"}\n```') == {"route": "direct"}
    assert parse_json("no json here") == {}


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    assert fused[0][0] == 1  # ranked high in both lists
    assert {i for i, _ in fused} == {1, 2, 3, 4}


def test_bm25_finds_exact_error_code():
    hits = make_retriever().invoke("NI-429")
    assert any("NI-429" in d.page_content for d in hits)


def test_happy_path_retrieve_grade_generate_grounded():
    out = run(
        [
            '{"route": "vectorstore", "standalone_question": "How many leave days carry forward?"}',
            '{"relevant": [1]}',
            "Up to 10 days carry forward [1].",
            '{"grounded": "yes"}',
        ],
        "How many leave days carry forward?",
    )
    assert out["answer"] == "Up to 10 days carry forward [1]."
    assert out["grounded"] is True
    assert len(out["documents"]) == 1
    assert [s.split()[0] for s in out["steps"]] == ["route", "retrieve", "grade", "generate", "grounding"]


def test_direct_route_skips_retrieval():
    out = run(['{"route": "direct", "standalone_question": "hi"}', "Hello! How can I help?"], "hi")
    assert out["answer"] == "Hello! How can I help?"
    assert not any(s.startswith("retrieve") for s in out["steps"])


def test_irrelevant_docs_trigger_rewrite_then_abstain():
    responses = ['{"route": "vectorstore", "standalone_question": "CEO favourite colour?"}']
    for _ in range(MAX_REWRITES):
        responses += ['{"relevant": []}', "chief executive preferred colour"]
    responses += ['{"relevant": []}']
    out = run(responses, "CEO favourite colour?")
    assert sum(s.startswith("rewrite") for s in out["steps"]) == MAX_REWRITES
    assert "could not find" in out["answer"].lower()


def test_hallucination_triggers_regeneration():
    out = run(
        [
            '{"route": "vectorstore", "standalone_question": "VPN rules?"}',
            '{"relevant": [1, 2]}',
            "You need a VPN and a blue laptop [1].",
            '{"grounded": "no", "unsupported_claims": ["blue laptop"]}',
            "You need the corporate VPN and a managed laptop [1].",
            '{"grounded": "yes"}',
        ],
        "VPN rules?",
    )
    assert out["generations"] == 2
    assert out["grounded"] is True
    assert "managed laptop" in out["answer"]


def test_follow_up_uses_standalone_question():
    out = run(
        [
            '{"route": "vectorstore", "standalone_question": "Is a VPN required for remote work?"}',
            '{"relevant": [1]}',
            "Yes [1].",
            '{"grounded": "yes"}',
        ],
        "and for that?",
        history=[("user", "Tell me about remote work"), ("assistant", "...")],
    )
    assert out["standalone_question"] == "Is a VPN required for remote work?"
