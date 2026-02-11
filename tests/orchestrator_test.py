"""
Unified test suite for LangGraph-based Agentic RAG Orchestrator.
Covers:
1. Sanity execution
2. Agent call verification
3. Mocked execution (no APIs)
4. LangGraph structure validation
5. Real integration test (optional)
"""

import pytest

from orchestrator import run, _graph
from utils.groq_client import groq_client


# =========================================================
# 1️⃣ BASIC SANITY TEST
# =========================================================

def test_basic_execution():
    result = run("What is attention mechanism in transformers?")

    assert isinstance(result, dict)
    assert "response" in result
    assert "metrics" in result
    assert "agent_calls" in result
    assert result["success"] is True

    print("✅ Basic execution test passed")


# =========================================================
# 2️⃣ AGENT EXECUTION VERIFICATION
# =========================================================

def test_agent_calls():
    result = run("Explain BERT architecture")

    calls = result["agent_calls"]

    assert calls["planner"] == 1
    assert calls["search"] == 1
    assert calls["ingestion"] == 1
    assert calls["retrieval"] == 1
    assert calls["rerank"] == 1
    assert calls["reasoning"] == 1
    # safety may be 0 or 1 depending on evidence

    print("✅ Agent execution verification passed")


# =========================================================
# 3️⃣ MOCKED EXECUTION (NO GROQ, NO ARXIV)
# =========================================================

def mock_complete(*args, **kwargs):
    return {
        "content": "This is a mocked LLM response.",
        "tokens_used": 10,
        "latency": 0.01
    }


def mock_complete_json(*args, **kwargs):
    return {
        "parsed": {
            "faithfulness_score": 0.95,
            "hallucination_detected": False
        },
        "tokens_used": 5,
        "latency": 0.01
    }


def test_mocked_execution(monkeypatch):
    monkeypatch.setattr(groq_client, "complete", mock_complete)
    monkeypatch.setattr(groq_client, "complete_json", mock_complete_json)

    result = run("Mocked query for LangGraph test")

    assert result["success"] is True
    assert result["metrics"]["tokens_used"] > 0
    assert isinstance(result["response"], str)

    print("✅ Mocked execution test passed")


# =========================================================
# 4️⃣ LANGGRAPH STRUCTURE VALIDATION
# =========================================================

def test_langgraph_structure():
    graph = _graph.get_graph()

    nodes = graph.nodes
    edges = graph.edges

    required_nodes = {
        "plan",
        "search",
        "ingest",
        "retrieve",
        "rerank",
        "reason",
        "safety",
        "finalize"
    }

    for node in required_nodes:
        assert node in nodes

    edge_pairs = {(e.source, e.target) for e in edges}

    assert ("plan", "search") in edge_pairs
    assert ("search", "ingest") in edge_pairs
    assert ("ingest", "retrieve") in edge_pairs
    assert ("retrieve", "rerank") in edge_pairs
    assert ("rerank", "reason") in edge_pairs


# =========================================================
# 5️⃣ REAL INTEGRATION TEST (OPTIONAL)
# =========================================================
# ⚠ Requires:
# - GROQ_API_KEY
# - Internet access (arXiv)
# - Uncomment manually when needed
# =========================================================

@pytest.mark.skip(reason="Requires live GROQ API and internet")
def test_real_integration():
    result = run("What are the limitations of Vision Transformers?")

    assert result["success"] is True
    assert len(result["response"]) > 200
    assert result["metrics"]["total_latency_ms"] > 0

    print("✅ Real integration test passed")
