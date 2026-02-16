"""
LangGraph-based Orchestrator for Agentic RAG AI Research Scientist
WITH FULL DEBUG LOGGING
"""

from typing import TypedDict, List, Dict, Any
import uuid
from datetime import datetime
import time
import logging
import sys

from langgraph.graph import StateGraph, START, END

# =========================
# Logging Configuration
# =========================

logger = logging.getLogger("AgenticRAG")

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        "%Y-%m-%d %H:%M:%S"
    )

    handler.setFormatter(formatter)
    logger.addHandler(handler)

logger.setLevel(logging.INFO)


# =========================
# Agents
# =========================

from agents.planning_agent import PlannerAgent
from agents.search_agent import SearchAgent, PaperMetadata
from agents.ingestion_agent import IngestionAgent
from agents.retrieval_agent import RetrievalAgent
from agents.reranking_agent import ReRankAgent
from agents.reasoning_agent import ReasoningAgent
from agents.safety import SafetyAgent

# =========================
# Utils
# =========================

from utils.vector_store import VectorStore
from utils.monitoring import MonitoringService, QueryLog, QueryTimer
from config import config


# =========================
# LangGraph State
# =========================

class RAGState(TypedDict):
    query: str
    query_id: str

    plan: Dict[str, Any]
    papers: List[Dict[str, Any]]
    ingestion_stats: Dict[str, Any]

    retrieved_chunks: List[Dict[str, Any]]
    reranked_chunks: List[Dict[str, Any]]

    response: str
    citations: List[Dict[str, Any]]

    hallucination_flag: bool
    metrics: Dict[str, Any]
    agent_calls: Dict[str, int]

    _vector_store: VectorStore


# =========================
# Agent instances
# =========================

planner = PlannerAgent()
searcher = SearchAgent()
reranker = ReRankAgent()
reasoner = ReasoningAgent()
safety = SafetyAgent()
monitoring = MonitoringService()


# =========================
# Nodes
# =========================

def plan_node(state: RAGState) -> RAGState:

    logger.info("=" * 60)
    logger.info(f"[PLAN] Query: {state['query']}")

    plan = planner.plan(state["query"])

    logger.info(f"[PLAN] Keywords: {plan.get('keywords')}")
    logger.info(f"[PLAN] Papers requested: {plan.get('papers_k')}")

    state["plan"] = plan

    state["agent_calls"]["planner"] += 1
    state["metrics"]["tokens_used"] += plan.get("tokens_used", 0)

    return state


def search_node(state: RAGState) -> RAGState:

    keywords = state["plan"].get("keywords", [state["query"]])
    papers_k = config.DEFAULT_PAPERS_K

    logger.info(f"[SEARCH] Searching arXiv...")
    logger.info(f"[SEARCH] Keywords: {keywords}")
    logger.info(f"[SEARCH] Max results: {papers_k}")

    papers = searcher.search(
        keywords=keywords,
        max_results=papers_k
    )

    logger.info(f"[SEARCH] Papers retrieved: {len(papers)}")

    for p in papers[:3]:
        logger.info(f"[SEARCH] Sample: {p.title}")

    state["papers"] = [p.to_dict() for p in papers]

    state["agent_calls"]["search"] += 1

    return state


def ingestion_node(state: RAGState) -> RAGState:

    logger.info(f"[INGEST] Starting ingestion...")
    logger.info(f"[INGEST] Papers to ingest: {len(state['papers'])}")

    vector_store = state["_vector_store"]

    ingestion = IngestionAgent(vector_store)

    paper_objs = [
        PaperMetadata(**p)
        for p in state["papers"]
    ]

    stats = ingestion.ingest_multiple_papers(
        papers=paper_objs,
        add_to_store=True
    )

    logger.info(f"[INGEST] Papers processed: {stats['papers_processed']}")
    logger.info(f"[INGEST] Total chunks created: {stats['total_chunks']}")

    store_stats = vector_store.stats()

    logger.info(f"[VECTOR STORE] Total chunks in store: {store_stats['total_chunks']}")
    logger.info(f"[VECTOR STORE] Total papers in store: {store_stats['total_papers']}")

    state["ingestion_stats"] = stats

    state["agent_calls"]["ingestion"] += 1

    return state


def retrieval_node(state: RAGState) -> RAGState:

    logger.info("[RETRIEVAL] Searching vector store...")

    retrieval = RetrievalAgent(state["_vector_store"])

    results = retrieval.retrieve(
        query=state["query"],
        top_k=config.DEFAULT_CHUNKS_TOP_N,
        paper_filter=None,
        section_filter=None,
        min_score=None
    )

    logger.info(f"[RETRIEVAL] Chunks retrieved: {len(results)}")

    if results:
        logger.info(f"[RETRIEVAL] Sample paper: {results[0]['paper_title']}")
        logger.info(f"[RETRIEVAL] Sample score: {results[0]['score']}")
    else:
        logger.warning("[RETRIEVAL] No chunks retrieved!")

    state["retrieved_chunks"] = results

    state["agent_calls"]["retrieval"] += 1

    return state


def rerank_node(state: RAGState) -> RAGState:

    logger.info("[RERANK] Starting reranking...")
    logger.info(f"[RERANK] Input chunks: {len(state['retrieved_chunks'])}")

    result = reranker.rerank(
        state["retrieved_chunks"],
        state["query"],
        min(len(state["retrieved_chunks"]), 8)
    )

    ranked = result.get("ranked_chunks", [])

    logger.info(f"[RERANK] Ranked chunks: {len(ranked)}")

    state["reranked_chunks"] = ranked

    state["metrics"]["tokens_used"] += result.get("tokens_used", 0)

    state["agent_calls"]["rerank"] += 1

    return state


def reasoning_node(state: RAGState) -> RAGState:

    logger.info("[REASONING] Synthesizing response...")
    logger.info(f"[REASONING] Evidence chunks: {len(state['reranked_chunks'])}")

    result = reasoner.synthesize(
        query=state["query"],
        evidence=state["reranked_chunks"],
        paper_metadata=state["papers"]
    )

    logger.info("[REASONING] Response generated")

    state["response"] = result.get("response", "")
    state["citations"] = result.get("citations", [])

    state["metrics"]["tokens_used"] += result.get("tokens_used", 0)

    state["agent_calls"]["reasoning"] += 1

    return state


def safety_node(state: RAGState) -> RAGState:

    logger.info("[SAFETY] Running safety checks...")

    hallucination_flag = False

    if state["reranked_chunks"]:

        result = safety.verify(
            query=state["query"],
            response=state["response"],
            evidence=state["reranked_chunks"]
        )

        hallucination_flag = result.get("hallucination_detected", False)

        logger.info(f"[SAFETY] Hallucination detected: {hallucination_flag}")

        state["metrics"]["tokens_used"] += result.get("tokens_used", 0)

        state["agent_calls"]["safety"] += 1

    state["hallucination_flag"] = hallucination_flag

    return state


def finalize_node(state: RAGState) -> RAGState:

    logger.info("[FINALIZE] Logging query...")

    logger.info(f"[FINALIZE] Papers fetched: {len(state['papers'])}")
    logger.info(f"[FINALIZE] Chunks retrieved: {len(state['reranked_chunks'])}")
    logger.info(f"[FINALIZE] Tokens used: {state['metrics']['tokens_used']}")

    log = QueryLog(
        query_id=state["query_id"],
        timestamp=datetime.now().isoformat(),
        query_text=state["query"],
        papers_fetched=len(state["papers"]),
        chunks_indexed=state["ingestion_stats"].get("total_chunks", 0),
        chunks_retrieved=len(state["reranked_chunks"]),
        retrieval_latency_ms=state["metrics"].get("retrieval_latency_ms", 0),
        total_latency_ms=state["metrics"]["total_latency_ms"],
        groq_tokens_used=state["metrics"]["tokens_used"],
        agent_calls=state["agent_calls"],
        hallucination_flag=state["hallucination_flag"],
        success=True
    )

    monitoring.log_query(log)

    return state


# =========================
# Build Graph
# =========================

def build_graph():

    graph = StateGraph(RAGState)

    graph.add_node("plan", plan_node)
    graph.add_node("search", search_node)
    graph.add_node("ingest", ingestion_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("rerank", rerank_node)
    graph.add_node("reason", reasoning_node)
    graph.add_node("safety", safety_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "search")
    graph.add_edge("search", "ingest")
    graph.add_edge("ingest", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "reason")
    graph.add_edge("reason", "safety")
    graph.add_edge("safety", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()

_graph = build_graph()


def run(query: str) -> Dict[str, Any]:

    logger.info("=" * 60)
    logger.info(f"[RUN] Starting query: {query}")
    logger.info("=" * 60)

    timer = QueryTimer()
    timer.start()

    state: RAGState = {

        "query": query,
        "query_id": str(uuid.uuid4())[:8],

        "plan": {},
        "papers": [],
        "ingestion_stats": {},

        "retrieved_chunks": [],
        "reranked_chunks": [],

        "response": "",
        "citations": [],

        "hallucination_flag": False,

        "metrics": {
            "tokens_used": 0,
            "retrieval_latency_ms": 0,
            "total_latency_ms": 0
        },

        "agent_calls": {
            "planner": 0,
            "search": 0,
            "ingestion": 0,
            "retrieval": 0,
            "rerank": 0,
            "reasoning": 0,
            "safety": 0
        },

        "_vector_store": VectorStore()
    }

    result = _graph.invoke(state)
    timer.stop()
    result["metrics"]["total_latency_ms"] = timer.total_ms
    logger.info(f"[RUN] Completed in {timer.total_ms:.2f} ms")

    return {

        "query_id": result["query_id"],
        "query": query,
        "response": result["response"],
        "papers": result["papers"],
        "citations": result["citations"],
        "hallucination_detected": result["hallucination_flag"],
        "metrics": result["metrics"],
        "agent_calls": result["agent_calls"],
        "success": True
    }


    