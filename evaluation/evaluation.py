import json
import os
import sys
import math
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrator import Orchestrator
from utils.groq_client import groq_client
from config import config

@dataclass
class EvaluationResult:
    query_id: str
    query: str
    success: bool

    papers_retrieved: List[str]
    expected_papers: List[str]

    recall_at_k: float
    precision_at_k: float
    mrr: float
    ndcg_at_k: float
    context_precision: float

    faithfulness_score: float
    hallucination_flag: bool

    total_latency_ms: float
    tokens_used: int
    error: Optional[str] = None


# =========================
# Retrieval Metrics
# =========================

class RetrievalMetrics:

    @staticmethod
    def recall_at_k(retrieved, expected, k):
        if not expected:
            return 0.0
        return len(set(retrieved[:k]) & set(expected)) / len(expected)

    @staticmethod
    def precision_at_k(retrieved, expected, k):
        if not retrieved:
            return 0.0
        return len(set(retrieved[:k]) & set(expected)) / k

    @staticmethod
    def mean_reciprocal_rank(retrieved, expected):
        expected_set = set(expected)
        for idx, pid in enumerate(retrieved, 1):
            if pid in expected_set:
                return 1.0 / idx
        return 0.0

    @staticmethod
    def ndcg_at_k(retrieved, expected, k):
        if not retrieved or not expected:
            return 0.0

        expected_set = set(expected)
        dcg = 0.0

        for i, pid in enumerate(retrieved[:k]):
            if pid in expected_set:
                dcg += 1 / math.log2(i + 2)

        ideal_hits = min(len(expected), k)
        idcg = sum(1 / math.log2(i + 2) for i in range(ideal_hits))

        return dcg / idcg if idcg > 0 else 0.0

    @staticmethod
    def context_precision(retrieved, expected):
        if not retrieved:
            return 0.0
        return len(set(retrieved) & set(expected)) / len(retrieved)


# =========================
# LLM-as-Judge
# =========================

class LLMJudge:

    FAITHFULNESS_PROMPT = """
Evaluate whether the response is grounded in the provided evidence.

RESPONSE:
{response}

EVIDENCE:
{evidence}

Return JSON:
{{
  "faithfulness_score": 0.0-1.0,
  "hallucination_detected": true/false
}}
"""

    @staticmethod
    def evaluate_faithfulness(response: str, evidence: List[Dict]) -> Dict[str, Any]:
        evidence_text = "\n".join(
            e.get("text", "")[:400] for e in evidence[:5]
        )

        prompt = LLMJudge.FAITHFULNESS_PROMPT.format(
            response=response[:3000],
            evidence=evidence_text
        )

        result = groq_client.complete_json(
            prompt=prompt,
            model=config.FAST_MODEL,
            temperature=0.1,
            max_tokens=512
        )

        parsed = result.get("parsed", {}) or {}
        return {
            "faithfulness_score": parsed.get("faithfulness_score", 0.5),
            "hallucination_detected": parsed.get("hallucination_detected", False)
        }


# =========================
# Evaluation Runner
# =========================

class EvaluationRunner:

    def __init__(self):
        self.orchestrator = Orchestrator()
        self.metrics = RetrievalMetrics()
        self.judge = LLMJudge()

        base = os.path.dirname(os.path.abspath(__file__))

        with open(os.path.join(base, "test_queries.json")) as f:
            self.test_queries = json.load(f)

        with open(os.path.join(base, "expected_papers.json")) as f:
            self.expected = json.load(f)

    def run_single_query(self, query_data: Dict) -> EvaluationResult:
        query_id = query_data["query_id"]
        query = query_data["query"]
        expected_ids = self.expected.get(query_id, {}).get("expected_paper_ids", [])
        k = 5

        try:
            result = self.orchestrator.run(
                query=query,
                papers_k=k,
                chunks_top_n=10,
                include_safety_check=True
            )

            if not result.get("success"):
                raise RuntimeError(result.get("error", "Pipeline failed"))

            retrieved_ids = [p["paper_id"] for p in result.get("papers", [])]

            recall = self.metrics.recall_at_k(retrieved_ids, expected_ids, k)
            precision_k = self.metrics.precision_at_k(retrieved_ids, expected_ids, k)
            mrr = self.metrics.mean_reciprocal_rank(retrieved_ids, expected_ids)
            ndcg = self.metrics.ndcg_at_k(retrieved_ids, expected_ids, k)
            context_prec = self.metrics.context_precision(retrieved_ids, expected_ids)

            faith = self.judge.evaluate_faithfulness(
                result.get("response", ""),
                []
            )

            return EvaluationResult(
                query_id=query_id,
                query=query,
                success=True,
                papers_retrieved=retrieved_ids,
                expected_papers=expected_ids,
                recall_at_k=recall,
                precision_at_k=precision_k,
                mrr=mrr,
                ndcg_at_k=ndcg,
                context_precision=context_prec,
                faithfulness_score=faith["faithfulness_score"],
                hallucination_flag=faith["hallucination_detected"],
                total_latency_ms=result["metrics"]["total_latency_ms"],
                tokens_used=result["metrics"]["tokens_used"]
            )

        except Exception as e:
            return EvaluationResult(
                query_id=query_id,
                query=query,
                success=False,
                papers_retrieved=[],
                expected_papers=expected_ids,
                recall_at_k=0.0,
                precision_at_k=0.0,
                mrr=0.0,
                ndcg_at_k=0.0,
                context_precision=0.0,
                faithfulness_score=0.0,
                hallucination_flag=False,
                total_latency_ms=0.0,
                tokens_used=0,
                error=str(e)
            )

    def run_all(self) -> Dict[str, Any]:
        results = [self.run_single_query(q) for q in self.test_queries]
        successful = [r for r in results if r.success]

        aggregate = {
            "total_queries": len(results),
            "success_rate": len(successful) / len(results),
            "avg_recall_at_k": sum(r.recall_at_k for r in successful) / len(successful),
            "avg_precision_at_k": sum(r.precision_at_k for r in successful) / len(successful),
            "avg_mrr": sum(r.mrr for r in successful) / len(successful),
            "avg_ndcg_at_k": sum(r.ndcg_at_k for r in successful) / len(successful),
            "avg_context_precision": sum(r.context_precision for r in successful) / len(successful),
            "avg_faithfulness": sum(r.faithfulness_score for r in successful) / len(successful),
            "hallucination_rate": sum(r.hallucination_flag for r in successful) / len(successful),
            "avg_latency_ms": sum(r.total_latency_ms for r in successful) / len(successful),
            "total_tokens_used": sum(r.tokens_used for r in results)
        }

        return {
            "timestamp": datetime.now().isoformat(),
            "aggregate_metrics": aggregate,
            "individual_results": [asdict(r) for r in results]
        }


# =========================
# CLI ENTRY
# =========================

if __name__ == "__main__":
    runner = EvaluationRunner()
    results = runner.run_all()

    print("\n========== EVALUATION SUMMARY ==========")
    for k, v in results["aggregate_metrics"].items():
        print(f"{k}: {v}")

    out_file = f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {out_file}")
