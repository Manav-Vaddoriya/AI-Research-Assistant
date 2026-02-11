import sys
import os
from utils.groq_client import groq_client
from agents.planning_agent import PlannerAgent


# 🔹 Mock Groq responses
def mock_success_response(*args, **kwargs):
    return {
        "parsed": {
            "intent": "Test intent",
            "sub_questions": ["Sub Q1"],
            "keywords": ["ai", "research"],
            "papers_k": 3,
            "needs_iteration": False
        },
        "tokens_used": 50,
        "latency": 0.5
    }


def mock_failure_response(*args, **kwargs):
    return {
        "parsed": None,
        "tokens_used": 10,
        "latency": 0.1
    }


def test_prompt_loading():
    print("\nTEST 1: Prompt Loading")
    agent = PlannerAgent()
    assert isinstance(agent.prompt, str)
    assert len(agent.prompt) > 0
    print("Prompt loaded successfully")


def test_plan_success():
    print("\nTEST 2: Plan Success Case")

    groq_client.complete_json = mock_success_response  # FIXED

    agent = PlannerAgent()
    result = agent.plan("Explain transformers in NLP")

    assert result["intent"] == "Test intent"
    assert "tokens_used" in result
    assert "latency" in result
    print(result)
    print("Successful planning works")

def test_plan_fallback():
    print("\nTEST 3: Fallback Case")

    groq_client.complete_json = mock_failure_response

    agent = PlannerAgent()
    result = agent.plan("Explain transformers in NLP")

    assert result["intent"] == "Explain transformers in NLP"
    assert result["sub_questions"] == ["Explain transformers in NLP"]
    assert "search_keywords" in result
    print(result)
    print("Fallback planning works")


def test_keyword_extraction():
    print("\nTEST 4: Keyword Extraction")

    agent = PlannerAgent()
    keywords = agent.extract_keywords("What are diffusion models used for in drug discovery?")
    assert "diffusion" in keywords
    assert "models" in keywords
    print(keywords)
    print("Keyword extraction works")


def test_default_fields_added():
    print("\nTEST 5: Default Fields")

    groq_client.complete_json = mock_success_response
    agent = PlannerAgent()
    result = agent.plan("AI research")

    assert "papers_k" in result
    assert "needs_iteration" in result
    print(result)
    print("Default fields present")


if __name__ == "__main__":
    print("Running Planner Agent Tests")
    test_prompt_loading()
    test_plan_success()
    test_plan_fallback()
    test_keyword_extraction()
    test_default_fields_added()
    print("\nAll planner agent tests passed!")
