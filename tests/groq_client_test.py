import sys
import os
import time
from utils.groq_client import groq_client


def test_basic_completion():
    print("\nTEST 1: Basic Completion")
    response = groq_client.complete(
        prompt="Explain what a diffusion model is in 2 sentences."
    )
    print("MODEL:", response["model"])
    print("LATENCY:", round(response["latency"], 2), "s")
    print("TOKENS:", response["tokens_used"])
    print("RESPONSE:", response["content"][:150], "...\n")


def test_json_mode():
    print("\nTEST 2: JSON Mode")
    prompt = """
    Return JSON with:
    name: a famous computer scientist
    field: their research field
    """
    response = groq_client.complete_json(prompt=prompt)

    print("RAW:", response["content"])
    print("PARSED:", response.get("parsed"))
    print("ERROR:", response.get("parse_error"))


def test_system_prompt():
    print("\nTEST 3: System Prompt")
    response = groq_client.complete(
        prompt="Introduce yourself",
        system_prompt="You are a pirate. Speak like a pirate."
    )
    print("RESPONSE:", response["content"])


def test_latency_average():
    print("\nTEST 4: Latency Benchmark")
    start = time.time()
    for _ in range(3):
        groq_client.complete(prompt="Summarize machine learning in one sentence.")
    avg_latency = (time.time() - start) / 3
    print("AVERAGE LATENCY:", round(avg_latency, 2), "s")

if __name__ == "__main__":
    print("Running Groq Client Integration Tests")
    test_basic_completion()
    test_json_mode()
    test_system_prompt()
    test_latency_average()
    print("\nAll tests completed.\n")
