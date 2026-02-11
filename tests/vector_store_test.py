import sys
import os
import numpy as np
from utils.vector_store import VectorStore, DocumentChunk
from utils.embeddings import embedding_service


# Mock embeddings so we don't use heavy model
def mock_embed_documents(texts):
    return np.random.rand(len(texts), 8).astype("float32")

def mock_embed_query(text):
    return np.random.rand(8).astype("float32")


embedding_service.embed_documents = mock_embed_documents
embedding_service.embed_query = mock_embed_query


def create_dummy_chunks():
    return [
        DocumentChunk("c1", "Deep learning for vision", "p1", "Paper 1", ["A"], "2023", "methods"),
        DocumentChunk("c2", "Transformers in NLP", "p1", "Paper 1", ["A"], "2023", "results"),
        DocumentChunk("c3", "Diffusion models for images", "p2", "Paper 2", ["B"], "2022", "methods"),
        DocumentChunk("c4", "Graph neural networks", "p3", "Paper 3", ["C"], "2021", "introduction"),
    ]


def test_add_chunks():
    print("\nTEST 1: Add Chunks")
    vs = VectorStore()
    chunks = create_dummy_chunks()
    vs.add_chunks(chunks)

    assert vs.index.ntotal == len(chunks)
    assert len(vs.chunks) == len(chunks)
    print("Chunks added successfully")


def test_search_basic():
    print("\nTEST 2: Basic Search")
    vs = VectorStore()
    vs.add_chunks(create_dummy_chunks())

    results = vs.search(top_k=2, query="AI models", paper_filter=None, section_filter=None)
    assert len(results) == 2
    print('AI Models')
    print(results)
    print("Search returns top_k results")


def test_filter_by_paper():
    print("\nTEST 3: Paper Filter")
    vs = VectorStore()
    vs.add_chunks(create_dummy_chunks())

    results = vs.search(top_k=5, query="AI", paper_filter=["p1"], section_filter=None)
    assert all(chunk.paper_id == "p1" for chunk, _ in results)
    print(results)
    print("Paper filter works")


def test_filter_by_section():
    print("\nTEST 4: Section Filter")
    vs = VectorStore()
    vs.add_chunks(create_dummy_chunks())

    results = vs.search(top_k=5, query="AI", paper_filter=None, section_filter=["methods"])
    assert all(chunk.section == "methods" for chunk, _ in results)
    print(results)
    print("Section filter works")


def test_get_chunk_by_id():
    print("\nTEST 5: Get Chunk by ID")
    vs = VectorStore()
    chunks = create_dummy_chunks()
    vs.add_chunks(chunks)

    chunk = vs.get_chunk_by_id("c2")
    assert chunk.text == "Transformers in NLP"
    print(chunk)
    print("Chunk retrieval by ID works")


def test_stats_and_clear():
    print("\nTEST 6: Stats & Clear")
    vs = VectorStore()
    vs.add_chunks(create_dummy_chunks())

    stats = vs.stats()
    assert stats["total_chunks"] == 4
    assert stats["total_papers"] == 3

    vs.clear()
    assert vs.index is None
    assert vs.chunks == []
    print("Stats and clear work")


if __name__ == "__main__":
    print("Running Vector Store Tests")
    test_add_chunks()
    test_search_basic()
    test_filter_by_paper()
    test_filter_by_section()
    test_get_chunk_by_id()
    test_stats_and_clear()
    print("\nAll vector store tests passed!")
