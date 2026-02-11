import sys
import os
import numpy as np
from utils.embeddings import embedding_service


def test_model_loaded():
    print("\nTEST 1: Model Loading")
    model = embedding_service.model
    print("Model name:", model._first_module().auto_model.config._name_or_path)


def test_single_query_embedding():
    print("\nTEST 2: Single Query Embedding")
    vec = embedding_service.embed_query("What is machine learning?")
    print("Vector shape:", vec.shape)
    print("First 5 values:", vec[:5])


def test_multiple_document_embeddings():
    print("\nTEST 3: Multiple Document Embeddings")
    docs = [
        "Deep learning is a subset of machine learning.",
        "Transformers are used in NLP.",
        "Diffusion models generate images."
    ]
    vecs = embedding_service.embed_documents(docs)
    print("Matrix shape:", vecs.shape)
    print("First row sample:", vecs[0][:5])


def test_embedding_dimension():
    print("\nTEST 4: Embedding Dimension")
    dim = embedding_service.embedding_dim
    print("Embedding dimension:", dim)


def test_singleton_behavior():
    print("\nTEST 5: Singleton Behavior")
    from utils.embeddings import EmbeddingService
    another_instance = EmbeddingService()
    print("Same instance:", embedding_service is another_instance)


if __name__ == "__main__":
    print("Running Embedding Service Tests")
    test_model_loaded()
    test_single_query_embedding()
    test_multiple_document_embeddings()
    test_embedding_dimension()
    test_singleton_behavior()
    print("\nAll embedding tests completed.\n")
