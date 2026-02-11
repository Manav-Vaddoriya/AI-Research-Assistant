import sys
import os
from types import SimpleNamespace
from agents.search_agent import PaperMetadata, SearchAgent


# Create a fake arXiv result object
def mock_arxiv_result():
    return SimpleNamespace(
        entry_id="http://arxiv.org/abs/1234.5678v1",
        title="Test Paper on AI",
        summary="This paper studies AI methods.",
        authors=[SimpleNamespace(name="Alice"), SimpleNamespace(name="Bob")],
        published=SimpleNamespace(year=2023),
        pdf_url="http://arxiv.org/pdf/1234.5678v1.pdf",
        categories=["cs.AI"]
    )


def test_query_builder():
    print("\nTEST 1: Query Builder")

    agent = SearchAgent()
    query = agent.query_builder(["deep learning", "vision"])
    assert "ti:deep learning" in query
    assert "abs:vision" in query
    print("Query builder works")


def test_parse_result():
    print("\nTEST 2: Parse Result")

    agent = SearchAgent()
    result = agent.parse_result(mock_arxiv_result())

    assert isinstance(result, PaperMetadata)
    assert result.paper_id == "1234.5678v1"
    assert result.title == "Test Paper on AI"
    assert result.year == "2023"
    print("Result parsing works")


def test_search_mocked():
    print("\nTEST 3: Search with Mocked arXiv")

    agent = SearchAgent()

    # Mock the client.results() method
    def mock_results(search):
        return [mock_arxiv_result(), mock_arxiv_result()]

    agent.client.results = mock_results

    papers = agent.search(["AI"], max_results=2, sorting_criteria=None)
    assert len(papers) == 2
    assert all(isinstance(p, PaperMetadata) for p in papers)
    print("Search works with mocked results")


def test_search_by_id_mocked():
    print("\nTEST 4: Search by ID")

    agent = SearchAgent()

    def mock_results(search):
        return [mock_arxiv_result()]

    agent.client.results = mock_results

    papers = agent.search_by_id(["1234.5678"])
    assert len(papers) == 1
    print("Search by ID works")


def test_get_paper_metadata():
    print("\nTEST 5: Metadata Conversion")

    agent = SearchAgent()
    papers = [agent.parse_result(mock_arxiv_result())]
    metadata = agent.get_paper_metadata(papers)

    assert isinstance(metadata, list)
    assert isinstance(metadata[0], dict)
    assert metadata[0]["title"] == "Test Paper on AI"
    print("Metadata conversion works")


if __name__ == "__main__":
    print("Running Search Agent Tests")
    test_query_builder()
    test_parse_result()
    test_search_mocked()
    test_search_by_id_mocked()
    test_get_paper_metadata()
    print("\nAll Search Agent tests passed!")
