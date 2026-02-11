import uuid
from typing import List
from agents.search_agent import PaperMetadata
from utils.vector_store import DocumentChunk, VectorStore
from utils.pdf_utils import pdf_processor


class IngestionAgent:
    """
    Agent responsible for downloading and processing research papers
    """

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def ingest_paper(self, paper: PaperMetadata):
        _, raw_chunks = pdf_processor.process_paper(
            url=paper.pdf_url,
            paper_id=paper.paper_id,
        )

        # Fallback to abstract
        if not raw_chunks:
            raw_chunks = [{
                "text": paper.abstract,
                "section": "abstract"
            }]

        chunks = []
        for i, chunk_data in enumerate(raw_chunks):
            text = chunk_data.get("text", "").strip()
            if len(text) < 50:
                continue

            chunk = DocumentChunk(
                chunk_id=f"{paper.paper_id}_chunk_{i}",
                text=text,
                paper_id=paper.paper_id,
                paper_title=paper.title,
                authors=paper.authors,
                year=paper.year,
                section=chunk_data.get("section", "body"),
                metadata={
                    "pdf_url": paper.pdf_url,
                    "arxiv_url": paper.arxiv_url,
                    "categories": paper.categories
                }
            )
            chunks.append(chunk)

        return chunks

    def ingest_multiple_papers(self, papers: List[PaperMetadata], add_to_store=True):
        all_chunks = []
        paper_processed = 0
        papers_failed = []

        for paper in papers:
            try:
                chunks = self.ingest_paper(paper)
                if chunks:
                    all_chunks.extend(chunks)
                    paper_processed += 1
            except Exception as e:
                print(f"Error ingesting paper {paper.paper_id}: {e}")
                papers_failed.append({
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "error": str(e)
                })

        if add_to_store and all_chunks:
            self.vector_store.add_chunks(all_chunks)

        return {
            "papers_processed": paper_processed,
            "papers_failed": len(papers_failed),
            "failed_papers": papers_failed,
            "total_chunks": len(all_chunks),
            "chunks_by_section": self.count_by_section(all_chunks)
        }

    def count_by_section(self, chunks: List[DocumentChunk]):
        count = {}
        for chunk in chunks:
            count[chunk.section] = count.get(chunk.section, 0) + 1
        return count

    def clear(self):
        self.vector_store.clear()

    def get_vector_store(self):
        return self.vector_store
