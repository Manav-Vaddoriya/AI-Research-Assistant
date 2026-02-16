from typing import Dict, List, Optional
from utils.vector_store import VectorStore, DocumentChunk
from config import config

class RetrievalAgent:
    def __init__(self,vector_store:VectorStore):
        self.vector_store = vector_store
    
    def retrieve(
            self,
            query,
            top_k=None,
            paper_filter=None,
            section_filter=None,
            min_score=0
        ):
        top_k = top_k or config.DEFAULT_PAPERS_K

        # search in vector store 
        results = self.vector_store.search(
            query = query,
            top_k = top_k,
            paper_filter = paper_filter,
            section_filter = section_filter
        )

        formatted_results = []
        min_score = min_score if min_score is not None else -1.0
        
        for chunk,score in results:
            if score >= min_score:
                document = {
                    'chunk_id':chunk.chunk_id,
                    'text':chunk.text,
                    'paper_id':chunk.paper_id,
                    'paper_title':chunk.paper_title,
                    'authors':chunk.authors,
                    'year':chunk.year,
                    'section':chunk.section,
                    'score':score,
                    'metadata':chunk.metadata
                }
                formatted_results.append(document)

        return formatted_results
    
    def retrieve_by_section(
            self,
            query,
            sections,
            top_k_per_section = 3
    ):
        results_by_section = {}
        for section in sections:
            output = self.retrieve(
                query=query,
                top_k=top_k_per_section,
                section_filter=[section]
            )

            results_by_section.append(output)
        
        return results_by_section
    
    def get_store_stats(self):
        return self.vector_store.stats()
    
    def format_chunk(self,chunk):
        authors_str = ", ".join(chunk['authors'][:3])
        if len(chunk['authors']) > 3:
            authors_str += " et al."

        return f"""
        [Source: {chunk["paper_title"]} ({chunk["year"]})]
        [Authors: {authors_str}]
        [Section: {chunk["section"]}]

        {chunk["text"]}
        """
    
    def get_context_for_reasoning(
        self,
        chunks,
        max_tokens = 6000
    ) -> str:
        
        max_chars = max_tokens * 4
        
        context_parts = []
        current_length = 0
        
        for chunk in chunks:
            chunk_text = self.format_chunk(chunk)
            chunk_len = len(chunk_text)
            
            if current_length + chunk_len > max_chars:
                break
            
            context_parts.append(chunk_text)
            current_length += chunk_len
        
        return "\n\n---\n\n".join(context_parts)


