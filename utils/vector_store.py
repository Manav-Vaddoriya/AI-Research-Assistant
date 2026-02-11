from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from dataclasses import dataclass, field
from utils.embeddings import embedding_service

@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    paper_id: str
    paper_title: str
    authors: List[str]
    year: str
    section: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)

class VectorStore:
    def __init__(self):
        self.index = None
        self.chunks = []
        self.chunks_id_to_idx = {}
        self.is_initialized = False
    
    def add_chunks(self,chunks):
        # generate embeddings 
        text = [chunk.text for chunk in chunks]
        embeddings = embedding_service.embed_documents(text)

        # normalize the embeddings
        faiss.normalize_L2(embeddings) 

        # initialize the index if required
        if self.is_initialized == False:
            dim = embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)
            self.is_initialized = True
        
        st_idx = len(self.chunks)
        self.index.add(embeddings)

        for i,chunk in enumerate(chunks):
            self.chunks.append(chunk)
            self.chunks_id_to_idx[chunk.chunk_id] = st_idx + i
        
    def get_chunk_by_id(self,chunk_id):
        idx = self.chunks_id_to_idx.get(chunk_id)
        if idx is not None:
            return self.chunks[idx]
        return None
    
    def get_papers(self):
        papers = {}
        for chunks in self.chunks:
            if chunks.paper_id not in papers:
                papers[chunks.paper_id] = {
                    'paper_id':chunks.paper_id,
                    'title' : chunks.paper_title,
                    'authors' : chunks.authors,
                    'year' : chunks.year,
                    'chunk_count' : 0
                }
            
            papers[chunks.paper_id]['chunk_count'] += 1
        return list(papers.values())
    
    def clear(self):
        self.index = None
        self.chunks = []
        self.chunks_id_to_idx = {}
        self.is_initialized = False
    
    def stats(self):
        papers = self.get_papers()
        return {
            'total_chunks' : len(self.chunks),
            'total_papers' : len(papers),
            'papers' : papers
        }

    def search(
        self,
        query,
        top_k,
        paper_filter=None,
        section_filter=None,
    ):
        # if the vector DB is not iniialized
        if self.is_initialized == False or self.index.ntotal == 0:
            return []

        query_embedding = embedding_service.embed_query(query)
        query_embedding = query_embedding.reshape(1,-1)
        faiss.normalize_L2(query_embedding)

        search_k = min(top_k * 3, self.index.ntotal) if (paper_filter or section_filter) else min(top_k, self.index.ntotal)
        
        scores, indices = self.index.search(query_embedding, search_k)        
        
        results = []
        for score,idx in zip(scores[0],indices[0]):
            if idx == -1:
                continue

            chunk = self.chunks[idx]

            # apply filters
            if paper_filter and chunk.paper_id not in paper_filter:
                continue
            if section_filter and chunk.section not in section_filter:
                continue

            results.append((chunk,float(score)))
            if len(results) >= top_k:
                break
        
        return results

vector_store = VectorStore()