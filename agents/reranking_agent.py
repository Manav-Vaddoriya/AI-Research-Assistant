import os
import json
from typing import Dict, Any, List
from utils.groq_client import groq_client
from config import config

class ReRankAgent:
    def __init__(self):
        self.rerank_prompt = self.load_prompt()
    
    def load_prompt(self):
        prompt_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "prompts",
            "rerank_prompt.txt"
        )
        with open(prompt_path,'r',encoding='utf-8') as f:
            return f.read()
    
    def rerank(self,chunks,query,top_k):
        if not chunks:
            return {
                'ranked_chunks':[],
                'filtered_out':[],
                'tokens_used':0
            }
        top_k = top_k or min(len(chunks),10)

        chunk_text = self.formatting_chunk(chunks)
        prompt = self.rerank_prompt.format(
            query=query,
            chunks = chunk_text
        )

        result = groq_client.complete_json(
            prompt=prompt,
            model = config.FAST_MODEL,
            temperature=0.1,
            max_tokens=2048
        )

        if result.get('parsed'):
            rerank_result = result['parsed']
            ranked_chunks = self.mapping_chunks(
                rerank_result.get('ranked_chunks',[]),
                chunks,
                top_k
            )

            return {
                'ranked_chunks':ranked_chunks,
                'filtered_out':rerank_result.get('filtered_out',[]),
                'summary':rerank_result.get('summary',''),
                'tokens_used':result.get('tokens_used',0),
                'latency':result.get('latency',0)
            }
        
        return {
            'ranked_chunks':chunks[:top_k],
            'filtered_out':[],
            'summary':'',
            'tokens_used':result.get('tokens_used',0),
            'latency':result.get('latency',0),
            'fallback':True
        }
    
    def formatting_chunk(self,chunks):
        formatted = []
        for i,chunk in enumerate(chunks):
            text = chunk['text'][:500] if len(chunk['text']) > 500 else chunk['text']
            formatted.append(
                f"[{chunk['chunk_id']}]\n"
                f"Paper: {chunk['paper_title']} ({chunk['year']})\n"
                f"Section: {chunk['section']}\n"
                f"Text: {text}"
            )
        return '\n--\n'.join(formatted)

    def mapping_chunks(self,ranked_items,original_chunks,top_k):
        chunk_lookup = {c["chunk_id"]: c for c in original_chunks}
        
        ranked_chunks = []
        for item in ranked_items[:top_k]:
            chunk_id = item.get("chunk_id")
            if chunk_id and chunk_id in chunk_lookup:
                chunk = chunk_lookup[chunk_id].copy()
                chunk["relevance_score"] = item.get("relevance_score", 0.5)
                chunk["rerank_reasoning"] = item.get("reasoning", "")
                ranked_chunks.append(chunk)
        
        # Sort by relevance score
        ranked_chunks.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        
        return ranked_chunks

    def batch_rerank(
        self,
        query: str,
        chunk_batches: List[List[Dict[str, Any]]],
        top_k_per_batch: int = 5
    ) -> List[Dict[str, Any]]:
        all_ranked = []
        
        for batch in chunk_batches:
            result = self.rerank(query, batch, top_k_per_batch)
            all_ranked.extend(result.get("ranked_chunks", []))
        
        # Sort by relevance score
        all_ranked.sort(key=lambda x: x.get("relevance_score", 0), reverse=True)
        
        return all_ranked