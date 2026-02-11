import os
from typing import Dict, List, Optional
from utils.groq_client import groq_client
from config import config

class PlannerAgent:
    def __init__(self):
        self.prompt = self.load_prompt()
    
    def load_prompt(self):
        # get the path of the prompt file
        prompt_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "prompts",
            "planner_prompt.txt"
        )

        with open(prompt_path,'r',encoding='utf-8') as f:
            return f.read()
    
    def plan(self,query):
        # format the prompt 
        prompt = self.prompt.format(query=query)

        # get the response from the LLM
        response = groq_client.complete_json(
            prompt=prompt,
            model = config.FAST_MODEL,
            temperature=0.1,
            max_tokens=1024
        )

        if response.get("parsed"):
            plan = response['parsed']
            plan.setdefault('intent',query)
            plan.setdefault('sub_questions',[query])
            plan.setdefault('keywords',self.extract_keywords(query))
            plan.setdefault("papers_k", config.DEFAULT_PAPERS_K)
            plan.setdefault("needs_iteration", False)
            
            plan["tokens_used"] = response.get("tokens_used", 0)
            plan["latency"] = response.get("latency", 0)
            
            return plan
        
        # if the parsing fails
        return {
            "intent": query,
            "sub_questions": [query],
            "keywords": self.extract_keywords(query),
            "papers_k": config.DEFAULT_PAPERS_K,
            "needs_iteration": False,
            "reasoning": "Fallback plan due to parsing error",
            "tokens_used": response.get("tokens_used", 0),
            "latency": response.get("latency", 0)
        }
    
    def extract_keywords(self,query):  
        stopwords = {
            "what", "how", "why", "when", "where", "which", "who",
            "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did",
            "a", "an", "the", "and", "or", "but", "in", "on", "at",
            "to", "for", "of", "with", "by", "from", "as", "into",
            "about", "between", "through", "during", "before", "after",
            "can", "could", "should", "would", "may", "might", "must"
        }
        
        words = query.lower().split()
        keywords = [w for w in words if w not in stopwords and len(w) > 2]
            
        return keywords[:5] if keywords else [query]


planning_agent = PlannerAgent()