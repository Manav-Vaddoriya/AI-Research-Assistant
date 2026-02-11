import arxiv
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, asdict
from config import config

# structured container for paper
@dataclass
class PaperMetadata:
    paper_id:str
    title:str
    authors:List[str]
    abstract:str
    year:str
    categories:List[str]
    pdf_url:str
    arxiv_url:str

    def to_dict(self):
        return asdict(self)

"""
Role of this agent is to take the keywords,
query arxiv and return structured paper metadata 
"""
class SearchAgent:
    def __init__(self):
        self.client = arxiv.Client()
    
    def search(
            self,
            keywords,
            max_results,
            sorting_criteria:arxiv.SortCriterion = arxiv.SortCriterion.Relevance
    ):
        # configure the maximum results
        max_results = max_results or config.DEFAULT_PAPERS_K

        # build the query that is to be asked
        query = self.query_builder(keywords)

        # create a arXiv search object
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=sorting_criteria,
            sort_order=arxiv.SortOrder.Descending
        )

        # store the seached papers
        papers = []
        try:
            for output in self.client.results(search):
                parsed_paper = self.parse_result(output)
                papers.append(parsed_paper)
        except Exception as e:
            print(f'Error searching arXiv: {e}')
        
        return papers
    
    
    def query_builder(self,keywords):
        """
        Convert keywords into an arXiv-compatible 
        search query.
        """
        terms = []
        for kw in keywords:
            # remove punctuation and special characters
            kw = kw.strip().replace('"', '').replace("'", "").replace("?", "")
            if kw and len(kw) > 1:
                terms.append(kw)
        
        """
        if we did not find any terms we 
        by default select machine learning
        """
        if not terms:
            return 'machine learning'
    
        query_parts = []
        for term in terms[:3]:
            temp_query = f'ti:{term} OR abs:{term}'
            query_parts.append(temp_query)
        
        query = " OR ".join(query_parts)
        print(f'arXiv query: {query}')
        return query

    def search_by_id(self,paper_ids):
        search = arxiv.Search(id_list=paper_ids)

        papers = []
        try:
            for output in self.client.results(search):
                parsed_paper = self.parse_result(output)
                papers.append(parsed_paper)
        except Exception as e:
            print(f'Error searching arXiv: {e}')
        
        return papers

    def parse_result(self,result:arxiv.Result):
        # extract paper id 
        paper_id = result.entry_id.split('/')[-1]
        
        # get publication year
        year = str(result.published.year) if result.published else "Unknown"

        return PaperMetadata(
            paper_id=paper_id,
            title=result.title,
            authors=[author.name for author in result.authors],
            abstract=result.summary,
            year=year,
            pdf_url=result.pdf_url,
            arxiv_url=result.entry_id,
            categories=list(result.categories)
        )
    
    def get_paper_metadata(self,papers):
        return [p.to_dict() for p in papers]
