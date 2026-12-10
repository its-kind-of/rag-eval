from src.retriever import load_store
from langsmith import traceable

class RerankingRetriver:
    def __init__(self, top_k=5):
        self.store = load_store()
        self.top_k = top_k

    @traceable(run_type="retriever", name="SimilarityRetriever")
    def invoke(self, query):
        return self.store.similarity_search(query, k=self.top_k)