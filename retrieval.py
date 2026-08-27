import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

class HybridRetriever:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.encoder = SentenceTransformer(model_name)
        self.documents = []
        self.corpus_embeddings = None
        self.bm25 = None

    def index_documents(self, docs):
        self.documents = docs
        self.corpus_embeddings = self.encoder.encode(docs, convert_to_numpy=True)
        tokenized_corpus = [doc.lower().split(" ") for doc in docs]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def _dense_search(self, query, top_k=10):
        q_emb = self.encoder.encode([query], convert_to_numpy=True)[0]
        scores = np.dot(self.corpus_embeddings, q_emb) / (
            np.linalg.norm(self.corpus_embeddings, axis=1) * np.linalg.norm(q_emb)
        )
        return np.argsort(scores)[::-1][:top_k]

    def _sparse_search(self, query, top_k=10):
        tokenized_query = query.lower().split(" ")
        scores = self.bm25.get_scores(tokenized_query)
        return np.argsort(scores)[::-1][:top_k]

    def rrf_search(self, query, top_k=3, rrf_k=60):
        dense_ranks = self._dense_search(query, top_k=top_k * 2)
        sparse_ranks = self._sparse_search(query, top_k=top_k * 2)

        rrf_scores = {}
        for rank, idx in enumerate(dense_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))
        for rank, idx in enumerate(sparse_ranks):
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (rrf_k + rank + 1))

        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
        return [self.documents[idx] for idx in sorted_indices]
