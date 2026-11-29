import re
from typing import Dict, List

import numpy as np
from rank_bm25 import BM25Okapi

from src.schemas import Evidence


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Keyword search."""

    def __init__(self, docs: Dict[str, str]):
        self.ids = list(docs.keys())
        self.texts = [docs[i] for i in self.ids]
        self.bm25 = BM25Okapi([tokenize(t) for t in self.texts])

    def search(self, query: str, k: int = 5) -> List[Evidence]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [Evidence(self.ids[i], self.texts[i], float(scores[i])) for i in top]


class DenseRetriever:
    """Meaning-based search using sentence embeddings."""

    def __init__(self, docs: Dict[str, str],
                 model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.ids = list(docs.keys())
        self.texts = [docs[i] for i in self.ids]
        self.model = SentenceTransformer(model_name)
        self.emb = self.model.encode(
            self.texts, normalize_embeddings=True, show_progress_bar=False)

    def search(self, query: str, k: int = 5) -> List[Evidence]:
        q = self.model.encode([query], normalize_embeddings=True)[0]
        scores = self.emb @ q  # cosine similarity (vectors are normalized)
        top = np.argsort(scores)[::-1][:k]
        return [Evidence(self.ids[i], self.texts[i], float(scores[i])) for i in top]


class HybridRetriever:
    """Merges several retrievers with Reciprocal Rank Fusion (RRF)."""

    def __init__(self, retrievers: list, rrf_k: int = 60, pool: int = 20):
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.pool = pool

    def search(self, query: str, k: int = 5) -> List[Evidence]:
        fused: Dict[str, float] = {}
        texts: Dict[str, str] = {}
        for retriever in self.retrievers:
            for rank, ev in enumerate(retriever.search(query, self.pool), start=1):
                fused[ev.doc_id] = fused.get(ev.doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
                texts[ev.doc_id] = ev.text
        ranked = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [Evidence(d, texts[d], s) for d, s in ranked]


def build_hybrid(docs: Dict[str, str]) -> HybridRetriever:
    return HybridRetriever([BM25Retriever(docs), DenseRetriever(docs)])