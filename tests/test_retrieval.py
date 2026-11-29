from src.retrieval.retriever import BM25Retriever, HybridRetriever
from src.schemas import Evidence

DOCS = {
    "d1": "Rabindranath Tagore won the Nobel Prize in Literature in 1913.",
    "d2": "Gitanjali is a collection of poems by Tagore.",
    "d3": "The Eiffel Tower is located in Paris, France.",
    "d4": "Mount Everest is the highest mountain above sea level.",
    "d5": "Jadavpur University is located in Kolkata.",
    "d6": "Python is a popular programming language.",
}


def test_bm25_finds_relevant_doc():
    r = BM25Retriever(DOCS)
    assert r.search("Nobel Prize Tagore", k=1)[0].doc_id == "d1"


class FakeRetriever:
    def __init__(self, ids):
        self.ids = ids

    def search(self, query, k=5):
        return [Evidence(i, DOCS[i], 0.0) for i in self.ids][:k]


def test_rrf_rewards_agreement():
    # d1 and d2 appear in both rankings, so they should win.
    hybrid = HybridRetriever([
        FakeRetriever(["d1", "d2", "d3"]),
        FakeRetriever(["d2", "d1", "d4"]),
    ])
    top = [e.doc_id for e in hybrid.search("anything", k=2)]
    assert set(top) == {"d1", "d2"}