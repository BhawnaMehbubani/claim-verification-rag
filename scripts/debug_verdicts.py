from src.llm_client import LLMClient
from src.retrieval.retriever import build_hybrid
from src.generation.rag import RAGGenerator
from src.claims.extractor import ClaimExtractor
from src.verify.nli_verifier import NLIVerifier
from src.pipeline import ClaimVerificationPipeline

docs = {
    'd1': 'Rabindranath Tagore was born in Kolkata in 1861.',
    'd2': 'Tagore won the Nobel Prize in Literature in 1913.',
    'd3': 'Gitanjali is a collection of poems by Tagore, published in 1910.',
    'd4': 'Tagore wrote Jana Gana Mana, which became the national anthem of India.',
    'd5': 'Tagore founded the Visva-Bharati school at Santiniketan.',
    'd6': 'The Eiffel Tower is located in Paris, France.',
    'd7': 'Jadavpur University is located in Kolkata.',
    'd8': 'Python is a popular programming language.',
}

llm = LLMClient.from_config()
retriever = build_hybrid(docs)
verifier = NLIVerifier()
pipe = ClaimVerificationPipeline(RAGGenerator(retriever, llm), ClaimExtractor(llm),
                                 verifier, retriever)
result = pipe.run('Tell me about Rabindranath Tagore.')

for vd in result.verdicts:
    print(vd.label.value.upper(), '|', vd.claim.text)
    if vd.label.value == 'contradicted':
        texts = [e.text for e in vd.evidence]
        probs = verifier._probs(vd.claim.text, texts)
        sims = verifier._relevance(vd.claim.text, texts)
        for e, p, s in zip(vd.evidence, probs, sims):
            print(f"    {e.doc_id} relevance={s:.2f} entail={p['entailment']:.4f} "
                  f"contra={p['contradiction']:.4f} | {e.text[:55]}")
