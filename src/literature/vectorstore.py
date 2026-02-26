"""
Vector store for literature retrieval.

Two-tier retrieval:
  1. Paper-level collection — one embedding per paper (title + key findings + abstract).
  2. Chunk-level collection — multiple embeddings per paper (abstract, TLDR, individual
     findings, holistic passages). Matched chunks boost their parent paper and provide
     verbatim evidence passages to the LLM.

Uses ChromaDB with OpenAI embeddings (text-embedding-3-small).
"""

import json
import logging
from pathlib import Path

import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CORPUS_PATH = PROJECT_ROOT / "data" / "literature" / "corpus.json"
CHROMA_DIR = PROJECT_ROOT / "data" / "literature" / "chroma_db"
FULLTEXT_CACHE = PROJECT_ROOT / "data" / "literature" / "fulltext" / "fulltext_cache.json"


class LiteratureStore:
    """Embeds and retrieves medical literature for the explanation engine."""

    def __init__(self):
        self.openai = OpenAI()
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.paper_collection = self.client.get_or_create_collection(
            name="stress_literature",
            metadata={"hnsw:space": "cosine"},
        )
        self.chunk_collection = self.client.get_or_create_collection(
            name="literature_chunks",
            metadata={"hnsw:space": "cosine"},
        )
        self._corpus_cache = None
        self._chunks_cache = None

    @property
    def corpus(self) -> list[dict]:
        if self._corpus_cache is None:
            with open(CORPUS_PATH) as f:
                self._corpus_cache = json.load(f)
        return self._corpus_cache

    @property
    def chunks(self) -> list[dict]:
        if self._chunks_cache is None:
            if FULLTEXT_CACHE.exists():
                with open(FULLTEXT_CACHE) as f:
                    data = json.load(f)
                self._chunks_cache = data.get("all_chunks", [])
            else:
                self._chunks_cache = []
        return self._chunks_cache

    def _embed(self, texts: list[str]) -> list[list[float]]:
        resp = self.openai.embeddings.create(
            model="text-embedding-3-small",
            input=texts,
        )
        return [item.embedding for item in resp.data]

    def _embed_batched(self, texts: list[str], batch_size: int = 50) -> list[list[float]]:
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            all_embeddings.extend(self._embed(batch))
        return all_embeddings

    def index_corpus(self):
        """Embed and index papers + chunks. Idempotent."""
        self._index_papers()
        self._index_chunks()

    def _index_papers(self):
        existing = self.paper_collection.count()
        if existing >= len(self.corpus):
            log.info(f"Paper collection already has {existing} documents. Skipping.")
            return

        log.info(f"Indexing {len(self.corpus)} papers into ChromaDB...")
        texts = [p["embedding_text"] for p in self.corpus]
        embeddings = self._embed_batched(texts)

        ids = [p["pmid"] for p in self.corpus]
        metadatas = [
            {
                "pmid": p["pmid"],
                "citation_key": p["citation_key"],
                "short_citation": p["short_citation"],
                "title": p["title"],
                "authors": p["authors"],
                "year": p["year"],
                "journal": p["journal"],
                "relevant_features": ",".join(p["relevant_features"]),
            }
            for p in self.corpus
        ]

        self.paper_collection.add(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas,
        )
        log.info(f"  Indexed {len(ids)} papers.")

    def _index_chunks(self):
        if not self.chunks:
            log.info("No chunks to index (run fulltext.py first to generate chunks).")
            return

        existing = self.chunk_collection.count()
        if existing >= len(self.chunks):
            log.info(f"Chunk collection already has {existing} documents. Skipping.")
            return

        log.info(f"Indexing {len(self.chunks)} chunks into ChromaDB...")
        texts = [c["text"] for c in self.chunks]
        embeddings = self._embed_batched(texts)

        ids = [c["chunk_id"] for c in self.chunks]
        metadatas = [
            {
                "pmid": c["pmid"],
                "citation_key": c["citation_key"],
                "title": c["title"],
                "task": c.get("task", "stress"),
                "chunk_type": c["chunk_type"],
            }
            for c in self.chunks
        ]

        self.chunk_collection.add(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas,
        )
        log.info(f"  Indexed {len(ids)} chunks.")

    def retrieve(
        self,
        predicted_state: str,
        top_features: list[dict],
        n_results: int = 6,
        task: str = "stress",
    ) -> list[dict]:
        """
        Two-tier retrieval: paper-level + chunk-level search, merged by parent paper.

        Returns papers enriched with matched_passages — verbatim text from the most
        relevant chunks for each paper.
        """
        feature_names = {f["feature"] for f in top_features[:5]}

        feature_descriptions = []
        for f in top_features[:5]:
            name = f["feature"]
            z = f["z_score"]
            direction = "elevated" if z > 0.5 else "reduced" if z < -0.5 else "normal"
            feature_descriptions.append(f"{direction} {name}")

        task_context = {
            "stress": "stress detection wearable sensors physiological biomarkers heart rate variability electrodermal activity",
            "arrhythmia": "cardiac arrhythmia ECG heartbeat classification ventricular supraventricular ectopic beat",
            "respiratory": "respiratory rate monitoring PPG photoplethysmogram tachypnea bradypnea respiratory distress clinical deterioration",
        }

        query = (
            f"Physiological state: {predicted_state}. "
            f"Key observations: {', '.join(feature_descriptions)}. "
            f"{task_context.get(task, task_context['stress'])}"
        )

        query_embedding = self._embed([query])[0]

        # --- Tier 1: Paper-level search ---
        paper_fetch_n = min(n_results + 8, self.paper_collection.count())
        paper_results = self.paper_collection.query(
            query_embeddings=[query_embedding],
            n_results=paper_fetch_n,
        )

        paper_scores = {}
        for i, pmid in enumerate(paper_results["ids"][0]):
            paper_scores[pmid] = paper_results["distances"][0][i] if paper_results["distances"] else 1.0

        # --- Tier 2: Chunk-level search ---
        chunk_hits = {}  # pmid → list of (distance, text, chunk_type)
        if self.chunk_collection.count() > 0:
            chunk_fetch_n = min(n_results * 4, self.chunk_collection.count())
            chunk_results = self.chunk_collection.query(
                query_embeddings=[query_embedding],
                n_results=chunk_fetch_n,
            )

            for i, chunk_id in enumerate(chunk_results["ids"][0]):
                meta = chunk_results["metadatas"][0][i]
                pmid = meta["pmid"]
                dist = chunk_results["distances"][0][i] if chunk_results["distances"] else 1.0
                doc_text = chunk_results["documents"][0][i] if chunk_results["documents"] else ""

                if pmid not in chunk_hits:
                    chunk_hits[pmid] = []
                chunk_hits[pmid].append({
                    "distance": dist,
                    "text": doc_text[:500],
                    "chunk_type": meta.get("chunk_type", "unknown"),
                })

                # Boost parent paper score if it wasn't in paper results
                if pmid not in paper_scores:
                    paper_scores[pmid] = dist + 0.1

        # --- Merge and score ---
        candidates = []
        for paper in self.corpus:
            pmid = paper["pmid"]
            if pmid not in paper_scores and pmid not in chunk_hits:
                continue

            semantic_dist = paper_scores.get(pmid, 1.5)
            paper_features = set(paper["relevant_features"])
            feature_overlap = len(feature_names & paper_features)

            paper_task = paper.get("task", "stress")
            task_bonus = -0.3 if paper_task == task else 0.1

            # Chunk boost: if chunks from this paper matched, reduce score
            chunk_bonus = 0
            matched_passages = []
            if pmid in chunk_hits:
                hits = sorted(chunk_hits[pmid], key=lambda x: x["distance"])
                best_chunk_dist = hits[0]["distance"]
                chunk_bonus = -0.15 * min(len(hits), 3)
                matched_passages = hits[:2]

            combined_score = semantic_dist + task_bonus + chunk_bonus - (feature_overlap * 0.15)

            candidates.append({
                "pmid": paper["pmid"],
                "citation_key": paper["citation_key"],
                "short_citation": paper["short_citation"],
                "title": paper["title"],
                "authors": paper["authors"],
                "year": paper["year"],
                "journal": paper["journal"],
                "key_findings": paper["key_findings"],
                "relevant_features": paper["relevant_features"],
                "task": paper_task,
                "distance": semantic_dist,
                "feature_overlap": feature_overlap,
                "combined_score": combined_score,
                "matched_passages": matched_passages,
            })

        candidates.sort(key=lambda x: x["combined_score"])
        return candidates[:n_results]


def build_and_index() -> LiteratureStore:
    """Convenience: build corpus, fetch full text, create store, index."""
    from src.literature.corpus import build_corpus
    from src.literature.fulltext import fetch_all_fulltext
    corpus = build_corpus()
    fetch_all_fulltext(corpus)
    store = LiteratureStore()
    store.index_corpus()
    return store


if __name__ == "__main__":
    store = build_and_index()
    print(f"\nPapers: {store.paper_collection.count()}, Chunks: {store.chunk_collection.count()}")
    print(f"\nTest retrieval for 'stress' prediction:")
    results = store.retrieve(
        predicted_state="stress",
        top_features=[
            {"feature": "hr_mean", "z_score": 1.5},
            {"feature": "eda_mean", "z_score": 2.0},
            {"feature": "rmssd", "z_score": -1.8},
        ],
    )
    for r in results:
        passages = len(r.get("matched_passages", []))
        print(f"  {r['short_citation']:40s}  score={r['combined_score']:.3f}  passages={passages}  {r['title'][:50]}")
