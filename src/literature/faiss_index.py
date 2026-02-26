"""
FAISS-based vector index for large-scale abstract search.

Embeds abstracts using OpenAI text-embedding-3-small and indexes them
with FAISS IVF for fast approximate nearest-neighbor retrieval over
thousands of documents.
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import faiss
import pandas as pd
from openai import OpenAI

log = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "abstracts"
INDEX_PATH = DATA_DIR / "faiss.index"
META_PATH = DATA_DIR / "faiss_meta.json"
EMBED_MODEL = "text-embedding-3-small"
EMBED_DIM = 1536
BATCH_SIZE = 25


class AbstractSearchIndex:
    """FAISS index over PubMed abstracts for large-scale retrieval."""

    def __init__(self, client: Optional[OpenAI] = None):
        self.client = client or OpenAI(max_retries=2, timeout=30.0)
        self.index: Optional[faiss.Index] = None
        self.metadata: list[dict] = []
        self._load_or_build()

    def _load_or_build(self):
        if INDEX_PATH.exists() and META_PATH.exists():
            self.index = faiss.read_index(str(INDEX_PATH))
            with open(META_PATH, "r") as f:
                self.metadata = json.load(f)
            log.info(f"Loaded FAISS index: {self.index.ntotal} vectors, {len(self.metadata)} metadata entries")
            return

        from src.literature.pubmed_bulk import download_abstracts
        df = download_abstracts()
        self._build_index(df)

    def _embed_batch(self, texts: list[str], max_retries: int = 6) -> np.ndarray:
        truncated = [t[:6000] for t in texts]
        for attempt in range(max_retries):
            try:
                resp = self.client.embeddings.create(input=truncated, model=EMBED_MODEL)
                return np.array([e.embedding for e in resp.data], dtype=np.float32)
            except Exception as e:
                err_str = str(e).lower()
                if "rate_limit" in err_str or "429" in str(e) or "too many" in err_str:
                    wait = min(2 ** attempt + 2, 60)
                    log.warning(f"Rate limit hit, waiting {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("Max retries exceeded for embedding batch")

    def _build_index(self, df: pd.DataFrame):
        log.info(f"Building FAISS index from {len(df)} abstracts (batch_size={BATCH_SIZE})...")
        DATA_DIR.mkdir(parents=True, exist_ok=True)

        embeddings_cache = DATA_DIR / "embeddings.npy"
        meta_cache = DATA_DIR / "meta_cache.json"

        if embeddings_cache.exists() and meta_cache.exists():
            log.info("Loading cached embeddings from disk...")
            all_embeddings = np.load(str(embeddings_cache))
            with open(meta_cache, "r") as f:
                self.metadata = json.load(f)
            log.info(f"Loaded {all_embeddings.shape[0]} cached embeddings")
        else:
            all_embeddings_list = []
            self.metadata = []
            total_batches = (len(df) + BATCH_SIZE - 1) // BATCH_SIZE

            for batch_num, i in enumerate(range(0, len(df), BATCH_SIZE)):
                batch = df.iloc[i:i + BATCH_SIZE]
                texts = []
                batch_meta = []
                for _, row in batch.iterrows():
                    text = f"{row['title']}. {row['abstract'][:1500]}"
                    texts.append(text)
                    batch_meta.append({
                        "pmid": row["pmid"],
                        "title": row["title"],
                        "authors": row.get("authors", ""),
                        "journal": row.get("journal", ""),
                        "year": row.get("year", ""),
                        "doi": row.get("doi", ""),
                        "task": row.get("task", ""),
                        "abstract_preview": row["abstract"][:500],
                    })

                embeddings = self._embed_batch(texts)
                all_embeddings_list.append(embeddings)
                self.metadata.extend(batch_meta)

                if batch_num % 20 == 0:
                    log.info(f"  Embedded {i + len(batch)}/{len(df)} ({batch_num + 1}/{total_batches} batches)")

                time.sleep(1.5)

            all_embeddings = np.vstack(all_embeddings_list)
            np.save(str(embeddings_cache), all_embeddings)
            with open(meta_cache, "w") as f:
                json.dump(self.metadata, f)
            log.info(f"Saved {all_embeddings.shape[0]} embeddings to cache")

        log.info(f"All {all_embeddings.shape[0]} embeddings ready. Normalizing...")

        faiss.normalize_L2(all_embeddings)
        log.info("Building FAISS IndexFlatIP (exact search)...")

        self.index = faiss.IndexFlatIP(EMBED_DIM)
        self.index.add(all_embeddings)
        log.info(f"Index populated with {self.index.ntotal} vectors")

        faiss.write_index(self.index, str(INDEX_PATH))
        with open(META_PATH, "w") as f:
            json.dump(self.metadata, f)

        log.info(f"FAISS index built and saved: {self.index.ntotal} vectors")

    def search(
        self,
        query: str,
        task: Optional[str] = None,
        top_k: int = 20,
    ) -> list[dict]:
        """Search the abstract index. Returns top_k results with scores."""
        query_emb = self._embed_batch([query])
        faiss.normalize_L2(query_emb)

        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = 32

        k = min(top_k * 3, self.index.ntotal)
        scores, indices = self.index.search(query_emb, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            if task and meta.get("task") != task:
                continue
            results.append({
                **meta,
                "score": float(score),
            })
            if len(results) >= top_k:
                break

        return results

    def search_for_prediction(
        self,
        predicted_state: str,
        top_features: list[dict],
        task: str = "stress",
        top_k: int = 15,
    ) -> list[dict]:
        """Build a clinical query from prediction context and search."""
        feature_str = ", ".join(f.get("feature", "") for f in top_features[:5])
        task_context = {
            "stress": "physiological stress detection wearable sensors",
            "arrhythmia": "cardiac arrhythmia ECG classification",
            "respiratory": "respiratory rate monitoring PPG wearable",
        }
        context = task_context.get(task, task)
        query = f"{context} {predicted_state} {feature_str}"
        return self.search(query, task=task, top_k=top_k)
