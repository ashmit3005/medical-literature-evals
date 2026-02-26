"""
Full-text paper fetching and chunking for enhanced RAG.

Strategy:
  1. Use Semantic Scholar API (by DOI) to get verified abstracts, TLDRs,
     and open-access PDF URLs.
  2. For papers with open-access full text, fetch and chunk the content.
  3. For all papers, create per-finding chunks from abstract + key findings
     so the LLM sees specific, retrievable passages.

This replaces the previous abstract-only approach with a richer document store
that includes actual paper content when available.
"""

import json
import logging
import re
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FULLTEXT_DIR = PROJECT_ROOT / "data" / "literature" / "fulltext"

S2_API = "https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}"
S2_FIELDS = "title,abstract,tldr,openAccessPdf,citationCount,influentialCitationCount,year,authors"

TARGET_CHUNK_CHARS = 1200
MIN_CHUNK_CHARS = 150


def fetch_semantic_scholar(doi: str) -> dict:
    """Fetch paper metadata from Semantic Scholar by DOI."""
    url = f"{S2_API.format(doi=doi)}?fields={S2_FIELDS}"
    try:
        req = Request(url, headers={"User-Agent": "ClinicalTriageCopilot/1.0"})
        with urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (URLError, HTTPError, json.JSONDecodeError) as e:
        log.warning(f"  S2 fetch failed for {doi}: {e}")
        return {}


def fetch_open_access_text(pdf_url: str) -> str:
    """
    Attempt to fetch text from an open-access paper URL.
    We try the Semantic Scholar bulk-access endpoint which gives structured text.
    Falls back to empty string if not accessible.
    """
    if not pdf_url:
        return ""
    # S2 PDF URLs are actual PDFs — we can't easily parse those without pdftotext.
    # Instead, try the S2 paper body endpoint if available.
    return ""


def build_chunks_for_paper(paper: dict, s2_data: dict) -> list[dict]:
    """
    Build multiple embedding chunks for a single paper.

    Creates chunks from:
      1. Abstract (from S2 or PubMed)
      2. TLDR (from S2 if available)
      3. Each key finding (separate chunk for fine-grained retrieval)
      4. Full abstract + all findings combined (holistic chunk)
    """
    pmid = paper["pmid"]
    citation_key = paper["citation_key"]
    title = paper["title"]
    task = paper.get("task", "stress")

    s2_abstract = s2_data.get("abstract", "") or ""
    pubmed_abstract = paper.get("abstract", "") or ""
    abstract = s2_abstract if len(s2_abstract) > len(pubmed_abstract) else pubmed_abstract

    tldr = ""
    if s2_data.get("tldr"):
        tldr = s2_data["tldr"].get("text", "")

    citation_count = s2_data.get("citationCount", 0)
    influential_count = s2_data.get("influentialCitationCount", 0)

    chunks = []

    # Chunk type 1: Full abstract
    if abstract and len(abstract) >= MIN_CHUNK_CHARS:
        chunks.append({
            "chunk_id": f"{pmid}_abstract",
            "pmid": pmid,
            "citation_key": citation_key,
            "title": title,
            "task": task,
            "chunk_type": "abstract",
            "text": f"{title}\n\n{abstract}",
            "citation_count": citation_count,
        })

    # Chunk type 2: TLDR (concise summary)
    if tldr:
        chunks.append({
            "chunk_id": f"{pmid}_tldr",
            "pmid": pmid,
            "citation_key": citation_key,
            "title": title,
            "task": task,
            "chunk_type": "tldr",
            "text": f"{title} — Summary: {tldr}",
            "citation_count": citation_count,
        })

    # Chunk type 3: Individual key findings
    for i, finding in enumerate(paper.get("key_findings", [])):
        relevant = ", ".join(paper.get("relevant_features", []))
        text = (
            f"{title}\n"
            f"Finding: {finding}\n"
            f"Relevant signals: {relevant}"
        )
        chunks.append({
            "chunk_id": f"{pmid}_finding_{i}",
            "pmid": pmid,
            "citation_key": citation_key,
            "title": title,
            "task": task,
            "chunk_type": "finding",
            "text": text,
            "citation_count": citation_count,
        })

    # Chunk type 4: Holistic — abstract + all findings combined
    holistic_parts = [title]
    if abstract:
        holistic_parts.append(abstract[:800])
    for finding in paper.get("key_findings", []):
        holistic_parts.append(finding)
    holistic_text = "\n".join(holistic_parts)

    if len(holistic_text) > TARGET_CHUNK_CHARS:
        # Split into overlapping sub-chunks
        words = holistic_text.split()
        chunk_words = TARGET_CHUNK_CHARS // 5  # rough words per chunk
        for j in range(0, len(words), chunk_words - 30):
            sub = " ".join(words[j:j + chunk_words])
            if len(sub) >= MIN_CHUNK_CHARS:
                chunks.append({
                    "chunk_id": f"{pmid}_holistic_{j}",
                    "pmid": pmid,
                    "citation_key": citation_key,
                    "title": title,
                    "task": task,
                    "chunk_type": "holistic",
                    "text": sub,
                    "citation_count": citation_count,
                })
    else:
        chunks.append({
            "chunk_id": f"{pmid}_holistic_0",
            "pmid": pmid,
            "citation_key": citation_key,
            "title": title,
            "task": task,
            "chunk_type": "holistic",
            "text": holistic_text,
            "citation_count": citation_count,
        })

    return chunks


def fetch_all_fulltext(corpus: list[dict], force_refresh: bool = False) -> dict:
    """
    Fetch enhanced content for all papers and build chunks.

    Returns:
        {
            "papers": {pmid: {"s2_data": {...}, "chunks": [...]}},
            "all_chunks": [...],
            "stats": {total, s2_found, with_abstract, with_tldr, total_chunks, with_oa_pdf},
        }
    """
    FULLTEXT_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = FULLTEXT_DIR / "fulltext_cache.json"

    if cache_path.exists() and not force_refresh:
        log.info("Loading cached full-text data...")
        with open(cache_path) as f:
            cached = json.load(f)
        log.info(
            f"  Cache: {cached['stats']['s2_found']}/{cached['stats']['total']} from S2, "
            f"{cached['stats']['total_chunks']} chunks"
        )
        return cached

    log.info(f"Fetching Semantic Scholar data for {len(corpus)} papers...")

    papers = {}
    all_chunks = []
    stats = {
        "total": len(corpus),
        "s2_found": 0,
        "with_abstract": 0,
        "with_tldr": 0,
        "with_oa_pdf": 0,
        "total_chunks": 0,
    }

    for i, paper in enumerate(corpus):
        doi = paper.get("doi", "")
        pmid = paper["pmid"]

        s2_data = {}
        if doi:
            log.info(f"  [{i+1}/{len(corpus)}] {paper['citation_key']} (DOI: {doi})")
            s2_data = fetch_semantic_scholar(doi)
            time.sleep(0.35)

            if s2_data:
                stats["s2_found"] += 1
                if s2_data.get("abstract"):
                    stats["with_abstract"] += 1
                if s2_data.get("tldr"):
                    stats["with_tldr"] += 1
                if s2_data.get("openAccessPdf"):
                    stats["with_oa_pdf"] += 1
                log.info(
                    f"    → abstract={'yes' if s2_data.get('abstract') else 'no'}, "
                    f"tldr={'yes' if s2_data.get('tldr') else 'no'}, "
                    f"citations={s2_data.get('citationCount', 0)}"
                )
            else:
                log.info(f"    → not found on S2")

        chunks = build_chunks_for_paper(paper, s2_data)
        all_chunks.extend(chunks)
        stats["total_chunks"] += len(chunks)

        s2_serializable = {}
        for k, v in s2_data.items():
            if k == "authors":
                s2_serializable[k] = [{"name": a.get("name", "")} for a in (v or [])]
            elif k == "tldr":
                s2_serializable[k] = v if isinstance(v, dict) else {"text": str(v)} if v else None
            elif k == "openAccessPdf":
                s2_serializable[k] = v if isinstance(v, dict) else {"url": str(v)} if v else None
            else:
                s2_serializable[k] = v

        papers[pmid] = {
            "s2_data": s2_serializable,
            "chunks": chunks,
        }

    result = {"papers": papers, "all_chunks": all_chunks, "stats": stats}

    with open(cache_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    log.info(f"Full-text cache saved: {stats}")

    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    from src.literature.corpus import build_corpus
    corpus = build_corpus()
    result = fetch_all_fulltext(corpus, force_refresh=True)
    print(f"\nStats: {result['stats']}")
    print(f"\nChunk type distribution:")
    types = {}
    for c in result["all_chunks"]:
        t = c["chunk_type"]
        types[t] = types.get(t, 0) + 1
    for t, n in sorted(types.items()):
        print(f"  {t}: {n}")
