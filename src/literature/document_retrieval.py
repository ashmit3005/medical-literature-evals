"""
Full document retrieval pipeline.

Given relevant abstracts from FAISS search, fetches full paper content
from Semantic Scholar (abstract + TLDR + sections) and returns
structured document objects for downstream reasoning.
"""

import json
import logging
import time
import urllib.request
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

S2_API = "https://api.semanticscholar.org/graph/v1/paper"
S2_FIELDS = "title,abstract,tldr,year,authors,citationCount,openAccessPdf,externalIds"
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "abstracts" / "full_docs"


def _fetch_s2_by_pmid(pmid: str) -> Optional[dict]:
    url = f"{S2_API}/PMID:{pmid}?fields={S2_FIELDS}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ClinicalTriageCopilot/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def _fetch_s2_by_doi(doi: str) -> Optional[dict]:
    url = f"{S2_API}/{doi}?fields={S2_FIELDS}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ClinicalTriageCopilot/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def retrieve_full_documents(
    abstract_hits: list[dict],
    max_docs: int = 8,
) -> list[dict]:
    """
    Given abstract search results, fetch full document content.
    Returns enriched document objects with full text where available.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    documents = []

    for hit in abstract_hits[:max_docs * 2]:
        pmid = hit.get("pmid", "")
        doi = hit.get("doi", "")

        cache_file = CACHE_DIR / f"{pmid}.json"
        if cache_file.exists():
            with open(cache_file, "r") as f:
                doc = json.load(f)
            documents.append(doc)
            if len(documents) >= max_docs:
                break
            continue

        s2_data = None
        if pmid:
            s2_data = _fetch_s2_by_pmid(pmid)
        if not s2_data and doi:
            s2_data = _fetch_s2_by_doi(doi)

        time.sleep(0.3)

        s2_abstract = ""
        s2_tldr = ""
        citation_count = 0
        pdf_url = ""
        s2_authors = []

        if s2_data:
            s2_abstract = s2_data.get("abstract") or ""
            tldr_obj = s2_data.get("tldr")
            s2_tldr = tldr_obj.get("text", "") if isinstance(tldr_obj, dict) else ""
            citation_count = s2_data.get("citationCount", 0) or 0
            pdf_obj = s2_data.get("openAccessPdf")
            pdf_url = pdf_obj.get("url", "") if isinstance(pdf_obj, dict) else ""
            for auth in (s2_data.get("authors") or [])[:5]:
                s2_authors.append(auth.get("name", ""))

        abstract_text = s2_abstract if len(s2_abstract) > len(hit.get("abstract_preview", "")) else hit.get("abstract_preview", "")

        doc = {
            "pmid": pmid,
            "doi": doi,
            "title": hit.get("title", ""),
            "authors": hit.get("authors", "") or "; ".join(s2_authors),
            "journal": hit.get("journal", ""),
            "year": hit.get("year", ""),
            "task": hit.get("task", ""),
            "search_score": hit.get("score", 0),
            "abstract": abstract_text,
            "tldr": s2_tldr,
            "citation_count": citation_count,
            "pdf_url": pdf_url,
            "full_text_available": bool(pdf_url),
            "content_sections": [],
        }

        if abstract_text:
            doc["content_sections"].append({
                "type": "abstract",
                "text": abstract_text,
            })
        if s2_tldr:
            doc["content_sections"].append({
                "type": "tldr",
                "text": s2_tldr,
            })

        with open(cache_file, "w") as f:
            json.dump(doc, f, indent=2)

        documents.append(doc)
        if len(documents) >= max_docs:
            break

    log.info(f"Retrieved {len(documents)} full documents ({sum(1 for d in documents if d['tldr'])} with TLDRs)")
    return documents
