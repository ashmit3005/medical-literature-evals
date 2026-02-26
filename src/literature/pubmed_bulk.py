"""
Bulk PubMed abstract downloader.

Downloads thousands of abstracts across clinical domains (stress physiology,
cardiac arrhythmia, respiratory monitoring) and stores them as a local
parquet database for FAISS indexing.

Uses NCBI E-utilities (free, no API key required, rate-limited to 3 req/s).
"""

import time
import json
import logging
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "abstracts"

SEARCH_QUERIES = {
    "stress": [
        "wearable stress detection physiological signals",
        "electrodermal activity stress monitoring",
        "heart rate variability stress assessment",
        "physiological stress biomarkers wearable",
        "affective computing stress recognition",
        "sympathetic nervous system stress response sensors",
        "cortisol EDA HRV stress",
    ],
    "arrhythmia": [
        "ECG arrhythmia detection machine learning",
        "cardiac arrhythmia classification wearable",
        "atrial fibrillation ECG monitoring",
        "ventricular arrhythmia automated detection",
        "heart rhythm monitoring wearable sensors",
        "QRS complex morphology arrhythmia",
        "ambulatory ECG arrhythmia screening",
    ],
    "respiratory": [
        "respiratory rate estimation PPG wearable",
        "photoplethysmography respiratory monitoring",
        "respiratory rate prediction machine learning",
        "pulse oximetry respiratory assessment",
        "tachypnea bradypnea detection sensors",
        "respiratory distress early warning wearable",
        "impedance pneumography respiratory rate",
    ],
}

MAX_PER_QUERY = 800


def _esearch(query: str, retmax: int = MAX_PER_QUERY) -> list[str]:
    """Search PubMed and return PMIDs."""
    url = (
        f"{BASE_URL}/esearch.fcgi?db=pubmed&retmode=json"
        f"&retmax={retmax}&sort=relevance&term={urllib.request.quote(query)}"
    )
    try:
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return data.get("esearchresult", {}).get("idlist", [])
    except Exception as e:
        log.warning(f"esearch failed for '{query[:40]}': {e}")
        return []


def _efetch_abstracts(pmids: list[str]) -> list[dict]:
    """Fetch abstract metadata for a batch of PMIDs (max 200 per call)."""
    results = []
    for i in range(0, len(pmids), 200):
        batch = pmids[i:i + 200]
        id_str = ",".join(batch)
        url = f"{BASE_URL}/efetch.fcgi?db=pubmed&rettype=xml&id={id_str}"
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                xml_data = resp.read()
            root = ET.fromstring(xml_data)

            for article in root.findall(".//PubmedArticle"):
                try:
                    medline = article.find("MedlineCitation")
                    pmid = medline.findtext("PMID", "")
                    art = medline.find("Article")
                    title = art.findtext("ArticleTitle", "")

                    abstract_el = art.find("Abstract")
                    if abstract_el is None:
                        continue
                    abstract_parts = []
                    for txt in abstract_el.findall("AbstractText"):
                        label = txt.get("Label", "")
                        text = "".join(txt.itertext()).strip()
                        if label:
                            abstract_parts.append(f"{label}: {text}")
                        else:
                            abstract_parts.append(text)
                    abstract = " ".join(abstract_parts)
                    if len(abstract) < 100:
                        continue

                    journal = art.findtext(".//Title", "")
                    year = medline.findtext(".//PubDate/Year", "")
                    if not year:
                        med_date = medline.findtext(".//PubDate/MedlineDate", "")
                        year = med_date[:4] if med_date else ""

                    authors = []
                    for auth in art.findall(".//Author"):
                        last = auth.findtext("LastName", "")
                        init = auth.findtext("Initials", "")
                        if last:
                            authors.append(f"{last} {init}".strip())

                    mesh_terms = []
                    for mh in medline.findall(".//MeshHeading/DescriptorName"):
                        mesh_terms.append(mh.text or "")

                    doi = ""
                    for eid in article.findall(".//ArticleId"):
                        if eid.get("IdType") == "doi":
                            doi = eid.text or ""
                            break

                    results.append({
                        "pmid": pmid,
                        "title": title,
                        "abstract": abstract,
                        "authors": "; ".join(authors[:5]),
                        "journal": journal,
                        "year": year,
                        "doi": doi,
                        "mesh_terms": "|".join(mesh_terms[:10]),
                    })
                except Exception:
                    continue

        except Exception as e:
            log.warning(f"efetch batch failed: {e}")

        time.sleep(0.4)

    return results


def download_abstracts(force: bool = False) -> pd.DataFrame:
    """Download abstracts from PubMed across all clinical domains."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DATA_DIR / "pubmed_abstracts.parquet"

    if output_path.exists() and not force:
        df = pd.read_parquet(output_path)
        log.info(f"Loaded cached abstract database: {len(df)} abstracts")
        return df

    log.info("Downloading PubMed abstracts across 3 clinical domains...")
    all_pmids_by_task = {}
    seen_pmids = set()

    for task, queries in SEARCH_QUERIES.items():
        task_pmids = []
        for query in queries:
            pmids = _esearch(query)
            new_pmids = [p for p in pmids if p not in seen_pmids]
            task_pmids.extend(new_pmids)
            seen_pmids.update(new_pmids)
            log.info(f"  [{task}] '{query[:35]}...' → {len(pmids)} hits, {len(new_pmids)} new")
            time.sleep(0.35)
        all_pmids_by_task[task] = task_pmids
        log.info(f"  {task}: {len(task_pmids)} unique PMIDs")

    all_records = []
    for task, pmids in all_pmids_by_task.items():
        log.info(f"Fetching abstracts for {task} ({len(pmids)} papers)...")
        records = _efetch_abstracts(pmids)
        for r in records:
            r["task"] = task
        all_records.extend(records)
        log.info(f"  → {len(records)} abstracts retrieved")

    df = pd.DataFrame(all_records)
    df = df.drop_duplicates(subset=["pmid"])
    df.to_parquet(output_path, index=False)
    log.info(f"Saved {len(df)} abstracts to {output_path}")

    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    df = download_abstracts(force=True)
    print(f"\nTotal abstracts: {len(df)}")
    print(f"By task: {df['task'].value_counts().to_dict()}")
    print(f"Avg abstract length: {df['abstract'].str.len().mean():.0f} chars")
