"""
Clinical knowledge graph with aggressive label normalization.

Labels are capped at 5 words. Raw numbers and feature names are stripped
so the graph contains abstract clinical concepts, not data dumps.
"""

import math
import re
import logging
import threading

import networkx as nx

log = logging.getLogger(__name__)

_NUM_RE = re.compile(r"[zZ]=?[+\-]?\d[\d.]*|[+\-]?\d+\.\d+|PMID\s*\d+|\d{2,}")
_FEAT_RE = re.compile(r"\b(ecg|eda|emg|acc|hrv|rr|temp|bpm)_\w+", re.I)
_FILLER = re.compile(
    r"\b(features?|values?|readings?|measurements?|indicators?|levels?|parameters?|"
    r"observed|predicted|current|indicating?|with|without|for|and|the|"
    r"no|or|in|of|at|by|to|from|into|state|status|screen|score|"
    r"related|based|potential|possible|absence|presence|overall|aggregated|"
    r"concern|immediate|escalation|normal|abnormal|significant|increased|"
    r"elevated|decreased|low|high|standard|consistent|stable|adequate)\b", re.I)


def _clean_label(text: str) -> str:
    """Reduce a verbose concept string to ≤4 meaningful medical words."""
    t = text.strip().rstrip(".")
    t = _NUM_RE.sub("", t)
    t = _FEAT_RE.sub("", t)
    t = re.sub(r"\s*[(),;:\"']+\s*", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip()
    words = [w for w in t.split() if len(w) > 1]
    meaningful = [w for w in words if not _FILLER.fullmatch(w)]
    words = meaningful if len(meaningful) >= 2 else words
    words = words[:4]
    label = " ".join(words)
    return label if len(label) >= 4 else text.strip()[:30]


def _normalize(text: str) -> str:
    return _clean_label(text).lower()


def _similarity(a: str, b: str) -> float:
    wa = set(a.split())
    wb = set(b.split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


MERGE_THRESHOLD = 0.4


class ClinicalKnowledgeGraph:
    def __init__(self):
        self.graph = nx.DiGraph()
        self._node_texts: dict = {}
        self._node_counter = 0
        self._lock = threading.Lock()

    def _find_or_create_node(self, raw_text: str, task: str) -> str:
        norm = _normalize(raw_text)
        for nid, ntext in self._node_texts.items():
            if _similarity(norm, ntext) >= MERGE_THRESHOLD:
                data = self.graph.nodes[nid]
                data["count"] = data.get("count", 1) + 1
                if task not in data.get("tasks", []):
                    data["tasks"].append(task)
                return nid

        self._node_counter += 1
        nid = f"N{self._node_counter}"
        label = _clean_label(raw_text)
        self.graph.add_node(
            nid, label=label, tasks=[task], count=1,
            confidence_sum=0.0, edge_count=0,
        )
        self._node_texts[nid] = norm
        return nid

    def add_insight(self, insight: dict):
        with self._lock:
            self._add_unsafe(insight)

    def _add_unsafe(self, insight: dict):
        if "source" in insight and "target" in insight:
            src_text = insight["source"]
            tgt_text = insight["target"]
            conditions = insight.get("conditions", [])
        elif "a" in insight and "b" in insight:
            src_text = insight["a"]
            tgt_text = insight["b"]
            conditions = []
            if insight.get("c"):
                conditions.append(insight["c"])
            if insight.get("d"):
                conditions.append(insight["d"])
        else:
            return

        task = insight.get("task", "unknown")
        conf = insight.get("confidence", insight.get("final_confidence", 0.5))

        src = self._find_or_create_node(src_text, task)
        tgt = self._find_or_create_node(tgt_text, task)

        if src == tgt:
            return

        for nid in [src, tgt]:
            d = self.graph.nodes[nid]
            d["confidence_sum"] = d.get("confidence_sum", 0) + conf
            d["edge_count"] = d.get("edge_count", 0) + 1

        if self.graph.has_edge(src, tgt):
            e = self.graph[src][tgt]
            e["confidence"] = max(e["confidence"], conf)
            e["count"] = e.get("count", 1) + 1
            existing = set(e.get("conditions", []))
            for c in conditions:
                if c and c.strip():
                    existing.add(c.strip()[:60])
            e["conditions"] = list(existing)[:4]
            if task not in e.get("tasks", []):
                e["tasks"].append(task)
        else:
            self.graph.add_edge(
                src, tgt,
                confidence=conf,
                conditions=[c.strip()[:60] for c in conditions if c and c.strip()][:3],
                tasks=[task],
                count=1,
            )

    def get_graph_data(self) -> dict:
        with self._lock:
            nodes = []
            for nid, data in self.graph.nodes(data=True):
                count = data.get("count", 1)
                ec = max(data.get("edge_count", 0), 1)
                avg_conf = data.get("confidence_sum", 0) / ec
                degree = self.graph.degree(nid)
                weight = degree * avg_conf * math.log1p(count)
                nodes.append({
                    "id": nid,
                    "label": data.get("label", ""),
                    "tasks": data.get("tasks", []),
                    "count": count,
                    "weight": round(weight, 3),
                    "degree": degree,
                })

            edges = []
            for u, v, data in self.graph.edges(data=True):
                edges.append({
                    "source": u,
                    "target": v,
                    "confidence": round(data.get("confidence", 0), 3),
                    "conditions": data.get("conditions", []),
                    "tasks": data.get("tasks", []),
                    "count": data.get("count", 1),
                })

            return {"nodes": nodes, "edges": edges}

    def get_stats(self) -> dict:
        with self._lock:
            nn = self.graph.number_of_nodes()
            multi = sum(
                1 for _, d in self.graph.nodes(data=True)
                if len(d.get("tasks", [])) > 1
            )
            return {
                "total_nodes": nn,
                "total_edges": self.graph.number_of_edges(),
                "cross_task_nodes": multi,
                "connected_components": nx.number_weakly_connected_components(self.graph),
                "avg_degree": round(
                    sum(d for _, d in self.graph.degree()) / max(nn, 1), 1
                ),
            }
