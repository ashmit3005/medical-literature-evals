"""
Knowledge graph evolution from clinical notes.

Integrates reasoning trace insights into the KG,
tracks provenance, and reports what changed.
"""

import hashlib
import logging

log = logging.getLogger(__name__)


def _edge_id(source: str, target: str, task: str) -> str:
    content = f"{task}::{source.lower().strip()}::{target.lower().strip()}"
    return hashlib.sha256(content.encode()).hexdigest()[:12]


def evolve_graph(kg, reasoning_trace: dict, note: dict, window_idx: int = 0) -> dict:
    insights = reasoning_trace.get("insights", [])
    if not insights:
        return {"added": 0, "merged": 0, "conflicts": 0, "changes": []}

    added = 0
    merged = 0
    conflicts = 0
    changes = []

    for ins in insights:
        src = ins.get("source", ins.get("a", ""))
        tgt = ins.get("target", ins.get("b", ""))
        if not src or not tgt:
            continue

        ins["id"] = _edge_id(src, tgt, ins.get("task", ""))
        ins["window_idx"] = window_idx
        ins["source_note"] = note.get("id", "")
        ins["source_persona"] = note.get("persona", "")

        if "final_confidence" in ins and "confidence" not in ins:
            ins["confidence"] = ins["final_confidence"]

        is_contradiction = ins.get("is_contradiction", False)

        before = kg.graph.number_of_nodes()
        kg.add_insight(ins)
        after = kg.graph.number_of_nodes()

        new_nodes = after - before
        if new_nodes == 0:
            merged += 1
            changes.append({
                "type": "merged",
                "insight_id": ins["id"],
                "summary": f"Merged: {src[:40]} → {tgt[:40]}",
            })
        else:
            added += 1
            changes.append({
                "type": "conflict" if is_contradiction else "added",
                "insight_id": ins["id"],
                "summary": f"{'Conflict' if is_contradiction else 'New'}: {src[:40]} → {tgt[:40]}",
                "new_nodes": new_nodes,
            })

        if is_contradiction:
            conflicts += 1

    return {
        "added": added,
        "merged": merged,
        "conflicts": conflicts,
        "changes": changes,
    }
