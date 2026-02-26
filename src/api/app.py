"""
FastAPI service for the Multi-Task Clinical Triage Copilot.

Endpoints:
  GET  /health               — server health check
  GET  /subjects             — available subjects
  GET  /tasks                — available clinical tasks
  GET  /audit                — audit trail
  GET  /audit/stats/{id}     — session stats
  POST /predict              — single prediction + explanation
  POST /index/build          — trigger FAISS index build
  GET  /index/status         — FAISS index status
  WS   /ws/simulate          — parallel multi-task simulation with deep RAG + insights
"""

import asyncio
import json
import time
import uuid
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.explanation.engine import ExplanationEngine
from src.api.audit import AuditTrail

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

TASK_DATA = {
    "stress": {
        "features_path": PROJECT_ROOT / "data" / "processed" / "features.parquet",
        "meta_cols": {"subject", "label", "label_name", "purity", "window_idx",
                      "start_sample", "end_sample", "start_sec", "end_sec"},
        "display_name": "Stress Triage",
        "task_type": "classification",
    },
    "arrhythmia": {
        "features_path": PROJECT_ROOT / "data" / "processed" / "features_arrhythmia.parquet",
        "meta_cols": {"subject", "label", "label_name", "purity", "record",
                      "start_sample", "end_sample", "start_sec", "end_sec", "window_idx"},
        "display_name": "Cardiac Arrhythmia",
        "task_type": "classification",
    },
    "respiratory": {
        "features_path": PROJECT_ROOT / "data" / "processed" / "features_respiratory.parquet",
        "meta_cols": {"subject", "label", "label_name", "purity", "record",
                      "start_sample", "end_sample", "start_sec", "end_sec", "window_idx",
                      "risk_category", "risk_score", "respiratory_rate"},
        "display_name": "Respiratory Monitoring",
        "task_type": "regression",
    },
}

engine: Optional[ExplanationEngine] = None
audit: Optional[AuditTrail] = None
faiss_index = None

# Global state that persists across sessions
from src.reasoning.knowledge_graph import ClinicalKnowledgeGraph
global_kg = ClinicalKnowledgeGraph()
global_notes: list = []
global_insights: list = []


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, audit, faiss_index
    log.info("Loading ExplanationEngine (multi-task models + literature + LLM)...")
    t0 = time.time()
    engine = ExplanationEngine()
    audit = AuditTrail()
    log.info(f"Engine ready in {time.time() - t0:.1f}s  |  Tasks: {engine.available_tasks}")

    # Load or build FAISS index
    try:
        from src.literature.faiss_index import AbstractSearchIndex, INDEX_PATH
        if INDEX_PATH.exists():
            faiss_index = AbstractSearchIndex(client=engine.openai)
            log.info(f"FAISS index loaded: {faiss_index.index.ntotal} vectors")
        else:
            log.info("FAISS index not pre-built — building now (this takes ~8 min)...")
            faiss_index = AbstractSearchIndex(client=engine.openai)
            log.info(f"FAISS index built: {faiss_index.index.ntotal} vectors")
    except Exception as e:
        log.warning(f"FAISS index not available: {e}")
        import traceback
        traceback.print_exc()

    yield
    audit.close()


app = FastAPI(
    title="Clinical Triage Copilot",
    version="0.4.0",
    description="Multi-task clinical triage with deep RAG, structured insights, and knowledge graph.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_simulation_windows(task: str, subject: str = None, max_windows: int = 20) -> list[dict]:
    task_cfg = TASK_DATA.get(task, TASK_DATA["stress"])
    df = pd.read_parquet(task_cfg["features_path"])
    if subject:
        df = df[df["subject"] == subject]
    df = df.sort_values(["subject", "window_idx"]).head(max_windows)
    feature_cols = [c for c in df.columns if c not in task_cfg["meta_cols"]]
    windows = []
    for _, row in df.iterrows():
        windows.append({
            "features": {c: float(row[c]) for c in feature_cols},
            "ground_truth": row.get("label_name", "unknown"),
            "subject": row.get("subject", "?"),
            "window_idx": int(row.get("window_idx", 0)),
            "task": task,
        })
    return windows


# ── Schemas ────────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    features: dict[str, float] = Field(...)
    task: str = Field(default="stress")
    consecutive_stress_count: int = Field(default=0)
    session_id: Optional[str] = Field(default=None)

class PredictResponse(BaseModel):
    task: str
    predicted_state: str
    confidence: float
    probabilities: dict[str, float]
    escalation_risk: bool
    escalation_reason: Optional[str]
    explanation: dict
    top_features: list[dict]
    timestamp: str
    audit_id: int
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    available_tasks: list[str]
    audit_trail_count: int
    faiss_index_size: int


# ── REST Endpoints ─────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=engine is not None,
        available_tasks=engine.available_tasks if engine else [],
        audit_trail_count=audit.count() if audit else 0,
        faiss_index_size=faiss_index.index.ntotal if faiss_index else 0,
    )


@app.get("/tasks")
async def list_tasks():
    return [
        {"id": task, "display_name": cfg["display_name"]}
        for task, cfg in TASK_DATA.items()
        if task in (engine.available_tasks if engine else [])
    ]


@app.get("/subjects")
async def list_subjects(task: str = Query(default="stress")):
    task_cfg = TASK_DATA.get(task, TASK_DATA["stress"])
    df = pd.read_parquet(task_cfg["features_path"])
    subjects = []
    for subj in sorted(df["subject"].unique()):
        group = df[df["subject"] == subj]
        subjects.append({
            "id": subj,
            "total_windows": int(len(group)),
            "label_distribution": group["label_name"].value_counts().to_dict(),
        })
    return subjects


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    t0 = time.time()
    response = engine.generate_explanation(
        features=req.features,
        consecutive_stress_count=req.consecutive_stress_count,
        task=req.task,
    )
    latency_ms = (time.time() - t0) * 1000
    response_dict = response.model_dump()

    audit_id = audit.log_prediction(
        response=response_dict,
        citation_audit=engine.last_citation_audit or {},
        input_features=req.features,
        latency_ms=latency_ms,
        session_id=req.session_id,
    )

    return PredictResponse(
        task=response_dict.get("task", req.task),
        predicted_state=response_dict["predicted_state"],
        confidence=response_dict["confidence"],
        probabilities=response_dict["probabilities"],
        escalation_risk=response_dict["escalation_risk"],
        escalation_reason=response_dict.get("escalation_reason"),
        explanation=response_dict["explanation"],
        top_features=response_dict["top_features"],
        timestamp=response_dict["timestamp"],
        audit_id=audit_id,
        latency_ms=round(latency_ms, 1),
    )


@app.get("/audit")
async def get_audit(
    limit: int = Query(default=20, le=100),
    session_id: Optional[str] = Query(default=None),
):
    return audit.get_recent(limit=limit, session_id=session_id)


@app.get("/audit/stats/{session_id}")
async def session_stats(session_id: str):
    return audit.get_session_stats(session_id)


@app.post("/index/build")
async def build_index():
    """Trigger FAISS index build (downloads abstracts + embeds)."""
    global faiss_index
    try:
        from src.literature.faiss_index import AbstractSearchIndex
        client = engine.openai if engine else None
        faiss_index = await asyncio.to_thread(lambda: AbstractSearchIndex(client=client))
        return {"status": "ok", "index_size": faiss_index.index.ntotal}
    except Exception as e:
        log.error(f"Index build failed: {e}")
        import traceback
        traceback.print_exc()
        return {"status": "error", "error": str(e)}


@app.get("/index/status")
async def index_status():
    if faiss_index is None:
        return {"built": False, "size": 0}
    return {"built": True, "size": faiss_index.index.ntotal}


# ── Global state endpoints (for advanced tab) ────────────────────────

@app.get("/state/kg")
async def get_kg_state():
    return global_kg.get_graph_data()


@app.get("/state/notes")
async def get_notes_state():
    return global_notes[-100:]


@app.get("/state/insights")
async def get_insights_state():
    return global_insights[-100:]


@app.get("/state/stats")
async def get_global_stats():
    return {
        "kg": global_kg.get_stats(),
        "total_notes": len(global_notes),
        "total_insights": len(global_insights),
    }


# ── Deep RAG helpers ───────────────────────────────────────────────────

def _run_deep_retrieval(faiss_idx, task_results: dict) -> dict:
    """Run FAISS search + full document retrieval for all tasks."""
    from src.literature.document_retrieval import retrieve_full_documents

    docs_by_task = {}
    search_log = {}

    for task, pred in task_results.items():
        if isinstance(pred, dict) and "error" not in pred:
            abstract_hits = faiss_idx.search_for_prediction(
                predicted_state=pred.get("predicted_state", ""),
                top_features=pred.get("top_features", []),
                task=task,
                top_k=10,
            )
            search_log[task] = {
                "query_hits": len(abstract_hits),
                "top_3": [{"title": h["title"][:60], "score": round(h["score"], 3)} for h in abstract_hits[:3]],
            }

            full_docs = retrieve_full_documents(abstract_hits, max_docs=5)
            docs_by_task[task] = [d for d in full_docs]

    return {"documents": docs_by_task, "search_log": search_log}


def _run_insight_generation(task_results, docs_by_task, prev_insights, window_idx, openai_client):
    """Generate insights and return them."""
    log.info(f"[Stage 3] Starting insight generation for window {window_idx}")
    from src.reasoning.insight_engine import generate_insights, deduplicate_insights
    new_insights = generate_insights(
        task_results=task_results,
        documents_by_task=docs_by_task,
        previous_insights=prev_insights,
        window_idx=window_idx,
        openai_client=openai_client,
    )
    log.info(f"[Stage 3] Generated {len(new_insights)} raw insights")
    unique = deduplicate_insights(new_insights, prev_insights)
    log.info(f"[Stage 3] {len(unique)} unique after dedup")
    return unique


def _run_explanation(engine_ref, features, consecutive, task):
    return engine_ref.generate_explanation(features, consecutive, task)


def _run_note_agent(task_results, faiss_idx, window_idx, openai_client):
    from src.reasoning.note_agent import generate_grounded_notes
    return generate_grounded_notes(task_results, faiss_idx, window_idx, openai_client)


def _run_cot_reasoning(note_dict, kg_data, task_results, existing_insights, openai_client):
    from src.reasoning.cot_reasoner import process_note
    return process_note(note_dict, kg_data, task_results, existing_insights, openai_client)


# ── WebSocket: parallel multi-task simulation with deep RAG ────────────

@app.websocket("/ws/simulate")
async def websocket_simulate(ws: WebSocket):
    """
    Parallel multi-task simulation with deep RAG pipeline.

    Protocol:
      Client sends: {"action": "start", "subject": "S3", "max_windows": 10, "delay_seconds": 2}
      Server sends:
        session_start -> (processing -> prediction -> [deep_rag] -> [insights])* -> session_end
      Client can send: {"action": "stop"} to end early.
    """
    await ws.accept()
    session_id = str(uuid.uuid4())
    ws_closed = False

    async def safe_send(data):
        nonlocal ws_closed
        if ws_closed:
            return
        try:
            await ws.send_json(data)
        except Exception:
            ws_closed = True

    try:
        config = await ws.receive_json()
    except WebSocketDisconnect:
        return

    subject = config.get("subject", "S2")
    max_windows = min(config.get("max_windows", 10), 50)
    delay = config.get("delay_seconds", 2.0)

    all_task_windows = {}
    for task in TASK_DATA:
        if task in (engine.available_tasks if engine else []):
            all_task_windows[task] = _load_simulation_windows(task, subject, max_windows * 2)

    available_tasks = list(all_task_windows.keys())
    min_count = min(len(w) for w in all_task_windows.values()) if all_task_windows else 0
    total_windows = min(min_count, max_windows)

    # Use global KG and notes (persist across sessions)
    kg = global_kg
    all_insight_dicts = list(global_insights)
    session_notes_count = 0

    # Get OpenAI client from the engine (it's already authenticated)
    openai_client = engine.openai if engine else None

    await safe_send({
        "type": "session_start",
        "session_id": session_id,
        "tasks": available_tasks,
        "total_windows": total_windows,
        "subject": subject,
        "faiss_available": faiss_index is not None,
    })

    stop_event = asyncio.Event()

    async def listen_for_commands():
        try:
            while True:
                msg = await ws.receive_json()
                if msg.get("action") == "stop":
                    stop_event.set()
                    return
        except (WebSocketDisconnect, Exception):
            stop_event.set()

    listener = asyncio.create_task(listen_for_commands())
    consecutive_alerts = {task: 0 for task in available_tasks}
    windows_processed = 0

    try:
        for i in range(total_windows):
            if stop_event.is_set():
                break

            await safe_send({
                "type": "processing",
                "window_idx": i,
                "total_windows": total_windows,
                "subject": subject,
                "stage": "prediction",
            })
            if ws_closed:
                break

            # ── Stage 1: Run all 3 task predictions in parallel ──
            t0 = time.time()
            coros = []
            for task in available_tasks:
                window = all_task_windows[task][i]
                coros.append(asyncio.to_thread(
                    _run_explanation, engine, window["features"], consecutive_alerts[task], task,
                ))

            responses = await asyncio.gather(*coros, return_exceptions=True)
            pred_latency = (time.time() - t0) * 1000

            task_results = {}
            any_escalation = False

            for j, task in enumerate(available_tasks):
                resp = responses[j]
                window = all_task_windows[task][i]

                if isinstance(resp, Exception):
                    log.error(f"Task {task} failed at window {i}: {resp}")
                    task_results[task] = {"task": task, "error": str(resp)}
                    continue

                resp_dict = resp.model_dump()
                audit.log_prediction(
                    response=resp_dict, citation_audit={},
                    input_features=window["features"],
                    latency_ms=pred_latency / len(available_tasks),
                    session_id=session_id,
                )

                alert_classes = {"stress": "stress", "arrhythmia": "ventricular", "respiratory": None}
                alert_class = alert_classes.get(task)
                is_alert = (
                    resp_dict["predicted_state"] != "normal"
                    if alert_class is None
                    else resp_dict["predicted_state"] == alert_class
                )
                if is_alert:
                    consecutive_alerts[task] += 1
                else:
                    consecutive_alerts[task] = 0

                if resp_dict.get("escalation_risk"):
                    any_escalation = True

                task_results[task] = {
                    **resp_dict,
                    "task": task,
                    "ground_truth": window.get("ground_truth", "unknown"),
                    "consecutive_alert_count": consecutive_alerts[task],
                }

            windows_processed += 1

            # Send prediction results immediately
            await safe_send({
                "type": "prediction",
                "window_idx": i,
                "total_windows": total_windows,
                "subject": subject,
                "latency_ms": round(pred_latency, 1),
                "any_escalation": any_escalation,
                "tasks": task_results,
            })
            if ws_closed:
                break

            # ── Stage 2: Deep RAG (FAISS search + full docs) ──
            if faiss_index is not None and not stop_event.is_set():
                await safe_send({
                    "type": "processing",
                    "window_idx": i,
                    "total_windows": total_windows,
                    "stage": "deep_rag",
                })
                if ws_closed:
                    break

                t1 = time.time()
                rag_result = await asyncio.to_thread(
                    _run_deep_retrieval, faiss_index, task_results,
                )
                rag_latency = (time.time() - t1) * 1000

                docs_by_task = rag_result["documents"]

                # Send deep RAG results
                serializable_docs = {}
                for task, docs in docs_by_task.items():
                    serializable_docs[task] = [{
                        "pmid": d.get("pmid", ""),
                        "title": d.get("title", ""),
                        "authors": d.get("authors", ""),
                        "year": d.get("year", ""),
                        "journal": d.get("journal", ""),
                        "abstract_preview": d.get("abstract", "")[:300],
                        "tldr": d.get("tldr", ""),
                        "citation_count": d.get("citation_count", 0),
                        "search_score": round(d.get("search_score", 0), 3),
                    } for d in docs[:5]]

                await safe_send({
                    "type": "deep_rag",
                    "window_idx": i,
                    "latency_ms": round(rag_latency, 1),
                    "search_log": rag_result.get("search_log", {}),
                    "documents": serializable_docs,
                })
                if ws_closed:
                    break

                # ── Stage 3: Insight generation ──
                if not stop_event.is_set():
                    await safe_send({
                        "type": "processing",
                        "window_idx": i,
                        "total_windows": total_windows,
                        "stage": "insights",
                    })
                    if ws_closed:
                        break

                    t2 = time.time()
                    prev_insight_dicts = [ins if isinstance(ins, dict) else ins.model_dump() for ins in all_insight_dicts]
                    new_insights = await asyncio.to_thread(
                        _run_insight_generation,
                        task_results, docs_by_task, prev_insight_dicts, i, openai_client,
                    )
                    insight_latency = (time.time() - t2) * 1000

                    for ins in new_insights:
                        ins_dict = ins.model_dump()
                        global_insights.append(ins_dict)
                        all_insight_dicts.append(ins_dict)
                        kg.add_insight(ins_dict)

                    await safe_send({
                        "type": "insights",
                        "window_idx": i,
                        "latency_ms": round(insight_latency, 1),
                        "new_insights": [ins.model_dump() for ins in new_insights],
                        "total_insights": len(global_insights),
                        "knowledge_graph": kg.get_graph_data(),
                        "kg_stats": kg.get_stats(),
                    })
                    if ws_closed:
                        break

                # ── Stage 4: Feedback loop (note agent + CoT + KG evolution) ──
                if not stop_event.is_set() and not ws_closed:
                    await safe_send({
                        "type": "processing",
                        "window_idx": i,
                        "total_windows": total_windows,
                        "stage": "feedback",
                    })
                    if ws_closed:
                        break

                    t3 = time.time()

                    notes = await asyncio.to_thread(
                        _run_note_agent,
                        task_results, faiss_index, i, openai_client,
                    )

                    note_dicts = notes if isinstance(notes, list) else [notes]
                    note_dicts = [n if isinstance(n, dict) else n for n in note_dicts]
                    global_notes.extend(note_dicts)
                    session_notes_count += len(note_dicts)

                    # Run CoT reasoning on each note
                    all_traces = []
                    kg_changes = []
                    from src.reasoning.kg_evolution import evolve_graph
                    for note in note_dicts:
                        try:
                            trace = await asyncio.to_thread(
                                _run_cot_reasoning,
                                note, kg.get_graph_data(), task_results, all_insight_dicts, openai_client,
                            )
                        except Exception as cot_err:
                            log.error(f"CoT reasoning failed for note {note.get('id')}: {cot_err}")
                            trace = {"steps": [], "insights": [], "note_id": note.get("id", ""), "error": str(cot_err)}
                        all_traces.append(trace)

                        evolution = evolve_graph(kg, trace, note, i)
                        kg_changes.append(evolution)

                        for ins in trace.get("insights", []):
                            all_insight_dicts.append(ins)

                    feedback_latency = (time.time() - t3) * 1000

                    # Serialize reasoning traces for the frontend
                    trace_summaries = []
                    for trace in all_traces:
                        steps = []
                        for step in trace.get("steps", []):
                            steps.append({
                                "step": step["step"],
                                "reasoning": step.get("reasoning", "")[:200],
                                "steering": step.get("steering", ""),
                            })
                        trace_summaries.append({
                            "note_id": trace.get("note_id", ""),
                            "steps": steps,
                            "insights_produced": len(trace.get("insights", [])),
                        })

                    await safe_send({
                        "type": "feedback",
                        "window_idx": i,
                        "latency_ms": round(feedback_latency, 1),
                        "notes": note_dicts,
                        "reasoning_traces": trace_summaries,
                        "kg_changes": kg_changes,
                        "knowledge_graph": kg.get_graph_data(),
                        "kg_stats": kg.get_stats(),
                        "total_notes": len(global_notes),
                    })
                    if ws_closed:
                        break

            if not stop_event.is_set() and i < total_windows - 1:
                await asyncio.sleep(delay)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.error(f"WS simulate error {session_id}: {e}")
        import traceback
        traceback.print_exc()
    finally:
        listener.cancel()

    stats = audit.get_session_stats(session_id)
    await safe_send({
        "type": "session_end",
        "session_id": session_id,
        "stats": stats,
        "total_insights": len(global_insights),
        "total_notes": len(global_notes),
        "kg_stats": kg.get_stats(),
        "knowledge_graph": kg.get_graph_data(),
    })

    log.info(f"WS simulate {session_id}: {windows_processed}w x {len(available_tasks)}t, {len(global_insights)} insights, {session_notes_count} notes this session")
