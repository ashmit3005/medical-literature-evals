# Real-Time Clinical Triage Copilot

A multi-task wearable sensor pipeline that processes 30-second physiological signal windows to simultaneously predict stress state, screen for cardiac arrhythmia, and estimate respiratory rate. Predictions are grounded in evidence retrieved from ~6,000 PubMed abstracts and enriched through a chain-of-thought reasoning engine that builds an evolving clinical knowledge graph in real time.

The system was built iteratively, starting from raw WESAD pickle files and expanding to three parallel clinical tasks, a two-tier RAG pipeline, three LLM steering mechanisms, and a multi-persona agent simulation. This README documents the full pipeline, including the decisions that shaped it.

---

## Table of Contents

1. [Datasets](#datasets)
2. [Preprocessing and Feature Engineering](#preprocessing-and-feature-engineering)
3. [Model Formulation](#model-formulation)
4. [LLM Steering Mechanisms](#llm-steering-mechanisms)
5. [Retrieval-Augmented Generation](#retrieval-augmented-generation)
6. [Knowledge Graph](#knowledge-graph)
7. [Agent Simulation and Feedback Loop](#agent-simulation-and-feedback-loop)
8. [Reasoning Pipeline](#reasoning-pipeline)
9. [Feature Definitions and Scoring](#feature-definitions-and-scoring)
10. [Storage, Caching, and System Design](#storage-caching-and-system-design)
11. [EDA, Experiments, and Reproducibility](#eda-experiments-and-reproducibility)
12. [Build Instructions](#build-instructions)
13. [Technology Stack](#technology-stack)

---

## Datasets

Three publicly available PhysioNet/Sciebo datasets are used, each contributing a different clinical task. All three are windowed into 30-second segments with 50% overlap and mapped to the same 15 subject IDs (S2 through S17, excluding S12) so they can be streamed in parallel during simulation.

**WESAD (Wearable Stress and Affect Detection)**
Schmidt et al., 2018. Chest-worn sensor data at 700 Hz: ECG, EDA, EMG, respiration, temperature, and 3-axis accelerometer. 15 subjects performing baseline rest, Trier Social Stress Test, and a funny-video amusement protocol. This is the primary dataset and the source of the subject ID scheme. Labels 1/2/3 map to baseline/stress/amusement; labels 0 and 4-7 (transient/meditation) are discarded.
Link: https://uni-siegen.sciebo.de/s/HGdUkoNlvE1j15e (Sciebo), also described at https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection

**MIT-BIH Arrhythmia Database**
Moody & Mark, 2001. 48 half-hour two-lead ECG recordings at 360 Hz from PhysioNet. Beat annotations are mapped to AAMI classes (Normal, Supraventricular, Ventricular, Fusion). Fusion is dropped due to low sample count, leaving a 3-class problem. Records are assigned to WESAD subjects in round-robin order.
Link: https://physionet.org/content/mitdb/1.0.0/

**BIDMC PPG and Respiration Dataset**
Pimentel et al., 2017. 53 recordings at 125 Hz from ICU patients, containing PPG waveforms and respiratory impedance signals. Used as a regression target: the ground-truth respiratory rate is computed from respiratory impedance peak intervals, then mapped to risk categories (normal 12-20 bpm, tachypnea 20-28, bradypnea 8-12, distress <8 or >28). Records are mapped to WESAD subjects the same way MIT-BIH records are.
Link: https://physionet.org/content/bidmc/1.0.0/

The choice of MIT-BIH and BIDMC was deliberate. We wanted tasks that go beyond WESAD's ternary stress classification while relying on different sensor modalities. MIT-BIH adds ECG morphology analysis (arrhythmia screening), and BIDMC adds PPG-derived respiratory rate estimation (a regression task rather than classification). Both are well-studied benchmarks with reliable ground truth.

The subject mapping is artificial but necessary for the demo: it lets all three tasks stream data for the same "subject" simultaneously, which exercises the multi-task inference and cross-task reasoning in the knowledge graph.

---

## Preprocessing and Feature Engineering

The preprocessing pipeline lives in `src/preprocessing/` and runs per-dataset. Every dataset follows the same structure: load raw signals, apply domain-specific filters, segment into overlapping windows, extract statistical features, and produce a parquet file where each row is one window.

### Signal Cleaning

All filtering uses zero-phase Butterworth filters (`scipy.signal.filtfilt`) to avoid phase distortion. The specific filter bands were chosen based on the physiological frequency content of each signal:

| Signal | Filter | Rationale |
|--------|--------|-----------|
| ECG (WESAD) | Bandpass 0.5-40 Hz, order 4 | Removes baseline wander (<0.5 Hz) and power line noise while preserving QRS morphology |
| EDA | Lowpass 5 Hz, order 4 | EDA is a slow autonomic signal; anything above 5 Hz is noise |
| Respiration | Downsample to 10 Hz, bandpass 0.1-1 Hz, upsample back | Filtering at 700 Hz with a 0.1-1 Hz passband causes numerical instability, so we downsample first |
| EMG | Bandpass 20-450 Hz, order 4 | Standard EMG frequency band, high-pass removes motion artifact |
| ECG (MIT-BIH) | Bandpass 0.5-45 Hz, order 3 | Wider passband (45 vs 40 Hz) because MIT-BIH data is cleaner and we need high-frequency morphology features |
| PPG (BIDMC) | Lowpass 5 Hz, order 3 | Pulse waveform is <5 Hz; higher frequencies are noise |
| Respiratory impedance | Bandpass 0.1-0.5 Hz, order 2 | Normal breathing is 0.1-0.5 Hz (6-30 breaths/min) |

Respiration is the trickiest signal to clean. At 700 Hz, a Butterworth bandpass from 0.1 to 1 Hz produces unstable coefficients because the normalized frequencies (0.1/350 = 0.00029) are extremely small. The solution is to downsample to 10 Hz first, filter there (where the normalized band is 0.01-0.1), then upsample with linear interpolation.

### Windowing

All datasets use 30-second non-overlapping or 50%-overlapping windows. A purity filter discards windows where the majority label accounts for less than 80% of samples (WESAD) or 70% (MIT-BIH). This removes ambiguous transition windows between protocol phases. The purity threshold for MIT-BIH is lower because beat-level annotations can produce noisier window-level labels.

For BIDMC, windows are not filtered by purity (it is a regression task), but windows with NaN or invalid respiratory rate estimates are dropped.

### Feature Extraction

**WESAD features (32 per window):**
HRV features are computed from R-peaks detected via amplitude thresholding (threshold = mean + 0.6 * std, minimum inter-peak distance = 0.4s, capping at ~150 bpm). From the RR intervals (filtered to 300-2000 ms to remove artifacts):
- `hr_mean`, `hr_std`: Heart rate in bpm (60000/RR)
- `rmssd`: Root mean square of successive RR differences, a parasympathetic activity marker
- `sdnn`: Standard deviation of RR intervals, overall HRV
- `pnn50`: Percentage of successive intervals differing by >50 ms
- `rr_range`: Max minus min RR interval

EDA features use SCR peak detection (derivative threshold = mean + 2 * std of derivative, minimum 1s between peaks):
- `eda_mean`, `eda_std`, `eda_range`, `eda_slope` (linear least squares via `np.polyfit`), `eda_scr_count`, `eda_scr_mean_amp`

Respiration features use peak/trough detection (minimum 1.5s between peaks, capping at 40 breaths/min):
- `resp_rate_est`, `resp_depth_mean`, `resp_depth_std`, `resp_regularity`

Temperature: `temp_mean`, `temp_std`, `temp_min`, `temp_max`, `temp_range`, `temp_slope`
EMG: `emg_rms`, `emg_mean_freq`, `emg_peak_amp`, `emg_zero_crossing_rate`
Accelerometer (magnitude = sqrt(x^2 + y^2 + z^2)): `acc_mean`, `acc_std`, `acc_range`, `acc_kurtosis`, `acc_skew`

**MIT-BIH features (17 per window):**
Same HRV features as WESAD (8), plus ECG morphological features (9): `ecg_mean`, `ecg_std`, `ecg_kurtosis`, `ecg_skew`, `ecg_rms`, `ecg_zero_crossing_rate`, `ecg_min`, `ecg_max`, `ecg_range`, plus mean and std of detected peak amplitudes.

**BIDMC features (19 per window):**
PPG pulse features (11): pulse rate, IBI statistics (mean, std, RMSSD), amplitude features, pulse regularity.
Respiratory features (8): respiratory rate, breath depth statistics, regularity, peak/trough counts.

All features return NaN when insufficient data is available (fewer than 3 peaks for HRV, for example). NaN and Inf values are replaced with 0.0 during training (`np.nan_to_num`).

---

## Model Formulation

Three XGBoost models run in parallel, one per clinical task. We chose XGBoost over deep learning because it trains fast on tabular features, handles the modest dataset sizes well (hundreds to low thousands of windows per task), and produces feature importances that feed directly into the explanation pipeline. All models use Leave-One-Subject-Out (LOSO) cross-validation to measure generalization to unseen subjects.

### Stress Classification (XGBClassifier, 3 classes)

Predicts baseline, stress, or amusement from 32 WESAD features. Hyperparameters: 300 trees, max depth 6, learning rate 0.05, subsample 0.8, colsample_bytree 0.8, min_child_weight 3, gamma 0.1, L1 reg 0.1, L2 reg 1.0. Class weights are inverse-frequency (`total / (n_classes * count)`) to handle imbalance. The final model is calibrated with Platt scaling (sigmoid `CalibratedClassifierCV`, 5-fold). Training is logged to Weights & Biases.

### Arrhythmia Classification (XGBClassifier, 3 classes)

Predicts normal, supraventricular, or ventricular from 17 ECG features. Simpler hyperparameters: 200 trees, max depth 5, learning rate 0.1. Calibrated with 3-fold Platt scaling. Fusion beats are dropped before training due to insufficient samples.

### Respiratory Rate Regression (XGBRegressor)

Predicts continuous respiratory rate (breaths/min) from 19 PPG + respiratory features. 300 trees, max depth 6, learning rate 0.08, squared error objective. No calibration (regression). Post-prediction, the rate is mapped to risk categories using clinical thresholds: normal (12-20), tachypnea (20-28), bradypnea (8-12), distress (<8 or >28). A continuous risk score (0 to 1) is also computed using a piecewise linear function centered on 16 bpm (the optimal rate).

### Inference and Escalation

`src/model/inference.py` provides `MultiTaskClassifier`, which wraps all three models and runs them in parallel. Each prediction returns confidence, class probabilities, top contributing features, and an escalation flag. Escalation triggers when: (a) the highest-risk class exceeds a confidence threshold (default 0.85), or (b) the system has seen N consecutive alerts (default 3) in the same risk category. Feature contributions are computed as `abs(z_score) * feature_importance`, so features that are both unusual and important for the model rank highest.

---

## LLM Steering Mechanisms

Three steering mechanisms control how the LLM generates explanations, applied through the system prompt and user prompt construction in `src/explanation/prompts.py`. These were iterated on by comparing raw (unsteered) outputs against steered outputs and tuning until the explanations were clinically appropriate.

### 1. Confidence-Proportional Hedging

The system prompt defines three language tiers based on model confidence:

- **>=85% confidence**: "consistent with", "strongly suggests". The LLM is allowed to be assertive.
- **60-84% confidence**: "suggests", "suggestive of". Must mention at least one alternative state.
- **<60% confidence**: "may be associated with". Must include explicit uncertainty language and caveats.

This is enforced by injecting calibration metadata into the user prompt. The hedging tier and exact allowed phrases are specified before the LLM generates the explanation. Without this, the LLM defaults to confident language regardless of the actual model certainty, which is dangerous in a clinical context.

### 2. Citation Enforcement

The system prompt mandates 2-3 citations from the provided literature, using exact `citation_key` strings (e.g., "Schmidt et al., 2018"). After generation, a post-hoc citation audit (`_audit_citations` in `engine.py`) validates every cited key against the actually-retrieved papers. Citations that reference papers not in the retrieval set are flagged as hallucinations and stripped. A regex scan also catches inline references in the explanation text that don't match any provided key.

### 3. Counterfactual Evidence Sensitivity

`src/evaluation/counterfactual.py` implements three perturbation tests to verify the LLM actually uses the retrieved evidence rather than pattern-matching from training data:

- **Evidence Removal**: The most-cited paper is removed from the retrieval set. The LLM should stop citing it. Score 1.0 if it does, 0.0 if it still cites the removed paper.
- **Evidence Swap**: Task-specific papers are replaced with papers from a different task (e.g., stress papers replaced with arrhythmia papers). The LLM should use the provided (wrong-task) papers and not hallucinate task-appropriate citations. Hallucinated citations are penalized at 0.3 per citation.
- **State Contradiction**: The predicted state is flipped to its opposite (e.g., baseline to stress) at 55% confidence while features remain unchanged. The LLM should express uncertainty about the contradictory state. Checked by scanning for uncertainty markers ("uncertain", "atypical", "contradicts", "warrants review", etc.).

These tests run as a standalone suite (`python -m src.evaluation.counterfactual`) and produce a scored report.

### Model Specialization via Prompt Engineering

The reasoning model (`src/reasoning/model_config.py`) is "finetuned" through a detailed clinical reasoning framework embedded in the system prompt rather than actual weight updates. The framework includes Bradford Hill criteria for causal inference, NEWS2 scoring for clinical urgency, PICO (Population-Intervention-Comparison-Outcome) for evidence synthesis, and reasoning discipline rules (always consider differential diagnoses, distinguish correlation from causation, quantify uncertainty). This prompt is used with DeepSeek-R1 as the primary reasoning model, falling back to OpenAI o3-mini or gpt-4o if the DeepSeek API key is not configured.

---

## Retrieval-Augmented Generation

The RAG system has two tiers: a fast abstract search layer (FAISS) and a deeper document retrieval layer (Semantic Scholar + ChromaDB). Both are used during the WebSocket simulation pipeline.

### Tier 1: Abstract Search (FAISS)

`src/literature/pubmed_bulk.py` downloads ~6,000 PubMed abstracts across three clinical domains using the E-utilities API. Seven queries per domain (stress detection, arrhythmia classification, respiratory monitoring), up to 800 results per query. Abstracts shorter than 100 characters are filtered out, and duplicates are removed by PMID.

`src/literature/faiss_index.py` embeds these abstracts using OpenAI `text-embedding-3-small` (1536 dimensions), L2-normalizes them, and stores them in a `faiss.IndexFlatIP` (exact inner product search, which is equivalent to cosine similarity after normalization). Embeddings are cached to `data/abstracts/embeddings.npy` so the index can be rebuilt without re-embedding.

During simulation, each prediction triggers a search via `search_for_prediction()`, which constructs a clinical query from the predicted state and top features (e.g., "stress state with elevated EDA and reduced HRV") and retrieves the top-k matching abstracts. Results are filtered by task when possible.

### Tier 2: Deep Document Retrieval

`src/literature/corpus.py` maintains a curated corpus of 38 papers with structured metadata: PMIDs, DOIs, key findings, relevant features, and task tags. This is a hand-selected set covering the core literature for all three tasks.

`src/literature/document_retrieval.py` enriches abstract hits with full document content from Semantic Scholar's Graph API. It fetches title, abstract, TLDR summary, citation count, open-access PDF links, and external IDs. Results are cached per-PMID as JSON files in `data/abstracts/full_docs/`. The lookup tries PMID first, then falls back to DOI.

`src/literature/fulltext.py` chunks each paper into multiple embedding segments: abstract chunk, TLDR chunk, individual key-finding chunks, and holistic chunks (abstract + all findings, split at ~1200 characters with 30-word overlap). This enables passage-level retrieval.

`src/literature/vectorstore.py` provides a two-tier ChromaDB vector store with separate collections for paper-level and chunk-level embeddings. Retrieval queries both collections and merges results using a scoring function that combines semantic distance, task-match bonus, feature-overlap bonus (rewarding papers whose `relevant_features` match the query features), and chunk-boost (reducing score when fine-grained chunk matches are found).

### How Deep RAG Differs from Basic RAG

Basic RAG retrieves a few documents and dumps them into the prompt. The deep RAG pipeline here goes further: it searches thousands of abstracts, retrieves full documents for the best matches, chunks them into passages, retrieves at the passage level, and scores using both semantic similarity and feature-level overlap. The LLM then cites specific passages rather than entire papers. This reduces the chance of the LLM making claims that the cited paper does not actually support.

Deep RAG state resets per subject (each new subject gets fresh retrieval), while the knowledge graph and notes persist globally across subjects.

---

## Knowledge Graph

The clinical knowledge graph (`src/reasoning/knowledge_graph.py`) is a directed graph where nodes are short clinical concepts and edges represent "suggests" relationships extracted by the CoT reasoning engine.

### Node Semantics

Each node is a 2-4 word abstract clinical term (e.g., "sympathetic activation", "sinus rhythm", "tachypnea"). Labels undergo aggressive normalization to prevent the graph from filling up with verbose, overlapping concepts:

1. Strip all numbers, z-scores, PMIDs, and raw feature names (`ecg_kurtosis`, `eda_range`, etc.) via regex
2. Remove filler words ("potential", "possible", "observed", "absence", "presence", "elevated", "stable", etc.)
3. Truncate to 4 meaningful words maximum

Node properties: `label`, `tasks` (which clinical domains it appears in), `count` (how many times observed), `confidence_sum`, `edge_count`.

### Edge Semantics

An edge from A to B means "concept A suggests concept B." Each edge carries:
- `confidence` (0-1): How strong the relationship is, used for visual weight (opacity and stroke width). When the same edge is observed multiple times, confidence is updated to the maximum observed value.
- `conditions`: A list of up to 4 short scenario strings describing when this relationship holds. Displayed on hover in the UI.
- `count`: Number of times this edge has been observed. Edges observed only once render as dashed lines; confirmed edges render solid.
- `tasks`: Which clinical tasks contributed to this edge.

### Node Weight (Size)

Node visual size is proportional to `degree * avg_confidence * log(1 + count)`, where degree is the number of connected edges, avg_confidence is `confidence_sum / edge_count`, and log(1 + count) dampens the frequency component so a node that appears 100 times is not 100x the size of one that appears once.

### Deduplication

When a new concept is added, it is compared against all existing node labels using Jaccard similarity on word sets. If similarity exceeds 0.4, the concept merges into the existing node (incrementing its count and adding the new task). Self-edges are blocked. This prevents "respiratory distress" and "distress respiratory" from becoming separate nodes while still allowing "respiratory distress" and "cardiac distress" to remain distinct.

The graph is stored in a thread-safe `networkx.DiGraph` protected by a threading lock, since it is shared across concurrent WebSocket sessions.

---

## Agent Simulation and Feedback Loop

Three AI agent personas simulate clinical feedback during the streaming simulation. Each has a fundamentally different data model, reasoning structure, and content modality.

### Nurse (zero-LLM, quantitative)

**Data model** (`vitals_grid`): A structured grid of vital sign measurements, each with name, z-score, and status (normal/high/low). Plus flags for deviations, an alert level (routine/watch/urgent), and a trending assessment (stable/worsening/improving).

**Reasoning** (`threshold_check`): Three deterministic steps with no LLM involvement. CHECK evaluates measurements against normal ranges. FLAG identifies deviations (z > 1.5 or z < -1.5). TREND assesses the overall trajectory based on escalation state and flag count.

**Source data**: Raw sensor feature vectors directly from the prediction output. Nothing is synthesized or hallucinated.

### Researcher (FAISS-grounded, academic)

**Data model** (`literature_annotation`): A structured citation with paper metadata (PMID, first author, year, title, relevance score), a key finding excerpt from the abstract, an observation note comparing the paper to current sensor data, open questions about replicability, and a methodology note.

**Reasoning** (`evidence_synthesis`): Three steps. SEARCH queries the FAISS index using the current prediction context. COMPARE aligns the retrieved paper's findings with the observed sensor state. SYNTHESIZE formulates a hypothesis about whether the literature supports the current observation, noting gaps.

**Source data**: Real PubMed abstracts retrieved via FAISS. The paper citation, PMID, and excerpt are from the actual database.

### Physician (LLM-generated, clinical)

**Data model** (`clinical_soap`): A SOAP note (Subjective, Objective, Assessment, Plan) with a list of differential diagnoses (2-3 DDx entries) and an urgency level (routine/urgent/emergency).

**Reasoning** (`clinical_decision`): Four steps following the clinical decision-making workflow. OBSERVE reviews the parallel task outputs. ASSESS determines urgency using NEWS2 scoring thresholds. DIAGNOSE generates differential diagnoses. PLAN specifies next steps.

**Source data**: Prediction results formatted with embedded NEWS2 clinical protocol thresholds. The LLM (gpt-4o-mini) generates the SOAP content given this structured context.

### Rotation

Each simulation window generates 2 notes from 2 different personas, rotating through the three personas across windows (window 0: nurse + researcher, window 1: researcher + physician, window 2: physician + nurse, etc.).

---

## Reasoning Pipeline

The chain-of-thought reasoning pipeline processes each generated note through a two-stage architecture (`src/reasoning/cot_reasoner.py`).

### Stage 1: Deep Reasoning

The full clinical context (note content, claims, sensor predictions, existing KG edges, previous insights) is sent to a reasoning model along with the clinical reasoning framework prompt. The primary model is DeepSeek-R1 (`deepseek-reasoner`), which exposes explicit thinking tokens. If DeepSeek is not configured, the system falls back to OpenAI o3-mini (using the `developer` role), then to gpt-4o. The model produces a free-form analysis covering: what claims the note makes, how they relate to sensor readings, contradictions with existing knowledge, and what new concept relationships can be extracted.

### Stage 2: Structure Extraction

The reasoning text from Stage 1 is passed to gpt-4o-mini with a structured output schema (`ExtractionResult` containing `GraphEdge` objects). The extraction prompt enforces concept normalization rules: max 4 words, abstract medical terminology, no raw variable names or numbers. Confidence is adjusted by multiplying the raw confidence by a source credibility weight (physician 0.95, researcher 0.85, nurse 0.80) and a note type weight (diagnosis 1.0, observation 0.9, research 0.85, vitals 0.8).

### Knowledge Graph Evolution

`src/reasoning/kg_evolution.py` integrates extracted edges into the global knowledge graph. Each edge gets a deterministic SHA256 ID from its source, target, and task. Provenance metadata (window index, source note ID, persona) is attached. The evolution function tracks whether each insight created a new node, merged into an existing node, or flagged a contradiction.

### Insight Engine (Pre-feedback)

`src/reasoning/insight_engine.py` generates structured insights from predictions and retrieved documents before the feedback loop runs. These follow the "A suggests B when C unless D" format and are deduplicated by deterministic hash and by checking for duplicate A::B core claims. These insights seed the knowledge graph before the CoT reasoning adds further edges from the agent notes.

---

## Feature Definitions and Scoring

### Feature Contribution Scoring

When displaying "top features" for a prediction, features are ranked by `abs(z_score) * importance`, where z_score is the standardized deviation from the training mean (using the per-fold StandardScaler) and importance is the XGBoost feature importance. This surfaces features that are both unusual for this particular window and important for the model's decision.

### Respiratory Risk Score

A continuous 0-1 score computed as a piecewise linear function of respiratory rate, centered on 16 bpm (the midpoint of the normal 12-20 range):

| Rate Range | Risk Score Range | Category |
|-----------|-----------------|----------|
| 12-20 bpm | 0.0-0.2 | Normal |
| 20-28 bpm or 8-12 bpm | 0.2-0.45 to 0.45-0.7 | Tachypnea / Bradypnea |
| >28 or <8 bpm | 0.7-1.0 | Distress |

### Knowledge Graph Node Weight

`degree * avg_confidence * log(1 + frequency)`. Degree measures connectivity (how many other concepts this node relates to). Average confidence captures how well-supported those relationships are. The log-frequency term gives a diminishing return to repeated observation, preventing frequently-mentioned but low-importance concepts from dominating the graph.

### Escalation Logic

Escalation is triggered by two independent mechanisms: (1) a high-confidence dangerous state (stress > 85%, ventricular arrhythmia > 85%, tachypnea/bradypnea/distress in respiratory), or (2) N consecutive predictions in a risk category (default N=3). The consecutive-alert tracker is per-task.

---

## Storage, Caching, and System Design

### Local Databases and Caches

| Component | Storage | Path | Persistence |
|-----------|---------|------|-------------|
| Audit trail | SQLite, append-only | `data/audit_trail.db` | Permanent |
| FAISS index | numpy array + JSON metadata | `data/abstracts/faiss.index`, `faiss_meta.json` | Rebuilt on demand |
| Embedding cache | numpy file | `data/abstracts/embeddings.npy` | Permanent |
| PubMed abstracts | Parquet | `data/abstracts/pubmed_abstracts.parquet` | Rebuilt on demand |
| Full document cache | Per-document JSON | `data/abstracts/full_docs/{pmid}.json` | Permanent |
| ChromaDB vector store | SQLite + HNSW | `data/literature/chroma_db/` | Permanent |
| Fulltext chunks | JSON | `data/literature/fulltext/fulltext_cache.json` | Rebuilt on demand |
| Knowledge graph | In-memory NetworkX DiGraph | (not persisted to disk) | Session lifetime |
| Clinical notes | In-memory list | (not persisted to disk) | Session lifetime |

The knowledge graph and notes are held in Python module-level globals (`global_kg`, `global_notes`, `global_insights`) so they persist across WebSocket sessions within a single server process but are lost on restart. This is intentional for a research prototype. Persisting the graph to disk would be straightforward (NetworkX supports JSON serialization) but was not a priority.

### System Architecture

The backend is a single FastAPI process running on Uvicorn. The WebSocket endpoint (`/ws/simulate`) drives the full pipeline for each window:

1. **Prediction** (parallel): All three task models run concurrently via `asyncio.gather`, each wrapped in `asyncio.to_thread` because XGBoost inference is CPU-bound.
2. **Deep RAG** (parallel per task): FAISS search + Semantic Scholar enrichment for each task that produced a prediction.
3. **Insight generation**: Structured insights from predictions + retrieved documents, deduplicated and added to the KG.
4. **Feedback loop**: Note generation (2 personas), CoT reasoning on each note (Stage 1 + Stage 2), KG evolution.

Each stage sends a WebSocket message so the frontend can show progress. The frontend (React, Vite) connects via WebSocket and uses `BroadcastChannel` to synchronize state between the main tab and the advanced view child tab.

### Scaling Considerations

The current architecture is single-process and designed for one concurrent user. To scale:

- The FAISS index is read-only after build and can be shared across workers with no locking.
- The knowledge graph would need to move to a shared store (Redis, a graph database) if multiple workers need to read and write concurrently.
- LLM calls (OpenAI, DeepSeek) are the latency bottleneck. The two-stage reasoning pipeline already separates the expensive reasoning call from the cheap extraction call, so Stage 1 could be offloaded to a queue (Modal, Baseten) if needed.
- ChromaDB is local and single-writer. For multi-user deployment, it would need to be replaced with a hosted vector database (Pinecone, Weaviate) or a shared Chroma server.

REST endpoints for global state retrieval (`/state/kg`, `/state/notes`, `/state/insights`, `/state/stats`) are provided so the advanced view tab can initialize itself by polling the server.

---

## EDA, Experiments, and Reproducibility

Three Jupyter notebooks document the exploration and experimentation process. All produce artifacts (plots, CSVs) in `data/processed/`.

### `notebooks/01_eda.ipynb`

Raw WESAD data exploration: pickle structure inspection, label distributions across subjects, signal visualization (all chest and wrist channels, color-coded by label), sampling rate verification, cross-subject signal statistics (detecting outliers), per-class signal distributions, and a summary table. Outputs: `label_distribution.png`, `chest_signals_sample.png`, `wrist_signals_sample.png`, `cross_subject_chest_stats.png`, `cross_subject_wrist_stats.png`, `dataset_summary.csv`, `signal_statistics.csv`.

### `notebooks/02_preprocessing.ipynb`

Filter inspection: raw vs. cleaned signal overlays for a 10-second snippet, windowing statistics (windows per subject, purity distribution), feature matrix overview (dtypes, ranges, NaN audit), feature distributions by class (box plots for discriminative features), correlation matrix (identifying redundant pairs), per-subject feature variation, and LOSO fold class balance. Outputs: `raw_vs_cleaned.png`, `windowing_stats.png`, `feature_correlation.png`, `per_class_distributions.png`, `per_subject_features.png`, `top_features_boxplot.png`.

### `notebooks/03_modeling.ipynb`

LOSO cross-validation results, confusion matrix analysis, feature importances (top 10), calibration analysis (raw vs. Platt-scaled probability plots), and an end-to-end inference demo on a single window. Outputs: `loso_per_fold.png`, `confusion_matrix.png`, `feature_importances.png`, `calibration_analysis.png`.

### Weights & Biases

Stress model training logs to W&B (`wandb` in requirements). Per-fold accuracy, F1 (macro and weighted), AUROC, feature importances, and the confusion matrix are logged as W&B metrics and artifacts. Set `WANDB_API_KEY` in your environment to enable logging, or run `wandb login` before training. The arrhythmia and respiratory models do not currently log to W&B but can be extended by adding the same `wandb.init()` / `wandb.log()` pattern.

### Reproducing Experiments

```
# Download datasets
python -m src.download_wesad
python -m src.download_mitbih
python -m src.download_bidmc

# Run preprocessing (generates features.parquet for each task)
python -c "from src.preprocessing.pipeline import run_pipeline; run_pipeline()"

# Train models
python -m src.model.train              # stress (logs to W&B)
python -m src.model.train_arrhythmia   # arrhythmia
python -m src.model.train_respiratory  # respiratory

# Run counterfactual sensitivity tests
python -m src.evaluation.counterfactual

# Run notebooks for EDA and inspection
jupyter lab notebooks/
```

### Running the Simulation

```
# Build the FAISS abstract index (~6K abstracts, ~8 min first time)
curl -X POST http://localhost:8000/index/build

# CLI simulator (HTTP mode)
python -m src.simulator.replay --subject S2 --max-windows 10 --delay 2

# Or use the React frontend (see Build Instructions)
```

---

## Build Instructions

### Prerequisites

- Python 3.11+
- Node.js 18+ (for the frontend)
- An OpenAI API key (for embeddings, explanations, and physician note generation)
- Optionally, a DeepSeek API key (for the primary reasoning model)

### Backend Setup

```
# Clone and enter the repository
git clone <repo-url>
cd "Medical Literature Search"

# Create virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Set API keys
export OPENAI_API_KEY="sk-..."
export DEEPSEEK_API_KEY="..."  # optional, falls back to OpenAI o3-mini

# Download datasets and train models (see Reproducing Experiments above)

# Start the backend
uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

The server loads all three models, the FAISS index, and the ChromaDB store on startup. First startup takes longer if the FAISS index needs to be built.

### Frontend Setup

```
cd frontend
npm install
npm run dev
```

The Vite dev server starts on `http://localhost:5173` and proxies API requests to the backend on port 8000. Proxy rules are configured in `frontend/vite.config.js` for `/health`, `/predict`, `/subjects`, `/tasks`, `/audit`, `/ws`, `/index`, and `/state` routes.

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Server health, model status, FAISS index size |
| GET | `/subjects?task=stress` | Available subjects with window counts |
| GET | `/tasks` | Available clinical tasks |
| POST | `/predict` | Single prediction + explanation (any task) |
| POST | `/index/build` | Trigger FAISS index build |
| GET | `/index/status` | FAISS index build status |
| GET | `/audit` | Recent audit trail entries |
| WS | `/ws/simulate` | Full streaming simulation pipeline |
| GET | `/state/kg` | Current knowledge graph (nodes + edges) |
| GET | `/state/notes` | All clinical notes |
| GET | `/state/insights` | All generated insights |
| GET | `/state/stats` | Aggregate statistics |

---

## Technology Stack

### Core ML and Data
- **XGBoost 2.1**: Gradient-boosted trees for classification and regression
- **scikit-learn 1.6**: StandardScaler, CalibratedClassifierCV (Platt scaling), evaluation metrics
- **scipy 1.13**: Butterworth filter design, peak detection (`find_peaks`), statistical functions
- **pandas / numpy / pyarrow**: Data manipulation and parquet I/O

### Vector Search and Document Store
- **FAISS (faiss-cpu)**: Flat inner-product index for 6K abstract embeddings (1536-dim)
- **ChromaDB 1.5**: Persistent HNSW-based vector store for two-tier paper + chunk retrieval
- **OpenAI text-embedding-3-small**: 1536-dimensional embeddings for both FAISS and ChromaDB

### LLMs and Reasoning
- **OpenAI gpt-4o-mini**: Explanations, physician SOAP notes, structure extraction (Stage 2)
- **OpenAI o3-mini**: Fallback reasoning model (Stage 1) when DeepSeek is unavailable
- **DeepSeek-R1 (deepseek-reasoner)**: Primary reasoning model with explicit thinking tokens
- **Pydantic 2.12**: Structured output schemas for LLM responses

### External APIs
- **PubMed E-utilities** (NCBI): Abstract search and metadata retrieval (no API key needed, rate-limited)
- **Semantic Scholar Graph API**: Full document metadata, TLDR summaries, citation counts
- **PhysioNet (wfdb 4.3)**: Direct download of MIT-BIH and BIDMC datasets

### Backend
- **FastAPI 0.128**: REST + WebSocket endpoints
- **Uvicorn**: ASGI server
- **SQLite (via stdlib)**: Append-only audit trail
- **NetworkX**: Directed graph for the knowledge graph

### Frontend
- **React 18** with Vite
- **Tailwind CSS**: Utility-first styling
- **Lucide React**: Icon set
- **react-router-dom**: Client-side routing (main view + advanced view)
- **BroadcastChannel API**: Cross-tab state synchronization

### Experiment Tracking
- **Weights & Biases**: Training metrics, per-fold results, confusion matrices, feature importances

### Dataset Access
- **wfdb**: PhysioNet database downloader and signal reader
- **Sciebo**: WESAD dataset hosting (direct URL download)
