# LogPulse (Log Analysis Agent) — Complete Project Audit & Beginner-Friendly Technical Documentation

_Audited directly from source code at `D:\SEM-07\Placements\74.bosch\milestone1and2-main\milestone1and2-main` on 2026-12-08._

> **Truthfulness & Ground-Truth Notice:**
> Every claim in this document comes from reading the actual Python source code, Markdown reports, JSON/CSV artifacts, and sample `.log` files present in this workspace. Where a file or directory is absent (such as `/dataset/`, `/hackathon-kit/`, `/reports_full/`, and `/models_full/`), or where a feature has not been executed or implemented, this document explicitly says **NOT IMPLEMENTED**, **NOT VERIFIED**, or **NOT FOUND**.

---

## Chapter 1: What is LogPulse?

In the hackathon context, the project is titled **LogPulse – Predictive Incident Intelligence**. Inside the actual codebase, however, the name "LogPulse" does not appear; the software calls itself **Log Analysis Agent** (packages `log_agent/` and `log_agent_app/`).

In plain English, what the codebase actually is today is **an explainable log anomaly-detection and triage assistant**:
1. It takes plain-text system log files (from supercomputers, cloud platforms, or distributed storage systems).
2. It breaks logs into short sequential chunks ("windows") of 10, 40, or 100 consecutive log lines.
3. It calculates numerical statistics on each window (error rate, warning rate, event speed, template diversity, and counts of specific log patterns).
4. It uses a classical machine-learning algorithm (**Isolation Forest**) combined with a statistical **rate-spike detector** to give each window an anomaly score between `0.0` and `1.0`.
5. For any window that looks unusual, it uses **SHAP** (an explainability method) and **z-scores** to list *which numbers looked strange* and shows the exact log lines responsible.
6. In the interactive demo app (`log_agent_app/`), a user can upload a log file, inspect the timeline and SHAP charts, and ask a local Large Language Model (**Ollama**) to summarize those findings in plain English with line-number citations.

What it is **not** yet: it does **not** predict future failures before they happen, it does **not** trace root causes across connected services, and it does **not** use an autonomous multi-step AI agent framework (like LangGraph or CrewAI).

---

## Chapter 2: Why are we building it?

Modern software systems, cloud clusters (like OpenStack), storage clusters (like HDFS), and supercomputers (like Blue Gene/L) write thousands of text lines every minute into log files. When something breaks:
- Engineers have to manually scroll through thousands of cryptic lines.
- Different systems write logs in completely different formats.
- A failure might be accompanied by subtle changes (a sudden burst of `WARNING` lines, new never-before-seen error messages, or abnormal repetition of normally rare events) that are hard to spot by eye.

The Bosch BGSW Hackathon goal (`BGSW_Hackathon_Prep_Guide.md`, `Milestone1_Dataset_Exploration.md`) was to build an **on-premises, explainable, domain-grounded log intelligence tool** that detects incidents, explains why they were flagged, and helps engineers triage issues faster without sending sensitive logs to the cloud.

---

## Chapter 3: What problem does it solve?

Today, the implemented codebase solves a **focused subset** of that vision:
1. **Cross-format log normalization:** It converts heterogeneous log formats (BGL, OpenStack, HDFS, plus a generic fallback parser for unknown formats like OpenSSH) into one common table schema (`line_id`, `timestamp`, `source`, `component`, `level`, `event_template_id`, `entity_id`, `raw_line`).
2. **Unsupervised anomaly flagging without needing labels on new files:** When you upload an unlabelled log file in `log_agent_app`, it learns what "normal" looks like from the earlier lines of that file and flags unusual stretches.
3. **Human-readable explanations ("Why was this flagged?"):** Instead of just saying "Window 42 is anomalous," it computes SHAP feature attributions, baseline z-scores, and top evidence lines, and optionally passes those structured facts to a local Ollama LLM (`llama3.2:3b` or `qwen2.5:7b`) to write a short cited summary.

---

## Chapter 4: What has actually been implemented?

Based on source code inspection:
- **Milestone 1 (Dataset Exploration — `scripts/explore_dataset.py`)**: **Done and verified** via outputs in `reports/` (`exploration_stats.json`, `summary_per_system.csv`, `inventory.csv`, `unified_events.csv`, and 6 PNG charts). Note that the underlying `dataset/loghub/` folder is excluded by `.gitignore` and not present in this repository copy.
- **Milestone 2 (2k-Sample Anomaly Detection & XAI — `log_agent/`)**: **Done and verified** via outputs in `reports/` (`m2_bgl.json`, `m2_hdfs.json`, `m2_openstack.json`, `m2_anomalies.json`, `m2_anomalies.md`, `m2_run_output.txt`, and 10 PNG charts). However, on the only labelled 2k dataset (BGL), it **missed all four accuracy targets** (Precision 0.485, Recall 0.485, F1 0.485, FPR 0.198).
- **Interactive Upload & Local LLM Demo App (`log_agent_app/`)**: **Implemented in code** (`engine.py`, `narrator.py`, `app.py`, `cli.py`) with 4 sample 2k `.log` files in `log_agent_app/demo_files/`. Cannot run directly in this environment right now because `hackathon-kit/.venv` and dependencies (`pandas`, `sklearn`, `shap`, `drain3`, `streamlit`, etc.) are not installed in the system Python, and `dataset/loghub/` is missing (which breaks the `"generic"` fallback mode's `pooled_model()`).
- **Full-Data & DeepLog LSTM Pipeline (`log_agent/fetch.py`, `full_data.py`, `full_bgl.py`, `full_hdfs.py`, `full.py`)**: **Written in Python code, NOT EXECUTED / NOT EVALUATED.** No `dataset/full/`, `reports_full/`, or `models_full/` directories exist in this workspace, and `docs/Log_Anomaly_Detection_Technical_Documentation.docx` confirms the full run was stopped before model fitting.
- **Predictive Failure Forecasting, Event Correlation, Root Cause Analysis (RCA), Multi-Agent Orchestration (LangGraph/CrewAI), Live Streaming, Backend REST API**: **NOT IMPLEMENTED.**

---

## Chapter 5: Complete project folder structure

```text
milestone1and2-main/
├── .gitignore                                # Excludes /dataset/ and /hackathon-kit/
├── BGSW_Hackathon_Prep_Guide.md              # Hackathon strategy & tech-stack prep notes
├── Milestone1_Dataset_Exploration.md         # Summary of 16-source Loghub exploration
├── Milestone2_Anomaly_Detection.md           # Summary of M2 detector, ablations & limitations
├── Model_and_Metrics_Explained.md            # Plain-English explanation of M2 models/metrics
│
├── docs/
│   ├── Log_Anomaly_Detection_Technical_Documentation.docx   # Prior Word technical doc
│   └── ~$g_Anomaly_Detection_Technical_Documentation.docx   # MS Word lock temp file (162 bytes)
│
├── scripts/
│   └── explore_dataset.py                    # Milestone 1 exploration & chart generator
│
├── log_agent/                                # Core ML & evaluation package (Milestone 2 + unexecuted full-data code)
│   ├── __init__.py
│   ├── PROTOCOL.md                           # Pre-registered evaluation protocol for full BGL/HDFS
│   ├── data.py                               # Loads 2k *_structured.csv for BGL, OpenStack, HDFS
│   ├── features.py                           # Windowing, 11 shared (a__) & per-source (b__, tpl__) features
│   ├── detect.py                             # Rolling IsolationForest + Spike Detector + ECDF rank ensemble
│   ├── pipeline.py                           # Validation calibration, test eval, ablations, latency timing
│   ├── evaluate.py                           # Moving-block bootstrap 95% CIs & random/flag-all baselines
│   ├── explain.py                            # SHAP TreeExplainer, z-scores, evidence ranking, grouping
│   ├── cross.py                              # Pooled generic-feature IsolationForest across 3 sources
│   ├── early_warning.py                      # Post-hoc lead-time analysis & unlabelled sanity checks
│   ├── report.py                             # Writes reports/m2_*.json, m2_anomalies.md, PNG plots
│   ├── run.py                                # CLI entry point (`python -m log_agent.run`)
│   ├── app.py                                # Read-only Streamlit dashboard over reports/m2_*.json
│   ├── fetch.py                              # Downloads full BGL.zip & HDFS_v1.zip from Zenodo (unconnected)
│   ├── full_data.py                          # Online Drain3 parser & Parquet/NPZ cache for full logs
│   ├── full_bgl.py                           # Full BGL pipeline (100-line windows; unexecuted)
│   ├── full_hdfs.py                          # Full HDFS pipeline (IsolationForest + DeepLog LSTM; unexecuted)
│   └── full.py                               # Orchestrator for `--data full` (unexecuted)
│
├── log_agent_app/                            # User-facing interactive app (Streamlit + CLI + Ollama)
│   ├── __init__.py
│   ├── README.md                             # App startup, demo flow, and honest limitations
│   ├── engine.py                             # Format detection, Drain3 parsing, detector & findings builder
│   ├── narrator.py                           # Local Ollama client, prompt safety, citation checker
│   ├── app.py                                # Interactive Streamlit UI (upload, charts, SHAP, chat)
│   ├── cli.py                                # Interactive ASCII-safe terminal REPL
│   └── demo_files/                           # Four 2,000-line raw .log sample files
│       ├── bgl_2k_sample.log                 # 2,000 lines, 315,151 bytes (143 alert lines)
│       ├── hdfs_2k_sample.log                # 2,000 lines, 285,848 bytes (unlabelled)
│       ├── openssh_2k_sample.log             # 2,000 lines, 223,217 bytes (unlabelled)
│       └── openstack_2k_sample.log           # 2,000 lines, 593,120 bytes (unlabelled)
│
├── reports/                                  # Pre-generated outputs from M1 & M2 (2k sample runs)
│   ├── inventory.csv, summary_per_system.csv, exploration_stats.json, unified_events.csv (32,000 events)
│   ├── m2_bgl.json, m2_hdfs.json, m2_openstack.json, m2_anomalies.json, m2_anomalies.md, m2_run_output.txt
│   └── 16 PNG charts (6 from M1 + 10 from M2)
│
└── results_2k_snapshot/                      # Backup snapshot of log_agent/ & reports/ before full.py/models_dir edits
    ├── Milestone2_Anomaly_Detection.md, Model_and_Metrics_Explained.md, PROTOCOL.md
    ├── log_agent/                            # Older copy (lacks full.py & models_dir saving)
    └── reports/                              # Byte-for-byte identical copy of reports/
```

**Missing from this directory copy (excluded in `.gitignore`):**
- `dataset/loghub/` (the 16 Loghub 2k datasets)
- `dataset/full/` (the full BGL / HDFS_v1 datasets)
- `hackathon-kit/` (the Python 3.11 `.venv` virtual environment)

---

## Chapter 6: Dataset sources and descriptions

### Where the data came from
1. **Loghub 2k benchmark (`dataset/loghub/`):** Cloned from the public `logpai/loghub` repository. It contains **16 systems**, each with exactly **2,000 lines** (32,000 lines total, verified in `reports/summary_per_system.csv` and `reports/unified_events.csv`). Four of those raw `.log` files are copied into `log_agent_app/demo_files/`.
2. **Full Loghub Zenodo archive (`log_agent/fetch.py`):** Configured to download `BGL.zip` (57,489,019 bytes) and `HDFS_v1.zip` (186,645,559 bytes) from `https://zenodo.org/records/8196385/files/`. Never downloaded/present in this repo copy.

### Why BGL, HDFS, and OpenStack represent different environments
- **BGL (Blue Gene/L Supercomputer):** Hardware/kernel/application RAS logs from a 131,072-processor supercomputer. Failures look like node card alerts, memory parity errors, socket disconnections, and kernel panics across 1,778 hardware locations.
- **HDFS (Hadoop Distributed File System):** Storage-layer logs tracking data blocks (`blk_<id>`) across NameNode and DataNodes. Healthy behavior follows strict block lifecycle sequences (allocate → receive → addStoredBlock → serve → delete).
- **OpenStack (Cloud IaaS):** Multi-service REST API & hypervisor logs (`nova.osapi_compute`, `nova.compute.manager`, `nova.virt.libvirt`) tracking HTTP requests, response latencies, and VM lifecycle actions tied to request/instance UUIDs.

**Does the project process them independently?**
- **Yes, primarily independently.** In `log_agent/`, each source has its own parser rules (`data.py`), its own source-specific features (`b__*` in `features.py`), its own rolling Isolation Forest and template vocabulary (`detect.py`), and its own threshold (`pipeline.py`).
- **One cross-system experiment (`cross.py`):** A rival "pooled" Isolation Forest trains on the 11 dataset-agnostic `a__*` features scaled per source across BGL + OpenStack + HDFS. On BGL validation, the per-source ensemble beat the pooled forest and remained the selected model. In `log_agent_app/engine.py`, that pooled forest is used only as a fallback when an uploaded log does not match BGL, HDFS, or OpenStack formats (`"generic"`).

### Dataset summary table (verified counts from `reports/exploration_stats.json` & `demo_files/`)

| Dataset | Original Source | Format & Records (2k slice) | Labels | Parser Used | Actual Usage in Code |
|---|---|---|---|---|---|
| **BGL** | Loghub (`BGL_2k.log` + `_structured.csv`) | Plain text / CSV; **2,000 lines** (2005-06-03 to 2006-01-03); 120 GT templates | **Yes** (per-line `Label`: 1,857 `-`, **143 alerts** across 12 classes) | `data.py` reads `_structured.csv`; `engine.py` uses regex + Drain3 | **Train/Val/Test** in M2 evaluation (`log_agent`) & demo sample (`demo_files/bgl_2k_sample.log`) |
| **HDFS** | Loghub (`HDFS_2k.log` + `_structured.csv`) | Plain text / CSV; **2,000 lines** (2008-11-09 to 2008-11-11); 14 GT templates | **None in 2k** (`anomaly_label.csv` only in unexecuted `full_hdfs.py`) | `data.py` reads `_structured.csv`; `engine.py` uses regex + Drain3 | Unlabelled pipeline run (`log_agent`), pooled train/val (`cross.py`), demo sample |
| **OpenStack** | Loghub (`OpenStack_2k.log` + `_structured.csv`) | Plain text / CSV; **2,000 lines** (15 min on 2017-05-16); 43 GT templates | **None** | `data.py` reads `_structured.csv`; `engine.py` uses regex + Drain3 | Unlabelled pipeline run (`log_agent`), pooled train/val (`cross.py`), demo sample |
| **OpenSSH** | Loghub (`OpenSSH_2k.log`) | Plain text BSD syslog; **2,000 lines**; 27 GT templates | **None** | M1 exploration (`explore_dataset.py`); `engine.py` generic fallback | **Demo sample only** (`openssh_2k_sample.log` tests unknown-format generic mode) |
| **12 other Loghub 2k sets** | Loghub (`Android`, `Apache`, `HPC`, `Hadoop`, `HealthApp`, `Linux`, `Mac`, `Proxifier`, `Spark`, `Thunderbird`, `Windows`, `Zookeeper`) | 2,000 lines each (24,000 lines) | Thunderbird all `-`; others none | `scripts/explore_dataset.py` | **M1 exploration only**; unused by `log_agent/` and `log_agent_app/` |

---

## Chapter 7: Raw log structure

What do raw log lines actually look like? Here are real lines from `log_agent_app/demo_files/`:

**BGL (`bgl_2k_sample.log`):**
```text
- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL INFO instruction cache parity error corrected
```
Fields: `<Label> <Epoch> <Date> <Node> <Timestamp> <Node> <Type> <Component> <Level> <Message>`

**HDFS (`hdfs_2k_sample.log`):**
```text
081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating
```
Fields: `<yymmdd> <HHMMSS> <Pid> <Level> <Component>: <Message>`

**OpenStack (`openstack_2k_sample.log`):**
```text
nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-38101a0b-2096-447d-96ea-a692162415ae 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] 10.11.10.1 "GET /v2/54fadb412c4e40cdbaed9335e4c35a9e/servers/detail HTTP/1.1" status: 200 len: 1893 time: 0.2477829
```
Fields: `<LogFile> <Date> <Time> <Pid> <Level> <Component> [<ReqContext>] <Message>`

**OpenSSH (`openssh_2k_sample.log` — handled as `"generic"`):**
```text
Dec 10 06:55:46 LabSZ sshd[24200]: Invalid user webmaster from 173.234.31.186
```
Fields: `<Month> <Day> <Time> <Host> <Program>[<Pid>]: <Message>`

---

## Chapter 8: Data collection and ingestion

1. **In `log_agent/fetch.py`:** Contains `main()` to download `BGL.zip` and `HDFS_v1.zip` from Zenodo using `urllib.request.urlretrieve` with 3 retries, MD5 checksum verification, and zip-slip path-traversal protection (`target.is_relative_to(...)`). Not connected to the app.
2. **In `log_agent/data.py` (`load(source)`):** Reads `dataset/loghub/{Name}/{Name}_2k.log_structured.csv` via `pd.read_csv(..., dtype=str, keep_default_na=False)` and reads the raw `.log` file via `Path.read_text(encoding="utf-8", errors="replace").splitlines()`. Asserts `len(raw) == len(d)`.
3. **In `log_agent_app/engine.py` (`parse(text)`):** Receives the full text string from Streamlit (`upload.getvalue().decode("utf-8", errors="replace")` in `app.py`) or CLI (`args.logfile.read_text(...)` in `cli.py`), splits lines into memory, removes blank lines, and caps at `MAX_LINES = 200_000`.
4. **In `log_agent/full_data.py` (`load_bgl`, `load_hdfs`):** Streams line-by-line from disk (`for line in f:` or binary `for raw in f:`), storing HDFS data in compact `array.array` buffers + byte offsets (`offset`) so raw lines can be sought on demand without loading a 1.5 GB text file into RAM, and caches results as Parquet/NPZ.

---

## Chapter 9: Data cleaning

What is **actually done**:
- **Blank lines:** Removed in `engine.parse()` (`[x for x in text.splitlines() if x.strip()]`); lines with too few whitespace fields are skipped in `full_data.py` (`if len(p) < 9: continue` for BGL, `< 6` for HDFS).
- **Encoding issues:** Decoded with `utf-8` and `errors="replace"` everywhere (`data.py`, `full_data.py`, `engine.py`, `app.py`, `cli.py`).
- **Label stripping in demo app:** `engine.parse()` strips the leading BGL label (`shown = line[len(g["label"]) + 1:]`) so the detector and LLM cannot cheat by reading ground truth.
- **Prompt/terminal sanitization:** `narrator._clean()` replaces `<`, `>`, `[`, `]` with spaces and truncates to 220 chars to prevent prompt injection. `cli.safe()` strips ASCII control characters (`\x00-\x08\x0b-\x1f\x7f-\x9f`).

What is **missing**:
- **No duplicate removal** anywhere.
- **No multiline log / stack-trace merging** (assumes 1 line = 1 event).
- **Silent level collapse:** `data.LEVELS` maps `INFO, WARN, WARNING, ERROR, SEVERE, FATAL`. Any `CRITICAL`, `DEBUG`, or `FAILURE` in `data.py` or `engine.parse()` (structured mode) silently defaults to `"INFO"`.

---

## Chapter 10: Log parsing

There are **two different parsing paths** in this codebase:

1. **Evaluation path (`log_agent/data.py`):** Does **not** parse raw logs at runtime. It reads Loghub's pre-parsed `*_structured.csv` (`Time`, `Date`, `Component`, `Level`, `EventId`, `EventTemplate`, `Content`, `Node`/`ADDR`) and maps them into the 8-column common schema:
   `line_id, timestamp, source, component, level, event_template_id, entity_id, raw_line` (plus `template`, `content`, and for BGL `label`).
   - `entity_id` extraction (`data._entity`):
     - BGL: `row["Node"]`
     - HDFS: first `blk_-?\d+` in `Content`
     - OpenStack: `[instance: <UUID>]` or `/servers/<UUID>` in `Content`, else `req-<UUID>` in `ADDR`.
   - Finally sorts by `timestamp` (`kind="stable"`).

2. **Demo app (`log_agent_app/engine.py`) & Full-data path (`log_agent/full_data.py`):**
   - `engine.detect_format(lines)` tests the first 300 lines against regexes `PATTERNS["bgl"]`, `PATTERNS["hdfs"]`, `PATTERNS["openstack"]`. If match share `>= 0.6`, it picks the best match; otherwise `"generic"`.
   - Matched lines are parsed with named regex groups (`g["ts"]`, `g["level"]`, `g["component"]`, `g["content"]`). For OpenStack, leading `[req-...] ` is stripped from `content` before template mining so request UUIDs don't create fake templates.
   - Unmatched or `"generic"` lines call `_generic_fields(line)` to extract timestamps (`YYYY-MM-DD HH:MM:SS` or syslog `MMM dd HH:MM:SS` with placeholder year `2000`), severity keywords (`LEVEL_WORD` / `ERROR_WORD`), and syslog program name.
   - **Template extraction (`full_data.Parser`):** Every `content` string is first masked by `full_data.MASK`:
     - `blk_-?\d+` -> `<blk>`
     - IPv4 (`1.2.3.4[:port]`) -> `<ip>`
     - Hex (`0x...` or 8+ hex chars) -> `<hex>`
     - Numbers (`-?\d+`) -> `<num>`
     Then passed into online **Drain3** (`drain3.TemplateMiner`), returning an integer `cluster_id` turned into `"T<id>"`.

**Before-and-After Example (`engine.parse` on HDFS line):**
- **Before (raw):** `081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating`
- **After (structured row):**
  `line_id=1`, `timestamp=2008-11-09 20:36:15`, `source="hdfs"`, `component="dfs.DataNode$PacketResponder"`, `level="INFO"`, `entity_id="blk_38865049064139660"`, `content="PacketResponder 1 for block blk_38865049064139660 terminating"`, `template="PacketResponder <num> for block <blk> terminating"`

---

## Chapter 11: Normalization

The project does **not** use scikit-learn's `StandardScaler`, `MinMaxScaler`, `LabelEncoder`, or `OneHotEncoder`. Instead, it uses four custom normalization steps:

1. **Timestamp normalization (`data._timestamps`, `engine.parse`):** Parses source-specific date formats into naive `pandas.Timestamp` objects (no timezone conversion). Missing timestamps are forward/back-filled (`.ffill().bfill()`), or synthesized as `2000-01-01 + i seconds` if no timestamps exist.
2. **Level normalization (`data.LEVELS`):** Maps `WARNING -> WARN`, `SEVERE -> ERROR`, keeps `INFO/WARN/ERROR/FATAL`, and fills unmapped values with `"INFO"` (except `_generic_fields` which falls back to `"FATAL"` for `CRITICAL`).
3. **Logarithmic compression (`features.py`):** Applies `np.log1p(x)` to skewed rates and durations (`a__event_rate_log`, `a__dt_mean_log`, `a__dt_std_log`, `a__dt_max_log`).
4. **Score & cross-source scaling (`detect.py`, `cross.py`, `engine.py`):**
   - **Robust z-score (`detect.robust_z`):** `(raw - median) / max(1.4826 * MAD, 0.01)` normalizes Isolation Forest raw anomaly scores against the current 60-window baseline so scores remain comparable across rolling refits.
   - **Causal ECDF rank (`detect.ecdf`):** Converts both `if_z` and `spike_z` into `[0, 1]` empirical percentile ranks against the last 60 (or all prior) scores.
   - **Median/IQR scaling (`cross._scaled`, `engine._run_pooled`):** For the pooled cross-system model only, subtracts each source's `train-normal` median and divides by `max(IQR, 0.05)`, clipping to `[-20, 20]`. Why? Because BGL has gaps of hours (`dt_mean_log ~ 7`) while OpenStack has gaps of milliseconds (`dt_mean_log ~ 0.3`).

---

## Chapter 12: Feature engineering

The pipeline transforms line-level logs into **window-level feature vectors** (`log_agent/features.py`). Windows are **line-count windows**, not fixed-time windows:
- BGL 2k: **10 lines**, step **5** (50% overlap)
- OpenStack & HDFS 2k: **40 lines**, step **10**
- Files `> 20,000` lines (`engine.py`) & full BGL (`full_bgl.py`): **100 lines**, step **100** (non-overlapping)

For each window `[start, end)` of size `n`, three feature groups are built:

### 1. Group `a__` — 11 Dataset-Agnostic Features (`features._agnostic`)
| Feature | Meaning | Formula / Calculation |
|---|---|---|
| `a__event_rate_log` | Log events/sec | `log1p(n / max(duration_s, 1e-3))` |
| `a__error_rate` | Share of ERROR/FATAL lines | `mean(level in ["ERROR", "FATAL"])` |
| `a__warn_rate` | Share of WARN lines | `mean(level == "WARN")` |
| `a__unique_templates` | Template variety ratio | `distinct_templates_in_window / n` |
| `a__template_entropy` | Shannon entropy (bits) | `-sum(p * log2(p))` over template proportions `p` |
| `a__new_template_rate` | Never-seen-before template share | `mean(first_index[tpl] >= start)` |
| `a__rare_template_rate` | Rare template share | `mean((prior_count < 3) | new)` |
| `a__burstiness` | Inter-arrival irregularity | `(std(dt) - mean(dt)) / (std(dt) + mean(dt))` |
| `a__dt_mean_log` | Mean inter-event gap | `log1p(mean(dt))` |
| `a__dt_std_log` | Std of inter-event gaps | `log1p(std(dt))` |
| `a__dt_max_log` | Max inter-event gap | `log1p(max(dt))` |

### 2. Group `b__` — Source-Specific Features (`features._specific`)
- **BGL (4 features):** `b__fatal_rate`, `b__new_error_template_rate`, `b__unique_nodes` (`unique(entity_id)/n`), `b__unique_components`.
- **OpenStack (7 features):** `b__requests`, `b__latency_mean`, `b__latency_p95`, `b__latency_max`, `b__http_4xx_5xx_rate`, `b__vm_build_seconds_max`, `b__unique_entities`. (Extracted by regexes `HTTP_RX` and `BUILD_RX`; defaults to `0.0` when absent!)
- **HDFS (6 features):** `b__replication_lines`, `b__delete_lines`, `b__exception_lines`, `b__block_size_mean_mb`, `b__small_block_rate` (`< 60 MB`), `b__unique_blocks`. (Defaults to `0.0` when no block size appears in the window!)

### 3. Group `tpl__` — Baseline Vocabulary Template Counts (`features.vocabulary`, `template_counts`)
Every time the Isolation Forest is refitted on a 60-window baseline, it finds the **top 30 most common `event_template_id`s** in that baseline (`tpl__E1`, ..., up to 30 columns) plus `tpl__OTHER` (count of all other templates).

**Real Feature Example from `reports/m2_anomalies.md` (`BGL-009`, lines 1966–1975):**
- Window size `n = 10` lines, 9 FATAL/ERROR lines -> `a__error_rate = 0.9`, `b__unique_components = 2`, `b__new_error_template_rate = 0.1`, `tpl__E1 = 1`, `tpl__E26 = 4`.

---

## Chapter 13: Label preparation

- **BGL:** Has per-line labels in `_structured.csv` (`Label` column) and raw `.log` (first token). `"-"` is normal; any other value (`KERNDTLB`, `KERNSTOR`, `APPSEV`, etc. — 143 of 2,000 lines = 7.15%) is an alert. In `pipeline.py`, a window is labelled **positive** (`alerts > 0`) if it contains **at least 1 alert line**.
- **OpenStack & 2k HDFS:** **Unlabelled.** All train windows are treated as `normal = True`.
- **Full HDFS (`full_hdfs.py`, unexecuted):** Uses `anomaly_label.csv` (`BlockId`, `Label` == `"Anomaly"`). Blocks without a label are dropped (`keep = d["label"][block[starts]] >= 0`).
- **Leakage check:** Labels are used ONLY in `train` (to exclude positive windows from the initial baseline) and in `val` (to pick threshold and hyperparameters). Labels are never fed as features, and `engine.py` strips BGL labels before parsing.

---

## Chapter 14: ML-ready dataset creation

In `log_agent/detect.py`, `Detector.matrix(idx, vocab)` concatenates:
- `self.X.loc[idx]` (`11` `a__` columns + `4..7` `b__` columns)
- `F.template_counts(df, windows, idx, vocab)` (`<= 31` `tpl__` columns)

Resulting shape fed to `IsolationForest.fit(...)` for each rolling refit:
- **Rows:** up to `60` baseline windows (e.g., `(60, 46)` for BGL: 11 `a__` + 4 `b__` + 31 `tpl__`).
- **Dtype:** `float64` (via `.to_numpy()`), all numeric, no NaNs (missing metrics zero-filled).
- **Target column:** None (Isolation Forest is unsupervised; `normal` mask only filters which rows enter the training pool).

For **splitting** (`features.split_bounds`):
- First **50%** of lines (1–1000) -> `train` (lines 1–200 skipped as `BURN_IN = 200`)
- Next **20%** of lines (1001–1400) -> `val`
- Last **30%** of lines (1401–2000) -> `test`
Windows are built strictly inside each split (`make_windows`) so no window straddles a boundary. This chronological split is appropriate for time-series logs (unlike random shuffling, which leaks future context).

---

## Chapter 15: Models used

Let's be completely clear about what algorithms exist in the code:

1. **Per-Source Rolling Isolation Forest (`sklearn.ensemble.IsolationForest`) — ACTIVE IN M2 & DEMO APP**
   - *Beginner explanation:* Builds 100 random decision trees that slice the feature space with random cuts. Unusual windows (outliers) get isolated near the root in fewer splits, giving a shorter average path length (higher `-score_samples`).
   - *Hyperparameters:* `n_estimators=100`, `max_samples=min(256, len(X))`, `random_state=42`, default `contamination`.
2. **Statistical Rolling Z-Score Spike Detector (`detect.spike_scores`) — ACTIVE IN M2 & DEMO APP (NOT ML)**
   - *Beginner explanation:* For each window, checks `a__error_rate`, `a__warn_rate`, and `a__event_rate_log` against the mean and standard deviation of the previous 30 windows (with minimum std floors `0.05`, `0.05`, `0.5`). Takes the maximum z-score clipped at `0`.
   - *Combined Ensemble:* Both `if_z` and `spike_z` are converted into causal ECDF percentile ranks (`if_rank`, `spike_rank` in `[0, 1]`) over the last 60 scores, and averaged: `score = (if_rank + spike_rank) / 2`.
3. **Pooled Generic-Feature Isolation Forest (`cross.py`, `engine.pooled_model`) — RIVAL MODEL / GENERIC FALLBACK**
   - One static 100-tree `IsolationForest` trained on `train-normal` windows of all three 2k datasets using only the 11 median/IQR-scaled `a__` features. Used in `engine.py` ONLY when an uploaded log format is `"generic"`.
4. **DeepLog-style Next-Event LSTM (`log_agent/full_hdfs.py`, PyTorch) — CODE ONLY, UNEXECUTED / UNEVALUATED**
   - *Architecture:* `Embedding(v+2, 32) -> 2-layer LSTM(hidden=64) -> Linear(64, v)`. Predicts the next template ID from a 10-event history (`HISTORY=10`). Trained with weighted `CrossEntropyLoss`, `Adam(lr=0.01)`, 40 epochs, batch 512.
   - *Status:* Defined in `full_hdfs.py`, **never run or evaluated** in this repository (`models_full/` and `reports_full/` do not exist).
5. **What is NOT present:** No XGBoost, Random Forest, Logistic Regression, One-Class SVM, or Autoencoders. No clustering model. No failure-prediction model (early warning is purely retrospective statistics).

---

## Chapter 16: Model training

**What "training" means for an unsupervised Isolation Forest:**
It does not learn from "Anomalous vs Normal" labels directly. Instead, it learns what *normal* windows look like by building trees on windows assumed to be normal:
1. During `train` (`_reference()` in `detect.py`), it walks forward in blocks of `REFIT = 5` windows (`max(10, n_windows//200)` in `engine.py`).
2. Whenever at least `MIN_BASELINE = 15` earlier normal windows exist, it takes up to the most recent `BASELINE = 60` unflagged windows ending before the current block, extracts the top-30 templates (`vocabulary()`), fits an `IsolationForest`, and computes out-of-sample `if_z` scores for the block.
3. During `val` and `test` (`Detector.run`), every `REFIT` windows it **re-fits a fresh Isolation Forest from scratch** on the latest 60 unflagged windows. (After `MAX_STREAK = 20` consecutive flags, windows are admitted to the baseline anyway so the detector adapts to permanent regime shifts.)
4. **Threshold calibration (`pipeline.calibrate`):**
   - On BGL (labelled): scans thresholds `0.50` to `0.99` (step `0.01`) on `val`, filters for `FPR <= 0.15`, and picks highest F1 (middle threshold on ties) -> chose `0.77`.
   - On unlabelled sources (OpenStack, HDFS, and ALL uploaded files in `engine.py`): sets threshold = `min(95th percentile of val scores, 0.99)` (which forces ~5% of validation windows to be flagged by construction).
5. **Persistence:** `log_agent/` does **not** save models to disk in the 2k pipeline. `full_bgl.py` and `full_hdfs.py` include `joblib.dump` / `torch.save` logic, but were never run.

---

## Chapter 17: Model evaluation

All verified numbers come from `reports/m2_bgl.json` and `reports/m2_run_output.txt` (2k samples):

### BGL 2k Results (119 test windows, 33 positive; window=10, step=5, threshold=0.77)

| Metric | Target | Validation | Test (Actual) | 95% Block-Bootstrap CI | Status |
|---|---|---:|---:|---|---|
| **Precision** | >= 0.80 | 0.474 | **0.485** | [0.07, 0.79] *(from M2 doc)* | **MISSED** |
| **Recall** | >= 0.75 | 1.000 | **0.485** | [0.04, 0.74] | **MISSED** |
| **F1** | >= 0.77 | 0.643 | **0.485** | [0.06, 0.68] | **MISSED** |
| **FPR** | <= 0.15 | 0.143 | **0.198** | [0.04, 0.32] | **MISSED** |
| **ROC-AUC** | — | 0.925 | **0.698** | [0.45, 0.91] | — |
| **PR-AUC** | — | 0.588 | **0.487** | [0.23, 0.78] | — |
| **Line-level P/R/F1/FPR** | — | — | 0.124 / 0.765 / 0.213 / 0.325 | — | — |
| **XAI Coverage** | 100% | — | **100%** | — | **MET** |
| **Worst single-window latency** | < 2 s | — | **0.54 s** | — | **MET** |
| **Whole-batch latency (600 lines)** | (< 2 s) | — | **11.00 s** | — | Over 2 s |

**Ablations on BGL Test (`pipeline.ablations`):**
- Forest only (rolling baseline): **P 0.652, R 0.455, F1 0.536, FPR 0.093, ROC-AUC 0.784** (beats the ensemble!).
- Spike detector only: P 0.571, R 0.121, F1 0.200, FPR 0.035, ROC-AUC 0.669.
- Static baseline (no refit): P 1.000, R 0.242, F1 0.390, FPR 0.000.
- Pooled generic forest (rival, window 40): Val F1 0.526 -> Test P 1.000, R 0.414, F1 0.585, FPR 0.000, ROC-AUC 0.943.

**OpenStack & HDFS 2k:** **NO accuracy evaluation** (unlabelled). Sanity check (`early_warning.unlabelled_check`) shows OpenStack flags hit 100% of `WARNING` windows vs 44% unflagged, **but miss 100% of `latency > p99` windows (0% vs 9%)**.

**Honest Evaluation Caveats (documented in `Milestone2_Anomaly_Detection.md`):**
1. Very small test set (only 34 alert lines in test, 13 in validation).
2. The test slice was observed across 3 code iterations (not truly blind).
3. Templates in 2k runs came from Loghub's full-2k parsing (future template leakage).
4. `log_agent/evaluate.py` implements moving-block bootstrap CIs, which are wired into `full_bgl.py`, `full_hdfs.py`, and `log_agent_app/app.py`, NOT `log_agent/run.py` for 2k runs.

---

## Chapter 18: Inference and prediction

When a user uploads a file in `log_agent_app`:
1. `engine.parse(text)` parses lines with regex + online `Drain3` (`full_data.Parser()`).
2. If `< 600` lines: returns `"model": "none"` (no scoring). If `> 200,000` lines: truncates silently at 200,000.
3. If format is `bgl`, `hdfs`, or `openstack`: `_run_per_source()` builds sliding windows, extracts features, runs `Detector` (learning "normal" from the first 50% of the uploaded file itself, calibrating the 95th-percentile threshold on `val`), and scores `train` (out-of-sample after burn-in) + `val` + `test`.
4. If format is `generic`: `_run_pooled()` scales `a__` features using the file's own train median/IQR and scores using `pooled_model()` (fitted on the three 2k samples in `dataset/loghub/`).
5. `explain.explain_window()` computes SHAP + z-scores + evidence for every flagged window, and `_group()` merges overlapping flagged windows into anomalies `A1, A2, ...`, sorted by `(severity, score, first_line)`.

---

## Chapter 19: Pattern extraction

- In `log_agent/data.py` (M2 offline): patterns are Loghub's pre-computed `EventId` (`E1`, `E2`, ...) and `EventTemplate`.
- In `log_agent_app/engine.py` & `full_data.py`: patterns are extracted online by **Drain3** (`TemplateMiner`) after masking `<blk>`, `<ip>`, `<hex>`, and `<num>`.
- In `features.py`: frequent patterns are the **top 30 templates** (`vocabulary()`) in the current 60-window baseline; anything outside top 30 goes into `tpl__OTHER`.
- There is **no sequential pattern mining** (like PrefixSpan or frequent itemset mining) in the codebase.

---

## Chapter 20: Anomaly detection

An anomaly is **not** a single rule like "contains ERROR". A window is flagged only if its combined percentile rank `(if_rank + spike_rank) / 2 >= threshold` (or in generic mode, static pooled forest score `> 95th percentile`).
- **Severity (`explain.py`):** Assigned *after* flagging: `critical` if `FATAL` line present and `score >= threshold + (1 - threshold)/2`; `high` if either condition holds; else `medium`.
- **Grouping (`explain.group_anomalies`, `engine._group`):** Adjacent or overlapping flagged windows (`start <= prev_end`) are merged into one anomaly ID (`BGL-001` in `log_agent`, `A1` in `log_agent_app`).

---

## Chapter 21: Event correlation

**NOT IMPLEMENTED.**
- `scripts/explore_dataset.py` counted how many components/hosts shared `blk_`, `UUID`, or `attempt_` IDs during M1 exploration.
- `data.py` and `engine.py` extract `entity_id` (node, block ID, or instance/req UUID) and list top 5 entities in `explain_window()`.
- `engine._before()` retrieves up to 5 frequent `WARN`/`ERROR`/`FATAL` templates in the 100 lines immediately preceding an anomaly.
- **There is NO cross-component tracing, dependency graph, or entity-level correlation** linking events across time or services.

---

## Chapter 22: Root cause analysis

**NOT IMPLEMENTED.**
- `explain._evidence()` ranks up to 3 templates *inside* the flagged window by `severity + novelty + min(max(z_lift, 0), 6)/2` and shows 2 example lines each.
- `explain._shap_towards_anomaly()` shows which mathematical features (e.g., `b__fatal_rate`, `a__rare_template_rate`, `tpl__E37`) pushed the Isolation Forest score up.
- Showing anomalous features and sample lines is **evidence surfacing**, NOT causal root-cause discovery. `narrator.py` explicitly forbids the LLM from claiming a root cause is proven.

---

## Chapter 23: Frontend and backend architecture

There is **no separate backend server or REST API** (no FastAPI/Flask). The architecture is monolithic Python:
- **Offline Evaluation UI (`log_agent/app.py`):** Streamlit app reading static JSON files (`reports/m2_*.json`).
- **Interactive Demo UI (`log_agent_app/app.py`):** Streamlit app importing `engine.py` and `narrator.py` directly in-process. Uses `st.cache_data` for `analyse(text)` and `st.cache_resource` to warm up Ollama in a background thread.
- **Interactive CLI (`log_agent_app/cli.py`):** Terminal REPL (`list`, `show N`, `ask ...`, `summary`, `help`, `quit`) over `engine.py` and `narrator.py`.
- **External service:** Only local **Ollama** (`http://127.0.0.1:11434`) via HTTP `requests`.

---

## Chapter 24: Complete user interaction flow

1. User starts Streamlit (`streamlit run log_agent_app/app.py`) -> landing page loads with sidebar uploader, 4 sample selectors, Ollama status check, and BGL reliability benchmark table (`reports/m2_bgl.json`).
2. User uploads a `.log` file or selects a sample -> `app.py` reads text (`utf-8`, `errors="replace"`) -> calls `engine.analyse(text)`.
3. `engine.parse(text)` cleans blanks, caps at 200k lines, detects format (`detect_format`), parses lines + extracts Drain3 templates, sorts by timestamp.
4. `engine._run_per_source()` (or `_run_pooled()` for `generic`) extracts window features, runs `Detector`, computes SHAP + z-scores + evidence + `_before()` context, and merges windows into `A1..An`.
5. UI renders: (1) Format/lines/templates/anomalies metrics + component table; (2) Altair score timeline with red flagged dots and dashed threshold line; (3) Ranked anomaly table + detailed SHAP bar chart, z-score table, evidence lines, and "lines before" expander; (4) Chat box & 3 quick buttons (`Summarise the findings`, `Why was A7 flagged?`, `What happened before A7?`).
6. User asks a question -> `narrator.ask()` sends compact JSON `<findings>` (top 3 anomalies or named `A#`) to Ollama `/api/chat` -> `narrator.check()` verifies cited IDs and line numbers belong to the anomaly -> displays LLM text + expandable `Citations` box (or falls back to `narrator.fallback()` template summary on failure/rejection).

---

## Chapter 25: Agents and LLM integration

- **Agentic framework:** **NONE.** No LangGraph, LangChain, CrewAI, tool calling, planner, or memory loop.
- **LLM integration (`log_agent_app/narrator.py`):** Single-turn, stateless HTTP call to local Ollama (`qwen2.5:7b` or `llama3.2:3b`, `temperature=0.1`, `num_predict=260`, `num_ctx=6144`, `seed=42`). Although `ask()` has a `history=()` parameter, `app.py` and `cli.py` never pass conversation history.
- **Grounding & Guardrails:**
  - Prompt wraps JSON findings in `<findings>...</findings>` and instructs the LLM to treat log text as untrusted data.
  - `narrator._clean()` strips `< > [ ]` from log text.
  - `narrator.check()` verifies that every `A\d+` and `L\d+` / `line \d+` mentioned exists in `allowed(ctx)` and that `[A7 L1778]` attributes line `1778` to `A7`. If check fails, the LLM output is rejected (shown in a warning expander) and template fallback is displayed.
  - **Limitation:** `check()` validates IDs and line numbers only—it does **not** verify whether the LLM's prose explanation or numbers are factually accurate.

---

## Chapter 26: Actual implementation issues

### Critical Issues
1. **ZeroDivisionError crash on 600–619 line files (`engine.py` / `detect.py`):** `MIN_LINES = 600`, `BURN_IN = 200`, `MIN_BASELINE = 15`, `refit = 10`, `step = 5`. For `600 <= n <= 619`, `train` (`0..300`) has too few windows after burn-in to ever reach `len(base) >= 15`, leaving `self.ref_if = []`. `detect.ecdf([], z_if)` then crashes with `ZeroDivisionError`.
2. **Missing `dataset/` and `.venv` breaks execution in this repo copy:** `dataset/loghub/`, `dataset/full/`, and `hackathon-kit/` are gitignored and absent. `log_agent/run.py` cannot run, and `engine.pooled_model()` (needed for `"generic"` uploads like `openssh_2k_sample.log`) crashes because it calls `data.load()` on `dataset/loghub/`.
3. **Missing numeric metrics stored as `0.0` (`features.py`):** Windows without HTTP latency or HDFS block-size lines get `0.0`, producing fake extreme z-scores (e.g., `HDFS-004`: `b__block_size_mean_mb = 0` vs `60.5`, `z = -15.3`, 33% of total |z|).

### High Issues
4. **All BGL accuracy targets missed (P=0.485, R=0.485, F1=0.485, FPR=0.198)** and **spike detector degrades the forest** (forest alone F1=0.536, ROC-AUC=0.784 vs ensemble F1=0.485, ROC-AUC=0.698).
5. **Unlabelled uploads always flag ~5% of windows:** `calibrate()` uses 95th percentile on validation, guaranteeing false alarms on completely healthy logs.
6. **Silent severity bug (`data.py` & `engine.py` line 83):** `PATTERNS["openstack"]` matches `CRITICAL` and `DEBUG`, but `data.LEVELS.get(..., "INFO")` silently converts `CRITICAL` into `INFO`.
7. **2k template data leakage (`data.py`):** Uses Loghub `_structured.csv` `EventId`s computed over all 2,000 lines including test.
8. **Full-data & DeepLog LSTM (`full_*.py`) never executed/verified:** Zero `models_full/` or `reports_full/` artifacts exist.

### Medium & Low Issues
9. **Entire file loaded into RAM before truncation** in `app.py`/`cli.py` + `engine.parse()`.
10. **No `requirements.txt` or `pyproject.toml`** in the repo root.
11. **Zero automated unit/integration tests** in the repository (`tests/` absent).
12. **Stateless chat UI** (`history` parameter in `narrator.ask` unused by `app.py`/`cli.py`) and **over-strict citation check** (`allowed()` only stores `[first_line, last_line]` + up to 6 evidence/before lines, rejecting valid middle line numbers).
13. **Minor threshold inequality mismatch:** `_run_per_source` flags `score >= threshold` while `_run_pooled` flags `score > threshold`.
14. **Workspace hygiene:** MS Word lock file `docs/~$g_Anomaly_Detection_Technical_Documentation.docx` committed, and `results_2k_snapshot/` duplicates `reports/` (6+ MB).

---

## Chapter 27: Remaining milestones

- **Missing-value indicator & latency rule:** Replace `0.0` metric imputation with NaN/indicator flags; add explicit per-request latency/4xx/5xx alerting.
- **Full-data evaluation (`full_bgl.py`, `full_hdfs.py`):** Download full BGL & HDFS_v1 via `fetch.py`, execute `python -m log_agent.run --data full --dataset all`, verify DeepLog LSTM vs Isolation Forest, and generate `models_full/` & `reports_full/`.
- **Entity-level Event Correlation:** Trace `entity_id` (`blk_`, `req-`, `instance`, `Node`) across time and components to link related events into incidents.
- **True Failure Prediction:** Train/validate a model predicting whether an alert will occur in the *next* $k$ windows/seconds before onset, and beat the random baseline.
- **Root Cause Analysis (RCA) & Agentic AI Advisor:** Implement a genuine tool-calling agent (e.g., LangGraph) with incident memory/RAG over past incidents and documentation, grounded log-query tools, and remediation suggestions.
- **Packaging & Testing:** Add `requirements.txt`, fix the `n=600..619` `ZeroDivisionError`, fix `CRITICAL -> FATAL`, decouple `pooled_model()` from `dataset/loghub/` by saving a pre-trained artifact, and add `pytest` tests.

---

## Chapter 28: Recommended next steps

1. **Immediate (Critical fixes):**
   - Create `requirements.txt` and verify environment setup.
   - Fix `ZeroDivisionError` in `detect.ecdf` / `MIN_LINES` boundary (`n >= 650` or safe guard when `len(ref) == 0`).
   - Fix `CRITICAL -> FATAL` in `data.LEVELS` (`data.py` & `engine.py`).
   - Fix `0.0` missing-metric imputation in `features.py` (add `has_latency` / `has_block_size` flags or impute with baseline median).
   - Serialize `pooled_model()` into a saved `.joblib` artifact so `engine.py` works without `dataset/loghub/`.
2. **Next Milestone (Accuracy & Full Data):**
   - Run `fetch.py` and `python -m log_agent.run --data full --dataset all` to benchmark on millions of lines and validate DeepLog LSTM on HDFS_v1.
   - Re-evaluate removing or down-weighting the spike detector (since forest alone outperformed ensemble on BGL 2k).
3. **Core Incident Intelligence Features:**
   - Build entity-ID session/trace correlation (`entity_id` timeline grouping).
   - Build true predictive early-warning classification (`t -> t + H` future window label) and validate precision/recall.
   - Wire a LangGraph/tool-calling RCA advisor with RAG over historical incidents + remediation playbooks.

---

## Chapter 29: Glossary of technical terms

- **Log Line / Raw Log:** A single line of text emitted by a server or application describing an event.
- **Log Template (`EventTemplate`):** The fixed skeleton of a log message with variable parts (IPs, numbers, block IDs) replaced by wildcards (`<*>`, `<num>`, `<blk>`).
- **Drain3:** An online streaming algorithm that groups raw log messages into templates using a fixed-depth parse tree.
- **Sliding Window:** Grouping consecutive log lines into overlapping or non-overlapping chunks (e.g., lines 1–10, 6–15, 11–20) to measure rates and counts.
- **Isolation Forest:** An unsupervised ML algorithm that isolates unusual data points using random decision trees; points isolated quickly (short path) are anomalous.
- **Z-score:** How many standard deviations a value is above or below its normal average (`(value - mean) / std`).
- **MAD (Median Absolute Deviation):** A robust alternative to standard deviation that is less distorted by extreme outliers.
- **ECDF Rank:** Empirical Cumulative Distribution Function rank — the fraction of previous scores that were lower than the current score (between `0` and `1`).
- **SHAP (SHapley Additive exPlanations):** A game-theoretic method that assigns each feature a positive or negative contribution explaining why the model produced a specific score for one window.
- **Precision / Recall / F1 / FPR:** Precision = fraction of flagged windows that are truly alerts; Recall = fraction of true alert windows caught; F1 = harmonic mean of Precision and Recall; FPR = fraction of normal windows falsely flagged.
- **ROC-AUC / PR-AUC:** Threshold-independent ranking scores measuring how well higher scores correspond to true anomalies (`0.5` = random for ROC-AUC; positive prevalence = random for PR-AUC).
- **DeepLog (LSTM):** A sequence deep-learning model (Long Short-Term Memory neural network) trained on normal event sequences to predict the next log template; unexpected templates flag an anomaly.
- **Ollama:** A local runtime for running open-weight LLMs (like `llama3.2:3b` or `qwen2.5:7b`) offline on your own machine.

---

## Chapter 30: Questions that Bosch technical panel may ask

1. **Q: Why did your BGL F1 score drop to 0.485 and miss your 0.77 target?**
   *Honest answer:* The 2k BGL sample only has 13 alert lines in validation and 34 in test spread over 7 months. Our validation selection picked a 10-line window and threshold 0.77 that achieved 1.0 recall on those 9 validation windows, which overfit to a tiny slice. Also, rank-averaging with the spike detector dragged the Isolation Forest down (the forest alone scored F1 0.536 and ROC-AUC 0.784 vs 0.698 for the ensemble). Running the already-coded `full_bgl.py` on the full 4.7M-line BGL log is the next step.
2. **Q: Are you using real log parsing or ground-truth templates?**
   *Honest answer:* Our offline 2k evaluation (`log_agent/data.py`) used Loghub's pre-parsed `_structured.csv` templates (which introduces whole-file template leakage), whereas our upload demo app (`log_agent_app/engine.py`) and full-data pipeline (`log_agent/full_data.py`) use real online Drain3 parsing with regex masking.
3. **Q: How does your system handle completely unknown log formats?**
   *Honest answer:* `engine.detect_format` checks the first 300 lines against BGL, HDFS, and OpenStack regexes. If match rate `< 0.6`, it uses `_generic_fields` + Drain3 + a static `pooled_model()` Isolation Forest trained on the 11 dataset-agnostic `a__` features scaled by each source's median/IQR. Confidence is lower because it was never evaluated on unseen formats.
4. **Q: Your project title says "Predictive Incident Intelligence" — does it predict failures before they happen?**
   *Honest answer:* Not yet. `early_warning.py` is a retrospective lead-time audit, not a predictive model, and on BGL 2k it pre-flagged 4/8 onsets vs a 60% random chance rate. Right now the system performs **unsupervised anomaly detection + SHAP/LLM explanation**, not future failure forecasting.
5. **Q: How do you prevent the local LLM from hallucinating log lines or root causes?**
   *Honest answer:* The LLM never sees raw logs or runs tools. It receives only a compact JSON `<findings>` block with `< > [ ]` stripped, is explicitly told not to claim proven root causes, and passes through `narrator.check()` which verifies every cited anomaly ID and line number exists in that anomaly's findings—otherwise it falls back to deterministic template summaries. However, `check()` does not verify prose wording accuracy.
6. **Q: What happens if a user uploads a healthy log with zero faults?**
   *Honest answer:* Because uploaded logs are unlabelled, `pipeline.calibrate` uses the 95th percentile of validation scores (`engine.py` also uses 95th percentile in generic mode). Therefore, it will always flag roughly the most unusual 5% of windows even in a completely healthy log.
7. **Q: Why is `mean block size = 0 MB` showing up as a top anomaly driver in HDFS-004?**
   *Honest answer:* That is a known missing-value bug in `features._specific`: when a window contains no lines reporting a block size, `b__block_size_mean_mb` defaults to `0.0` instead of missing/NaN, causing a false `z = -15.3` anomaly driver.
