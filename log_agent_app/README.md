# Log Analysis Agent: demo app

Upload a log, see the unusual stretches, and ask a local LLM to explain them. Nothing leaves the machine.
The detectors decide what is anomalous; the LLM only rewords their findings.

## Start (PowerShell, from the project folder)

```powershell
cd "C:\Users\dihsa\Projects\Bosch hackathon"
```

Web page (http://localhost:8501):

```powershell
.\hackathon-kit\.venv\Scripts\streamlit.exe run log_agent_app\app.py --server.address localhost --browser.gatherUsageStats false
```

Terminal mode:

```powershell
.\hackathon-kit\.venv\Scripts\python.exe -m log_agent_app.cli log_agent_app\demo_files\bgl_2k_sample.log
```

Terminal commands: `list`, `show 7`, `ask <question>` (or just type the question), `summary`, `help`, `quit`.
Add `--no-llm` for template summaries only.

The LLM runs in Ollama. If the app says Ollama is not answering, start Ollama from the Start menu and reload.
Everything else works without it.

## Demo flow (about 5 minutes)

**One line:** pick the BGL sample, open A7, ask why it was flagged, then switch the LLM off to show the fallback.

1. Before the audience arrives: start the app, pick the BGL sample, click the three question buttons once.
   The same question then answers instantly.
2. "What was detected": format, 2,000 lines, time range, components, and which detector is used.
3. Timeline: each point is a window of 10 lines; red points are flagged.
4. Pick **A7**: SHAP bars (what pushed the score), z-scores (how far from usual), the raw evidence lines
   (`Error reading message prefix on CioStream socket ... Connection reset by peer`).
5. "Why was A7 flagged?" and the Citations box underneath.
6. Switch "Narrate with the local LLM" off and ask again: template summaries straight from the findings.
7. Open "How reliable is the detector?" and say the numbers out loud.
8. Optional: the OpenSSH sample shows an unknown format handled by the generic model, with lower confidence.

## Sample files (`demo_files\`, all 2,000 lines from Loghub)

| File | What it shows | Known failure? |
|---|---|---|
| `bgl_2k_sample.log` | A7 network socket errors, A8 file-system mount failure, A6, A2, A4 | Yes: BGL's own alert labels mark lines inside these |
| `hdfs_2k_sample.log` | HDFS parsing, unusual block activity | Not known: the sample has no labels |
| `openstack_2k_sample.log` | OpenStack parsing, rate and cache-message changes | Not known: the sample has no labels |
| `openssh_2k_sample.log` | Unknown format, generic model | Not labelled |

The app never reads or shows the BGL label column; labels were only used to check the table above.
Of the 143 labelled alert lines in the BGL sample, 18 fall inside a flagged range, so most are missed.

## What to be honest about

- Evaluated on the BGL 2k test split: precision 0.49, recall 0.49, F1 0.49, false-positive rate 0.20.
  The intervals are very wide and the targets are not met.
- On an uploaded file there are no labels: normal behaviour is learned from the earlier part of the file and the
  threshold is a percentile, so something is flagged even in a healthy log.
- HDFS, OpenStack and generic results have no labelled evaluation.
- Citation check: an answer must cite an anomaly id and a line number it was given, and a line tagged with an id
  must belong to it. This does **not** check the wording, and the small model does get details wrong.
- Log text goes to the model as data with markup characters removed, and terminal output has control characters
  removed. The model has no tools.
- Files over 200,000 lines are cut off; files under 600 lines are parsed but not scored.

## Overlap with Day 2

The narrator and chat are an early, explanation-only piece of the advisor: they suggest no fixes and decide nothing.
"What happened before A8?" only lists the events preceding an anomaly; it is not correlation. There is no prediction.

## Parts

`engine.py` (format detection, parsing, detector, findings), `narrator.py` (Ollama and citation checks),
`app.py` (web page), `cli.py` (terminal). They import `log_agent`.
