# BGSW AI Innovation Hackathon: Prep Guide
*Hackathon Dec 7–8, 2026 · VIT Chennai · Physical interview Dec 9 · Compiled Dec 6, 2026*

---

## 1. What we actually know (and don't)

**Confirmed (from your placement email):**
- Two days on-site at VIT Chennai, then a physical interview the next day. The hackathon *is* part of the hiring funnel, so judges are also assessing you as a future intern.
- Theme: "AI and Software Engineering use cases", "real-world industry challenges", "exposure to Bosch technologies". Bosch mentors will be present.
- Only AI&ML and AI&DS branches are eligible, so expect AI-heavy problem statements.

**Not public anywhere:** this edition's exact problem statements, team size, or rubric. No write-ups of this specific event exist online. Problem statements will almost certainly be revealed on the morning of Day 1.

**What past BGSW / Bosch student hackathons looked like:**
| Event | Theme | Format notes |
|---|---|---|
| BGSW "AUTO VISION X" (2023, 3rd-yr students) | Vehicle computer vision / autonomous driving; 2 problem statements, pick 1 | Teams of 2, screening test first, BGSW experts mentored |
| Bosch x IIT Hyderabad "The Second Mind" (2025) | Build agents that learn and adapt with every interaction | Teams of 3–5. Rubric: Functionality 30%, Creativity 20%, Clarity 20%, Execution/code quality 20%, Impact 10% |
| Bosch + iTNT Hub Innovation Challenge (BGSW Coimbatore) | IoT security framework: device/network/cloud layers, automated security assessment | Startup/research track |
| Bosch "Rise of Connected Machines" / "KitCat" (HackerEarth) | Connected machines / IoT | Teams of 1–4 |

**Takeaway:** BGSW's problem statements cluster around **automotive (vision / software-defined vehicle)**, **manufacturing/Industry 4.0 (agents, predictive maintenance)**, and **IoT/connectivity + security**. The most recent one (2025) was explicitly **agentic AI**, which is your strongest area.

---

## 2. What Bosch cares about right now (use this vocabulary in your pitch)

- **Agentic AI in manufacturing.** Bosch is investing €2.5B+ in AI through 2027 and pushing multi-agent systems that monitor equipment, predict maintenance and schedule staff. Their "Manufacturing Co-Intelligence" pitch: agents *with domain knowledge* answer correctly up to 3× more often than isolated AI, and agents cut documentation effort by up to 50%. They partnered with Microsoft on industrial agentic AI.
- **Maintenance agent** (shown at Hannover Messe 2026): watches for small process deviations, and when a fault happens a worker asks via chat/voice; it reads **manuals + shift logs** to suggest a fix, documents the incident, and shares the fix with other plants. *This is literally a RAG + agent system. You could build a version of it in a day.*
- **AI digital twins** for predictive maintenance and energy optimisation.
- **In-vehicle AI / software-defined vehicle.** Bosch's AI Extension Platform (CES 2026, with Microsoft + NVIDIA): voice assistant that learns routines ("I'm cold" adjusts seat heating + cabin temp together), M365/Teams integration with safety interlocks. Target: €2B+ in-vehicle software revenue by 2030.
- **Automated driving / ADAS.** Perception, route planning, predicting other road users; GenAI trained on sensor data to speed development.
- **Consumer AIoT:** Series 8 oven recognises ~80 dishes, e-bike Range Control, Revol baby crib vitals monitoring, wall scanner.
- **Recurring Bosch values:** safety, reliability, explainability, data privacy / on-prem, "Invented for life", sustainability/energy.

---

## 3. Likely problem domains (ranked by probability) and ready-made angles

1. **Industrial GenAI / agents (high):** maintenance copilot over manuals + logs; root-cause-analysis agent; SOP/document Q&A; shift-handover summariser; multi-agent production planner.
2. **Software engineering productivity (high, it's a software company):** requirements → test-case generator; code review / MISRA-style static-check explainer; log/defect triage agent; legacy code documentation; traceability between requirements, code and tests (ASPICE/ISO 26262 is big at BGSW).
3. **Automotive AI (medium–high):** in-cabin voice assistant; driver drowsiness/attention detection; traffic-sign / lane / object detection; vehicle diagnostics (DTC codes) explainer chatbot.
4. **Predictive maintenance / anomaly detection on sensor time-series (medium):** tabular/time-series ML + LLM explanation layer.
5. **IoT + cybersecurity (medium):** anomaly detection on network/CAN traffic; security-assessment agent.
6. **Smart buildings / energy / sustainability (lower):** energy-usage forecasting + recommendations.

**Rule of thumb:** whatever they give, frame the solution as *"domain-grounded agent with a human in the loop that's safe, explainable and measurable."* That matches Bosch's own messaging.

---

## 4. Tech stack to have ready (tailored to your skills)

**Core (you already know it, so don't learn new frameworks tomorrow):**
- Python 3.11, `uv` or `venv`, Jupyter
- **LangChain + LangGraph** for agents (or plain tool-calling if simpler)
- **RAG:** `chromadb` or `faiss-cpu` (local, zero setup), `sentence-transformers` embeddings (`all-MiniLM-L6-v2` / `bge-small`) so embeddings work offline
- Document loading: `pypdf`, `unstructured` or `pymupdf`, `pandas`
- **UI:** **Streamlit** (fastest demo) or Gradio. FastAPI only if they want an API
- LLMs: one cloud API key (Claude / OpenAI / Gemini) **plus a local fallback via Ollama** (`llama3.2:3b`, `qwen2.5:7b`) in case Wi-Fi is bad or they ask for "on-prem / privacy"

**Vision (if an automotive/CV problem shows up):**
- `ultralytics` (YOLO11/YOLOv8) pretrained models, `opencv-python`, `mediapipe` (face/eye landmarks for drowsiness)

**ML / time-series:**
- `scikit-learn`, `xgboost`, `pandas`, `plotly`; IsolationForest for quick anomaly detection

**Speech (voice assistant angle):**
- `faster-whisper` (offline STT), `pyttsx3` or edge-tts for TTS

**Dev hygiene:**
- Git + a GitHub repo per project, a `.env.example`, README with architecture diagram (Mermaid/Excalidraw)

**Pre-download tonight** (big files, venue Wi-Fi will be slow): Ollama models, sentence-transformers model, YOLO weights, Whisper `base`/`small`.

---

## 5. Starter templates to build tonight (saves 2–3 hours tomorrow)

1. **`rag_agent_template/`**: Streamlit chat UI → LangGraph agent → tools: `search_docs` (Chroma), `query_csv` (pandas), `summarise`. Upload-PDF sidebar. Shows citations. *Covers ~60% of likely problems.*
2. **`cv_template/`**: webcam/video → YOLO detection → overlay + event log in Streamlit.
3. **`anomaly_template/`**: CSV sensor data → IsolationForest → plot anomalies → LLM explains the anomaly in plain English.
4. **Pitch deck skeleton** (6 slides, see §6).

---

## 6. Presentation and demo

**Six-slide deck:**
1. Problem: who hurts, how much (time/cost/safety), one real-world number
2. Solution in one sentence + the "before vs after" moment
3. Live demo (or recorded backup)
4. Architecture diagram (agent, tools, data, guardrails)
5. Impact + feasibility: metrics, how it scales/deploys at Bosch (on-prem LLM, integration with existing systems)
6. What's next + what doesn't work yet (be honest)

**Demo rules (from hackathon judges):**
- Show something working **within 90 seconds**. One clean user flow beats a tour of features.
- Mock or pre-cache slow API calls; pre-fill inputs; **record a backup video** by Day 2 morning.
- Lead with the problem, put the judge in the user's shoes, show a clear "now it's possible" moment.
- Be candid about limitations; judges notice when you talk around gaps.
- Rehearse out loud, timed, at least twice.

**Typical hiring-hackathon rubric** (use it to self-check): Technical execution 25%, Problem understanding 15%, Feasibility 15%, Communication 15%, Approach/alternatives 10%, Innovation 10%, User/business impact 10%. **Individual contribution is often scored separately**, so make sure *you* can explain every part.

---

## 7. Two-day game plan

**Day 1**
- First 45 min: read every problem statement, pick the one closest to RAG/agents/your templates. Ask mentors: *What data do we get? What does success look like? Any constraints (offline, specific models)?*
- Next 1 hr: scope one core flow, sketch architecture, split work.
- By lunch: end-to-end skeleton running (ugly is fine).
- Afternoon/evening: make the core flow work on their data; add one "wow" (citations, voice, dashboard, auto-generated report).
- Talk to mentors at least twice. Bosch engineers remember engaged candidates, and this feeds the interview.

**Day 2**
- Morning: feature freeze by midday. Polish UI, add evaluation numbers (accuracy, time saved, latency).
- Record backup demo, finish deck, rehearse 2× with timer.
- Push clean code + README to GitHub.

---

## 8. Common pitfalls

- Picking the most "impressive" problem instead of the one you can finish.
- Learning a new framework on the day.
- A chatbot wrapper with no domain grounding. Bosch explicitly values *domain knowledge + agents*.
- No evaluation: always show at least one metric or before/after comparison.
- Ignoring safety/privacy. Mention guardrails, human approval for actions, and on-prem/local model option.
- Live demo dependent on venue Wi-Fi with no backup.
- One teammate knowing everything; interviews probe each person.
- Hard-coding API keys in a public repo.

---

## 9. Interview (Dec 9) quick prep

Past BGSW on-campus interviews: self-intro → deep dive on resume projects → **OOP concepts with real-world examples + code** → DSA basics → "Why Bosch?" / willingness to work on any tech. For AI roles add: ML fundamentals (bias-variance, overfitting, metrics), transformers/attention, RAG pipeline design and its failure modes, embeddings, agent architectures, LLM evaluation.
- **Your hackathon project will be your best interview story.** Know its architecture, trade-offs and what you'd improve.
- "Why Bosch?": tie to Bosch's AI push (€2.5B, agentic AI in manufacturing, SDV) and what you built in the hackathon.

---

## Sources
- [BGSW AUTO VISION X hackathon (2023)](https://www.telugutechlearners.in/2023/11/bosch-hackathon-on-auto-vision-x-for.html)
- [Bosch x Tinkerers' Lab IIT Hyderabad hackathon (Unstop)](https://unstop.com/hackathons/bosch-x-tinkerers-lab-iit-hyderabad-hackathon-the-second-mind-thrust-iit-hyderabad-1424718/amp)
- [Bosch Innovation Challenge, iTNT Hub](https://itnthub.tn.gov.in/bosch-innovation-challenge.html)
- [Bosch Rise of Connected Machines (HackerEarth)](https://www.hackerearth.com/challenges/hackathon/rcm/faq/)
- [Bosch Tech Day 2025: AI investment](https://www.bosch-presse.de/pressportal/de/en/bosch-tech-day-2025-bosch-invests-heavily-in-ai-as-a-growth-driver-277250.html)
- [Bosch at Hannover Messe 2026](https://www.bosch-presse.de/pressportal/de/en/hannover-messe-2026-here-are-boschs-highlights-for-the-industrial-sector-281664.html)
- [Bosch + Microsoft agentic AI](https://www.bosch-presse.de/pressportal/de/en/bosch-and-microsoft-are-working-together-on-agentic-ai-solutions-for-industrial-use-cases-280512.html)
- [Bosch in-vehicle AI platform, CES 2026](https://mexicobusiness.news/automotive/news/bosch-launch-vehicle-ai-platform-ces-2026)
- [BGSW on-campus interview experience (GfG)](https://www.geeksforgeeks.org/?p=917033)
- [How to win a hackathon: notes from the judging table (JetBrains, 2026)](https://blog.jetbrains.com/ai/2026/06/how-to-win-a-hackathon-notes-from-the-judging-table/)
- [Hackathon judging criteria for hiring (Unstop)](https://unstop.com/blog/hackathon-judging-criteria-for-hiring)
