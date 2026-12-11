# 07 · Job Application Crew (CrewAI)

Paste a job description and upload a resume. A **CrewAI** crew of four role-based agents analyses the job,
scores the fit with cited evidence, tailors the resume bullets, and writes a cover letter. **Truthfulness
guardrails** reject any output that claims a skill the candidate doesn't have.

![stack](https://img.shields.io/badge/CrewAI-1.x-ff5a50) ![stack](https://img.shields.io/badge/outputs-Pydantic%20typed-e92063) ![stack](https://img.shields.io/badge/guardrails-retry%20with%20feedback-orange) ![stack](https://img.shields.io/badge/UI-Streamlit-ff4b4b)

## Architecture

```mermaid
flowchart LR
    JD([Job description]) --> A[🔍 JD Analyst<br/>→ JobRequirements]
    A --> M[⚖️ Resume Matcher<br/>tool: search_resume<br/>→ MatchReport]
    R([Resume]) --> M
    M -- callback: missing skills --> G{{Truthfulness guardrail}}
    M --> T[✂️ Resume Tailor<br/>→ TailoredResume]
    T --> G
    G -- fabricated skill → feedback & retry --> T
    T --> W[✍️ Cover-Letter Writer<br/>120–400 words]
    W --> G2{{Guardrail}} -- retry --> W
    G2 --> K([Application kit + ATS before/after])
```

| Concept | Implementation |
|---|---|
| **Role-based agents** with distinct goals and backstories | `job_crew/crew.py` |
| **Typed task outputs**: every hand-off is validated JSON, not free text | `output_pydantic=JobRequirements / MatchReport / TailoredResume` |
| **Tool use for evidence**: the matcher verifies each skill against the resume | `ResumeSearchTool` (`crewai.tools.BaseTool`) |
| **Guardrails with retry**: deterministic Python checks; failures go back to the agent as feedback | `make_truthfulness_guardrail`, `guardrail_max_retries=2` |
| **State shared between tasks** without prompt stuffing | The match task's `callback` stores the missing skills that the guardrails read |
| **Honest gaps are allowed**: "I have not yet used Kubernetes…" passes; "Expert in Kubernetes" fails | Sentence-level gap-cue detection |
| **Non-LLM metric**: ATS keyword coverage before and after tailoring, computed in Python | `keyword_coverage` |
| **Groq through CrewAI's native OpenAI provider** (no LiteLLM) | `job_crew/config.py` |

## How it works

**In short:** Paste a job description and a resume. A CrewAI crew of four specialists analyses the job,
scores the match, tailors the resume bullets and writes a cover letter. The key feature is **truthfulness guardrails**:
any output that claims a skill the candidate doesn't have is rejected and retried automatically.

### One run, step by step
1. **Job Description Analyst** → `JobRequirements` (Pydantic): must-have and nice-to-have skills, seniority, keywords.
2. **Resume Matcher** (with the `ResumeSearchTool`) → `MatchReport`: evidence per requirement and **missing skills**.
   Its task callback saves the missing skills into shared state.
3. **Resume Tailor** → `TailoredResume`. The **guardrail** checks every sentence: does it mention a missing skill without
   a gap cue ("learning", "familiar with")? If so, it returns `(False, reason)` and CrewAI retries with that feedback
   (`guardrail_max_retries=2`).
4. **Cover Letter Writer**: the same truthfulness guardrail, plus a word-count range (120–400).
5. `run_crew()` assembles an `ApplicationKit`: ATS keyword coverage **before and after**, the tailored bullets, the letter, and a Markdown export.

### Module map
| File | Responsibility |
|---|---|
| `job_crew/crew.py` | 4 agents, 4 tasks (context chaining, `output_pydantic`, guardrails, callbacks), `build_crew()`, `run_crew()` |
| `job_crew/models.py` | Pydantic outputs: `JobRequirements`, `MatchReport`, `TailoredResume`, … |
| `job_crew/guardrails.py` | `fabricated_skills()` (sentence-level, gap-cue aware), `keyword_coverage()`, `make_truthfulness_guardrail()` |
| `job_crew/tools.py` | `ResumeSearchTool` (CrewAI `BaseTool`) |
| `job_crew/config.py` | `make_llm()`: Groq via CrewAI's native OpenAI-compatible provider (`provider="openai"`, Groq base URL) |
| `app.py` | Streamlit with per-agent progress, results and download |
| `tests/` | 6 tests with a scripted `BaseLLM`, including a fabricated skill being caught and retried |

### Design Q&A
- **Why CrewAI here?** The problem *is* a team of roles with a linear hand-off. CrewAI's role/goal/backstory plus
  task-context model maps onto it directly.
- **How do guardrails differ from prompting "don't lie"?** Prompts are requests, guardrails are checks. A guardrail is code that
  validates the output and forces a retry with feedback.
- **Why Pydantic outputs?** Downstream steps and the UI need structured data, and validation catches malformed outputs early.
- **The guardrail rejected honest sentences at first. How did you fix that?** I moved from text-level to sentence-level
  checking and allowed gap cues ("currently learning Kubernetes"), then added a regression test for it.

## Run it

```bash
cd 07-crewai-job-application-crew
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY (or switch provider)
streamlit run app.py
```

The app loads a fictional sample job and resume. Replace them with a real posting and your own resume (PDF works),
then download the generated kit as Markdown.

## Tests

```bash
pytest -q
```
The tests cover:
- word-boundary skill matching (`C++`, `CI/CD`, Java vs JavaScript)
- fabricated vs honest gap statements
- ATS coverage maths
- the resume search tool
- a **full crew run** driven by a scripted `BaseLLM`. In that run the tailor's first answer claims Kubernetes and the guardrail rejects it. The test asserts that the feedback reached the agent, the retry produced an honest version, and ATS coverage improved.

The tests need no API key or network.
