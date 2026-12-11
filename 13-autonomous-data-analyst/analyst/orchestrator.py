"""The autonomous investigation loop: plain Python around the Pydantic AI agents.

    profile ─▶ strategist ─▶ ┌─▶ pick next question (priority, then depth)
                             │        │
                             │   analyst ⇄ sandbox (writes code, runs it, fixes errors, verifies)
                             │        │
                             │   reviewer ── insight ──────────────▶ insights
                             │        ├──── drill_down ─▶ narrower follow-up questions (queue)
                             │        └──── dead_end / skip redundant questions
                             │   inbox: human questions, "wrap up"
                             └── until budget spent / queue empty / wrap-up ─▶ reporter ─▶ report

Dynamic: each result decides the next questions. A September revenue dip leads to "which region?", which leads to
"which channel and app version in EU-West?", and that finds the cause. The path isn't scripted; it comes from the data.
Durable: ``RunState`` is checkpointed after every step (and every code run), so a crashed run resumes where it stopped.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Optional

from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.usage import UsageLimits

from analyst.agents import AnalystDeps, Team
from analyst.guards import is_duplicate, ungrounded_numbers
from analyst.models import CodeRun, Insight, QState, Question, RunState
from analyst.sandbox import Sandbox
from analyst.store import Store

# ---------------------------------------------------------------------------- orchestrator
class Orchestrator:
    def __init__(self, team: Team, sandbox: Sandbox, store: Store, profile_fn: Callable[[], tuple[str, list[str]]],
                 clock: Callable[[], float] = time.time):
        self.team, self.sandbox, self.store, self.profile_fn, self.clock = team, sandbox, store, profile_fn, clock

    def run(self, state: RunState) -> RunState:
        for q in state.questions:  # resuming: an analysis interrupted mid-way starts over
            if q.status == "analyzing":
                q.status, q.runs = "todo", []
                state.log("orchestrator", "resume", f"Restarting interrupted analysis of {q.id}")
        if state.phase == "profile":
            self._profile(state)
        if state.phase == "plan":
            self._plan(state)
        while state.phase == "investigate":
            self._step(state)
        if state.phase == "report":
            self._report(state)
        return state

    # ------------------------------------------------------------------ phases
    def _profile(self, state: RunState) -> None:
        state.profile, state.quality_warnings = self.profile_fn()
        state.log("profiler", "profile", state.profile.splitlines()[0] + " " + (state.profile.splitlines()[1] if len(state.profile.splitlines()) > 1 else ""))
        for w in state.quality_warnings:
            state.log("profiler", "quality", w)
        state.phase = "plan"
        self._save(state)

    def _plan(self, state: RunState) -> None:
        prompt = (f"Business goal: {state.goal}\n\nDataset profile:\n{state.profile}"
                  + (f"\n\nHuman guidance: {' | '.join(state.steering)}" if state.steering else ""))
        res = self.team.strategist.run_sync(prompt)
        self._usage(state, res)
        for q in res.output.questions[:5]:
            self._add(state, q, parent=None, origin="strategist", actor="strategist")
        state.phase = "investigate"
        self._save(state)

    def _step(self, state: RunState) -> None:
        self._inbox(state)
        pending = next((q for q in state.questions if q.status == "analyzed"), None)
        if pending:  # resumed between analysis and review
            self._review(state, pending)
            return
        reason = state.wrap_up_reason or self._exhausted(state)
        todo = sorted((q for q in state.questions if q.status == "todo"), key=lambda q: (-q.priority, q.origin != "human", q.depth, int(q.id[1:])))
        if reason or not todo:
            state.wrap_up_reason = reason or "no open questions left"
            state.log("orchestrator", "wrap_up", f"Moving to the report: {state.wrap_up_reason}")
            state.phase = "report"
            self._save(state)
            return
        q = todo[0]
        self._analyze(state, q)
        if q.status == "analyzed":
            self._review(state, q)

    def _analyze(self, state: RunState, q: QState) -> None:
        b = state.budget
        q.status, state.current_id = "analyzing", q.id
        state.log("orchestrator", "select", f"Investigating {q.id} (p{q.priority}, depth {q.depth}): {q.question}")
        self._save(state)

        def on_run(run: CodeRun) -> None:  # every execution is visible live and checkpointed
            state.code_runs += 1
            n_lines = len([ln for ln in run.code.splitlines() if ln.strip()])
            keys = re.findall(r'"([A-Za-z_][\w ]*)": ', run.output.split("result = ", 1)[-1][:2000]) if run.ok else []
            top = list(dict.fromkeys(k for k in keys if not k[:1].isdigit() and k not in ("columns", "index", "rows")))[:5]
            state.log("analyst", "code" if run.ok else "code_error", f"{q.id} run {len(q.runs)}: " + (
                f"{n_lines} lines in {run.seconds:.2f}s → result: {', '.join(top) or '(none)'}" if run.ok
                else run.output.splitlines()[1][:160]))
            self._save(state)

        deps = AnalystDeps(self.sandbox, b.max_runs_per_question, b.max_code_runs - state.code_runs, runs=q.runs, on_run=on_run)
        try:
            res = self.team.analyst.run_sync(self._analyst_prompt(state, q), deps=deps,
                                             usage_limits=UsageLimits(request_limit=b.max_runs_per_question + 4))
        except (UsageLimitExceeded, UnexpectedModelBehavior) as e:
            q.status, q.note = "failed", f"{type(e).__name__}: {str(e)[:200]}"
            state.log("analyst", "warning", f"{q.id} could not be answered ({q.note}); moving on")
            self._save(state)
            return
        self._usage(state, res)
        out = res.output
        bad = ungrounded_numbers(out.key_numbers, "\n".join(r.output for r in q.runs if r.ok))
        if bad:  # the analyst quoted figures that no code produced
            out.confidence = "low"
            out.caveats.append(f"Not found in any code output: {', '.join(bad)}")
            state.log("guard", "guard", f"{q.id}: {len(bad)} key number(s) not traceable to code output ({', '.join(bad)}); confidence set to low")
        q.analysis, q.status = out, "analyzed"
        state.log("analyst", "answer", f"{q.id}: {out.answer[:300]}")
        self._save(state)

    def _review(self, state: RunState, q: QState) -> None:
        res = self.team.reviewer.run_sync(self._reviewer_prompt(state, q))
        self._usage(state, res)
        out = res.output
        q.verdict, q.review, q.status = out.verdict, out.reasoning, "done"
        state.log("reviewer", "review", f"{q.id} → {out.verdict}: {out.reasoning[:300]}")
        insight = out.insight
        if out.verdict == "insight" and insight is None:
            from analyst.models import InsightOut
            insight = InsightOut(title=q.analysis.answer[:110], detail=q.analysis.answer, severity="medium")
        if insight:
            chart_run = next((r for r in reversed(q.runs) if r.ok and r.chart), None)
            code_run = next((r for r in reversed(q.runs) if r.ok), None)
            state.insights.append(Insight(id=f"i{len(state.insights) + 1}", question_id=q.id, title=insight.title,
                                          detail=insight.detail, severity=insight.severity, recommendation=insight.recommendation,
                                          key_numbers=q.analysis.key_numbers, chart=chart_run.chart if chart_run else None,
                                          code=code_run.code if code_run else ""))
            state.log("reviewer", "insight", f"[{insight.severity}] {insight.title}")
        if out.verdict == "drill_down":
            for f in out.follow_ups:
                self._add(state, f, parent=q, origin="drill_down", actor="reviewer")
        for s in out.skip:
            target = next((x for x in state.questions if x.id == s.id and x.status == "todo"), None)
            if target:
                target.status, target.note = "skipped", s.reason
                state.log("reviewer", "skip", f"Skipped {s.id}: {s.reason}")
        state.current_id = None
        self._save(state)

    def _report(self, state: RunState) -> None:
        ins = "\n".join(f"- [{i.severity}] {i.title}\n  {i.detail}\n  numbers: {json.dumps(i.key_numbers)}"
                        + (f"\n  recommendation: {i.recommendation}" if i.recommendation else "") for i in state.insights)
        open_q = [q for q in state.questions if q.status in ("todo", "failed", "skipped")]
        prompt = (f"Business goal: {state.goal}\n\nInsights:\n{ins or '- none'}\n\nData quality warnings:\n"
                  + "\n".join(f"- {w}" for w in state.quality_warnings)
                  + "\n\nNot investigated:\n" + ("\n".join(f"- {q.question} ({q.status})" for q in open_q) or "- none")
                  + f"\n\nWhy the investigation stopped: {state.wrap_up_reason}")
        res = self.team.reporter.run_sync(prompt)
        self._usage(state, res)
        trail = "\n".join(f"{'  ' * q.depth}- **{q.id}** ({q.origin}) {q.question} → *{q.verdict or q.status}*" for q in state.questions)
        stats = (f"{sum(q.status == 'done' for q in state.questions)} questions answered, "
                 f"{sum(q.origin == 'drill_down' for q in state.questions)} drill-downs, {len(state.insights)} insights · "
                 f"{state.code_runs} code runs · {state.llm_requests} LLM requests · {self.clock() - state.started_at:.0f}s")
        state.report = f"{res.output.strip()}\n\n## Investigation trail\n{trail}\n\n---\n*Autonomous run: {stats}.*\n"
        state.log("reporter", "done", f"Report written: {stats}")
        state.phase, state.status = "done", "done"
        self._save(state)

    # ------------------------------------------------------------------ helpers
    def _add(self, state: RunState, q: Question, parent: Optional[QState], origin: str, actor: str) -> Optional[QState]:
        b = state.budget
        depth = parent.depth + 1 if parent else 0
        if len(state.questions) >= b.max_questions:
            state.log(actor, "rejected", f"Not adding '{q.question}': question limit ({b.max_questions}) reached")
        elif depth > b.max_depth:
            state.log(actor, "rejected", f"Not adding '{q.question}': depth {depth} > {b.max_depth}")
        elif is_duplicate(q.question, [x.question for x in state.questions]):
            state.log(actor, "rejected", f"Not adding '{q.question}': duplicates a queued question")
        else:
            new = QState(id=f"q{len(state.questions) + 1}", question=q.question, rationale=q.rationale, priority=q.priority,
                         parent_id=parent.id if parent else None, depth=depth, origin=origin)
            state.questions.append(new)
            state.log(actor, "question", f"{new.id} (p{new.priority}{', from ' + parent.id if parent else ''}): {new.question}"
                      + (f"  ← {q.rationale}" if q.rationale else ""))
            return new
        return None

    def _inbox(self, state: RunState) -> None:
        for m in self.store.receive(state.run_id):
            if m["kind"] == "stop":
                state.wrap_up_reason = "human asked to wrap up"
                state.log("human", "human", "Asked the team to wrap up")
            else:
                state.steering.append(m["text"])
                state.log("human", "human", f"Asked: {m['text']}")
                self._add(state, Question(question=m["text"] if len(m["text"]) >= 8 else f"Human request: {m['text']}",
                                          rationale="asked by a human", priority=5), parent=None, origin="human", actor="human")

    def _exhausted(self, state: RunState) -> Optional[str]:
        b = state.budget
        if state.code_runs >= b.max_code_runs:
            return f"code-run budget used ({b.max_code_runs})"
        if self.clock() - state.started_at > b.time_limit_s:
            return f"time limit reached ({b.time_limit_s / 60:.0f} min)"
        return None

    def _usage(self, state: RunState, res: Any) -> None:
        u = res.usage
        state.llm_requests += u.requests
        state.tokens += (u.input_tokens or 0) + (u.output_tokens or 0)

    def _save(self, state: RunState) -> None:
        self.store.save(state)

    def _analyst_prompt(self, state: RunState, q: QState) -> str:
        parts = [f"Business goal: {state.goal}", f"Question {q.id}: {q.question}"]
        if q.rationale:
            parts.append(f"Why it matters: {q.rationale}")
        parent = next((x for x in state.questions if x.id == q.parent_id), None)
        if parent and parent.analysis:  # a drill-down builds on its parent's result
            parts.append(f"This follows up on {parent.id}: \"{parent.question}\"\nIts answer: {parent.analysis.answer}\n"
                         f"Its key numbers: {json.dumps(parent.analysis.key_numbers)}")
        parts.append(f"Dataset profile:\n{state.profile}")
        if state.insights:
            parts.append("Established so far:\n" + "\n".join(f"- {i.title}" for i in state.insights))
        if state.steering:
            parts.append(f"Human guidance: {' | '.join(state.steering)}")
        return "\n\n".join(parts)

    def _reviewer_prompt(self, state: RunState, q: QState) -> str:
        b, a = state.budget, q.analysis
        last = next((r.output for r in reversed(q.runs) if r.ok), "(no successful code run)")
        queue = "\n".join(f"- {x.id} [{x.status}] p{x.priority} d{x.depth}: {x.question}" for x in state.questions)
        slots = b.max_questions - len(state.questions)
        can_drill = q.depth + 1 <= b.max_depth and slots > 0
        why_not = f"max depth {b.max_depth} reached" if q.depth + 1 > b.max_depth else "no question slots left"
        return (f"Business goal: {state.goal}\n\nReviewed question {q.id} (depth {q.depth}, origin {q.origin}): {q.question}\n\n"
                f"Analyst answer: {a.answer}\nKey numbers: {json.dumps(a.key_numbers)}\nMethod: {a.method}\n"
                f"Confidence: {a.confidence}\nCaveats: {'; '.join(a.caveats) or 'none'}\n\nLast code result:\n{last[:1500]}\n\n"
                f"All questions:\n{queue}\n\nInsights so far:\n" + ("\n".join(f"- {i.title}" for i in state.insights) or "- none")
                + f"\n\nBudget left: {b.max_questions - len(state.questions)} question slots, "
                f"{b.max_code_runs - state.code_runs} code runs. "
                + (f"Follow-ups would be at depth {q.depth + 1} (max {b.max_depth})." if can_drill
                   else f"No more drill-downs possible ({why_not}): record an insight or a dead end."))
