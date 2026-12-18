"""
Section 3.3: simulated learners.

Drives AIDA's compiled LangGraph loop end to end (analyze -> show -> attempt ->
escalate / explain), the same loop that backs the chat UI, with an LLM persona
writing the learner's revisions. This checks the control logic; it does not
measure learning.

Texts: distinct gold sentences from data/eval1.jsonl, a fixed stratified sample of
up to --per-type sentences for each of the six error types (seeded).
Personas: high / mid / low proficiency. The persona sees the sentence and AIDA's
messages, but is NOT told the mediation level.

Per band and overall we report:
  * resolution rate     errors the persona fixed
  * explained rate      errors still wrong after DA4, explained, then skipped
  * DA level at which errors were resolved (1-4) and the mean level reached
  * termination rate    sessions that reached "All errors fixed" (sessions where
                        the detector found errors)
  * escalation validity DA-level increases that followed a REJECT (should be 100%)
  * reset validity      new errors that started at DA1 (should be 100%)
  * format validity     turns with no detector/gate/runtime failure

Usage:
    python eval3.py --gold data/eval1.jsonl --out results/eval3 [--per-type 5] [--runs 1]
    python eval3.py --selftest      # offline: MockRuntime, no API key needed
"""
import os
import sys
import csv
import json
import time
import random
import argparse
import statistics
from typing import Any, Callable, Dict, List, Optional

BANDS = ["high", "mid", "low"]
TYPES = ["Spelling", "Article Usage", "Preposition", "Verb Tense", "Plural", "Subject-Verb Agreement"]

BAND_INSTRUCTIONS = {
    "high": ("You are an ADVANCED learner. You usually understand even subtle, implicit hints "
             "and correct the error accurately on the first try."),
    "mid": ("You are an INTERMEDIATE learner. You correct the error when the hint is fairly "
            "specific, but you often miss vague or implicit hints and make a plausible but "
            "wrong change instead."),
    "low": ("You are a BEGINNER learner. Vague or implicit hints usually confuse you. You "
            "typically fix the error correctly ONLY when given an explicit rule with examples. "
            "For vague hints, make a small plausible change that may not fix the real problem."),
}


# ==================================================================
# Persona (LLM)
# ==================================================================
def make_llm_persona(model: str) -> Callable[..., str]:
    from aida import get_client
    client = get_client()

    def persona(band: str, sentence: str, tutor_messages: str) -> str:
        system = ("You are role-playing an English language learner revising your own sentence in "
                  "a tutoring chat. " + BAND_INSTRUCTIONS[band] +
                  "\nReply with ONLY your revised full sentence, nothing else.")
        user = f"Your sentence:\n{sentence}\n\nThe tutor says:\n{tutor_messages}\n\nYour revised sentence:"
        resp = client.messages.create(model=model, max_tokens=300, system=system,
                                      messages=[{"role": "user", "content": user}])
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text").strip()
        return text.splitlines()[0].strip().strip('"').strip() if text else sentence
    return persona


# ==================================================================
# Runtimes
# ==================================================================
def _active_from_state(state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    sents = state.get("sentences", [])
    i = state.get("current_sentence_idx", 0)
    while i < len(sents) and sents[i]["error_idx"] >= len(sents[i]["errors"]):
        i += 1
    if i >= len(sents):
        return None
    s = sents[i]
    err = s["errors"][s["error_idx"]]
    return {"sent_idx": i, "error_type": err["error_type"], "span": err["erroneous_part"],
            "hint_idx": state.get("current_hint_idx", 0), "sentence": s["current"]}


class RealRuntime:
    """Drives aida's graph headless, as the Streamlit UI does."""
    def __init__(self):
        from aida import build_graph, fresh_state
        self.graph, self._fresh, self.state = build_graph(), fresh_state, None

    def _send(self, event) -> bool:
        try:
            self.state["event"] = event
            self.state.update(self.graph.invoke(self.state))
            return True
        except Exception as ex:  # noqa: BLE001
            print(f"  [warn] graph invoke failed: {type(ex).__name__}: {ex}", file=sys.stderr)
            return False

    def analyze(self, text: str) -> bool:
        self.state = self._fresh()
        return self._send({"type": "analyze", "text": text})

    def n_detected(self) -> int:
        return sum(len(s["errors"]) for s in self.state.get("sentences", []))

    def ensure_prompt(self) -> bool:
        h = self.state["conversation_history"]
        if self.state.get("needs_prompt") or not h or h[-1]["role"] == "user":
            return self._send({"type": ""})
        return True

    def active_state(self):
        return _active_from_state(self.state)

    def history(self):
        return self.state["conversation_history"]

    def submit(self, revision: str) -> bool:
        self.state["conversation_history"].append({"role": "user", "msg": revision})
        return self._send({"type": "attempt", "user_input": revision})


class MockRuntime:
    """Offline runtime for testing the driver and metrics. `plan[i]` is the number
    of REJECTs before the i-th error is accepted; 4 or more means the persona never
    fixes it, so AIDA explains it after DA4 and moves on (as the real app does)."""
    def __init__(self, plan: List[int], types: Optional[List[str]] = None):
        self.plan, self.types = plan, types or ["Plural"] * len(plan)

    def analyze(self, text):
        self._h, self.hint, self.ptr, self.fails = [], 0, 0, 0
        self._h.append({"role": "assistant", "msg": "🔤 prompt DA1"})
        return True

    def n_detected(self):
        return len(self.plan)

    def ensure_prompt(self):
        if self.ptr >= len(self.plan):
            if "All errors fixed" not in self._h[-1]["msg"]:
                self._h.append({"role": "assistant", "msg": "🎉 All errors fixed. Great job!"})
        elif self._h[-1]["role"] != "assistant" or not self._h[-1]["msg"].startswith("🔤"):
            self._h.append({"role": "assistant", "msg": f"🔤 prompt DA{self.hint + 1}"})
        return True

    def active_state(self):
        if self.ptr >= len(self.plan):
            return None
        return {"sent_idx": 0, "error_type": self.types[self.ptr], "span": "x",
                "hint_idx": self.hint, "sentence": "s"}

    def history(self):
        return self._h

    def submit(self, revision):
        self._h.append({"role": "user", "msg": revision})
        if self.fails < self.plan[self.ptr]:
            self.fails += 1
            if self.hint < 3:
                self.hint += 1
                self._h.append({"role": "assistant", "msg": "❌ Not quite."})
            else:
                self._h.append({"role": "assistant", "msg": "📘 Here is the explanation: ..."})
                self.ptr, self.fails, self.hint = self.ptr + 1, 0, 0
        else:
            self._h.append({"role": "assistant", "msg": "✅ Fabulous!"})
            self.ptr, self.fails, self.hint = self.ptr + 1, 0, 0
        self.ensure_prompt()
        return True


# ==================================================================
# Session driver
# ==================================================================
def _tutor_messages(history: List[Dict[str, str]]) -> str:
    """AIDA's messages since the learner's last turn."""
    out = []
    for m in reversed(history):
        if m["role"] == "user":
            break
        out.append(m["msg"])
    return "\n\n".join(reversed(out))


def run_session(runtime, persona_fn, band: str, text: str, gold_types: List[str],
                max_turns: int = 30, max_attempts_per_error: int = 6) -> Dict[str, Any]:
    session = {"band": band, "text": text, "gold_types": gold_types, "n_detected": 0,
               "terminated": False, "aborted": False, "turns": 0, "format_failures": 0,
               "errors": [], "level_increases": 0, "increase_anomalies": 0,
               "new_errors": 0, "reset_anomalies": 0}
    if not runtime.analyze(text):
        session.update(format_failures=1, aborted=True)
        return session
    session["n_detected"] = runtime.n_detected()

    cur, prev_level, last_was_reject = None, None, False
    while session["turns"] < max_turns:
        if not runtime.ensure_prompt():
            session["format_failures"] += 1
            session["aborted"] = True
            break
        a = runtime.active_state()
        if a is None:
            session["terminated"] = True
            break
        level = a["hint_idx"] + 1
        if cur is None:
            cur = {"error_type": a["error_type"], "da_reached": level, "resolved": False,
                   "explained": False, "resolved_at": None, "attempts": 0, "escalations": 0}
            session["new_errors"] += 1
            session["reset_anomalies"] += level != 1
        elif level > prev_level:
            session["level_increases"] += 1
            session["increase_anomalies"] += not last_was_reject
        cur["da_reached"] = max(cur["da_reached"], level)
        prev_level = level

        try:
            revision = persona_fn(band=band, sentence=a["sentence"],
                                  tutor_messages=_tutor_messages(runtime.history()))
        except Exception as ex:  # noqa: BLE001
            print(f"  [warn] persona failed: {ex}", file=sys.stderr)
            revision = a["sentence"]

        n_before = len(runtime.history())
        ok = runtime.submit(revision)
        session["turns"] += 1
        cur["attempts"] += 1
        if not ok:
            session["format_failures"] += 1
            session["aborted"] = True
            break
        new = [m["msg"].lstrip() for m in runtime.history()[n_before:] if m["role"] == "assistant"]
        last_was_reject = any(m.startswith("❌") for m in new)
        if any(m.startswith("✅") for m in new):
            cur.update(resolved=True, resolved_at=level)
        elif any(m.startswith("📘") for m in new):
            cur["explained"] = True
        else:
            cur["escalations"] += 1
            if cur["attempts"] < max_attempts_per_error:
                continue
            session["aborted"] = True
            session["errors"].append(cur)
            cur = None
            break
        session["errors"].append(cur)
        cur, prev_level = None, None
    if cur is not None:
        session["errors"].append(cur)
    return session


# ==================================================================
# Aggregation and reporting
# ==================================================================
def _agg(sessions: List[Dict[str, Any]]) -> Dict[str, Any]:
    with_err = [s for s in sessions if s["n_detected"] > 0]
    errs = [e for s in sessions for e in s["errors"]]
    n = len(errs)
    turns = sum(s["turns"] + 1 for s in sessions)          # + the analyze step
    incr = sum(s["level_increases"] for s in sessions)
    newe = sum(s["new_errors"] for s in sessions)
    return {
        "n_sessions": len(sessions), "n_sessions_with_errors": len(with_err), "n_errors": n,
        "resolution_rate": sum(e["resolved"] for e in errs) / n if n else 0.0,
        "explained_rate": sum(e["explained"] for e in errs) / n if n else 0.0,
        "resolved_at": {lvl: sum(e["resolved_at"] == lvl for e in errs) for lvl in (1, 2, 3, 4)},
        "mean_da": statistics.mean(e["da_reached"] for e in errs) if errs else 0.0,
        "termination_rate": sum(s["terminated"] for s in with_err) / len(with_err) if with_err else 0.0,
        "escalation_validity": 1 - sum(s["increase_anomalies"] for s in sessions) / incr if incr else 1.0,
        "reset_validity": 1 - sum(s["reset_anomalies"] for s in sessions) / newe if newe else 1.0,
        "format_validity": 1 - sum(s["format_failures"] for s in sessions) / turns if turns else 1.0,
        "mean_turns": statistics.mean(s["turns"] for s in with_err) if with_err else 0.0,
    }


def aggregate(sessions):
    return {"overall": _agg(sessions),
            "by_band": {b: _agg([s for s in sessions if s["band"] == b]) for b in BANDS
                        if any(s["band"] == b for s in sessions)}}


def _ms(xs, pct=True):
    k = 100 if pct else 1
    d = 1 if pct else 2
    return f"{statistics.mean(xs)*k:.{d}f}" + (f" ± {statistics.stdev(xs)*k:.{d}f}" if len(xs) > 1 else "")


def report(runs: List[List[Dict[str, Any]]], n_texts: int, out: str):
    aggs = [aggregate(r) for r in runs]
    groups = list(aggs[0]["by_band"]) + ["overall"]
    get = lambda a, g: a["overall"] if g == "overall" else a["by_band"][g]  # noqa: E731
    o = aggs[0]["overall"]
    print(f"\nSimulated learners: {n_texts} texts x {len(aggs[0]['by_band'])} bands = {o['n_sessions']} "
          f"sessions per run ({o['n_sessions_with_errors']} with detected errors), {len(runs)} run(s)\n")
    h = (f"{'Band':<9}{'Sess':>5}{'Errs':>6}{'Resolved':>14}{'Explained':>14}{'Mean lvl':>14}"
         f"{'Term.':>14}  resolved at DA1/2/3/4 (run 1)")
    print(h); print("-" * len(h))
    for g in groups:
        ms = [get(a, g) for a in aggs]
        ra = ms[0]["resolved_at"]
        print(f"{g:<9}{ms[0]['n_sessions']:>5}{ms[0]['n_errors']:>6}"
              f"{_ms([m['resolution_rate'] for m in ms]):>14}{_ms([m['explained_rate'] for m in ms]):>14}"
              f"{_ms([m['mean_da'] for m in ms], False):>14}{_ms([m['termination_rate'] for m in ms]):>14}"
              f"  {ra[1]}/{ra[2]}/{ra[3]}/{ra[4]}")
    print(f"\nEscalation validity: {_ms([a['overall']['escalation_validity'] for a in aggs])}%  "
          f"(DA-level increases that followed a REJECT)")
    print(f"Reset validity:      {_ms([a['overall']['reset_validity'] for a in aggs])}%  "
          f"(errors that started at DA1)")
    print(f"Format validity:     {_ms([a['overall']['format_validity'] for a in aggs])}%  "
          f"(turns with no detector/gate/runtime failure)")

    os.makedirs(out, exist_ok=True)
    cols = ["n_sessions", "n_sessions_with_errors", "n_errors", "resolution_rate", "explained_rate",
            "mean_da", "termination_rate", "escalation_validity", "reset_validity", "format_validity",
            "mean_turns"]
    with open(os.path.join(out, "simulated_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "band"] + cols + ["resolved_at_da1", "resolved_at_da2", "resolved_at_da3",
                                             "resolved_at_da4"])
        for i, a in enumerate(aggs, 1):
            for g in groups:
                m = get(a, g)
                w.writerow([i, g] + [f"{m[c]:.4f}" if isinstance(m[c], float) else m[c] for c in cols]
                           + [m["resolved_at"][l] for l in (1, 2, 3, 4)])
    with open(os.path.join(out, "simulated_sessions.jsonl"), "w", encoding="utf-8") as f:
        for i, r in enumerate(runs, 1):
            for s in r:
                f.write(json.dumps({"run": i, **s}, ensure_ascii=False) + "\n")

    def cell(ms, key, pct=True):
        xs = [m[key] for m in ms]
        k, d = (100, 1) if pct else (1, 2)
        return f"{statistics.mean(xs)*k:.{d}f}" + (f"$\\pm${statistics.stdev(xs)*k:.{d}f}" if len(xs) > 1 else "")

    lines = [r"\begin{table}[htb]", r"    \centering", r"    \small", r"    \begin{tabular}{lcccccc}",
             r"    \hline",
             r"    \textbf{Persona} & \textbf{Errors} & \textbf{Resolved} & \textbf{Explained} & "
             r"\textbf{Mean lvl} & \textbf{Term.} \\", r"    \hline"]
    for g in groups:
        ms = [get(a, g) for a in aggs]
        if g == "overall":
            lines.append(r"    \hline")
        lines.append(f"    {g.capitalize()} & {ms[0]['n_errors']} & {cell(ms, 'resolution_rate')} & "
                     f"{cell(ms, 'explained_rate')} & {cell(ms, 'mean_da', False)} & "
                     f"{cell(ms, 'termination_rate')} \\\\")
    lines += [r"    \hline", r"    \end{tabular}",
              r"    \caption{Simulated-learner behavior over the full mediation loop on "
              f"{n_texts} learner sentences per persona. Errors: error segments mediated; Resolved "
              r"and Explained are percentages of them; Mean lvl is the mean highest DA level reached; "
              r"Term.\ is the percentage of sessions with detected errors that reached the "
              r"``all errors fixed'' state." +
              (f" Mean $\\pm$ SD over {len(runs)} runs." if len(runs) > 1 else "") + "}",
              r"    \label{tab:sim}", r"\end{table}"]
    with open(os.path.join(out, "simulated_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote: {out}/simulated_scores.csv, simulated_sessions.jsonl, simulated_table.tex")


# ==================================================================
# Text selection
# ==================================================================
def load_texts(path: str, per_type: int, seed: int) -> List[Dict[str, Any]]:
    """Distinct gold sentences, up to `per_type` for each error type (a sentence is
    used once, for the first type it is drawn for)."""
    items = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    chosen, used = [], set()
    for t in TYPES:
        pool = [it for it in items if t in {e["error_type"] for e in it["errors"]} and it["text"] not in used]
        rng.shuffle(pool)
        for it in pool[:per_type]:
            used.add(it["text"])
            chosen.append({"text": it["text"], "types": sorted({e["error_type"] for e in it["errors"]})})
    return chosen


# ==================================================================
# Self-test
# ==================================================================
def _selftest():
    print("Self-test of the driver and metrics (MockRuntime, no API calls)...")
    dummy = lambda **kw: "revision"  # noqa: E731
    s1 = run_session(MockRuntime([0]), dummy, "high", "t", [])
    assert s1["terminated"] and s1["errors"][0]["resolved_at"] == 1
    s2 = run_session(MockRuntime([2]), dummy, "low", "t", [])
    e = s2["errors"][0]
    assert e["resolved_at"] == 3 and e["escalations"] == 2 and s2["level_increases"] == 2
    s3 = run_session(MockRuntime([9]), dummy, "low", "t", [])
    e = s3["errors"][0]
    assert s3["terminated"] and e["explained"] and not e["resolved"] and e["da_reached"] == 4 and e["attempts"] == 4
    s4 = run_session(MockRuntime([1, 0, 9]), dummy, "mid", "t", [])
    assert [x["resolved"] for x in s4["errors"]] == [True, True, False] and s4["reset_anomalies"] == 0
    agg = aggregate([s1, s2, s3, s4])["overall"]
    assert agg["n_errors"] == 6 and abs(agg["resolution_rate"] - 4 / 6) < 1e-9
    assert abs(agg["explained_rate"] - 2 / 6) < 1e-9 and agg["termination_rate"] == 1.0
    assert agg["escalation_validity"] == 1.0 and agg["reset_validity"] == 1.0
    assert agg["resolved_at"] == {1: 2, 2: 1, 3: 1, 4: 0}
    print(f"  resolved {agg['resolution_rate']:.3f}, explained {agg['explained_rate']:.3f}, "
          f"mean level {agg['mean_da']:.2f}, termination {agg['termination_rate']:.2f}, "
          f"escalation validity {agg['escalation_validity']:.2f}  [OK]")
    texts = load_texts("data/eval1.jsonl", 5, 13)
    assert len({t["text"] for t in texts}) == len(texts)
    print(f"  text sample: {len(texts)} distinct sentences, 5 per type  [OK]")
    print("Self-test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/eval1.jsonl", help="sentences to use (eval1 format)")
    ap.add_argument("--out", default="results/eval3")
    ap.add_argument("--bands", nargs="+", default=BANDS)
    ap.add_argument("--per-type", type=int, default=5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--max-attempts", type=int, default=6)
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
        return

    from aida import MODEL
    texts = load_texts(args.gold, args.per_type, args.seed)
    n_sess = len(texts) * len(args.bands)
    print(f"{len(texts)} texts x {len(args.bands)} bands = {n_sess} sessions per run; "
          f"model {MODEL} for AIDA and the persona.")
    print(f"API calls depend on the personas: each session makes 1 detection call, then per "
          f"attempt 1 persona call + 1 gate call (+1 re-analysis when accepted). Expect roughly "
          f"{n_sess * 9 * args.runs} calls in total; the cap is {n_sess * (1 + 3 * args.max_turns) * args.runs}.")
    persona = make_llm_persona(MODEL)
    runtime = RealRuntime()
    runs = []
    for r in range(args.runs):
        sessions, k = [], 0
        for band in args.bands:
            for t in texts:
                k += 1
                print(f"  run {r + 1}/{args.runs}  session {k}/{n_sess} ({band})", file=sys.stderr)
                sessions.append(run_session(runtime, persona, band, t["text"], t["types"],
                                            max_turns=args.max_turns,
                                            max_attempts_per_error=args.max_attempts))
                if args.sleep:
                    time.sleep(args.sleep)
        runs.append(sessions)
    report(runs, len(texts), args.out)


if __name__ == "__main__":
    main()
