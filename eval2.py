"""
Section 3.2: the revision gate (LLM Node 2, aida.eval_correction_step).

The gate returns ACCEPT (advance) or REJECT (escalate to the next DA level). For
each gold edit we build four learner revisions:

    resolved_full       the sentence with only the target edit applied     -> ACCEPT
    resolved_span       only the corrected span (learner mode b)           -> ACCEPT
    unresolved_original the original sentence, unchanged                   -> REJECT
    unresolved_partial  the sentence's OTHER gold edits applied, the target
                        left in place (only when the sentence has others)  -> REJECT

All four come straight from the gold file (build_gold.py makes them by applying
the corpus edits), so no revision is built by guesswork. The other gold errors in
the sentence are passed to the gate as errors to ignore, as the app does.
An unchanged revision is rejected by a rule in code, with no API call.

REJECT is the positive class. We report accuracy, REJECT and ACCEPT precision /
recall / F1, results per error type and per case kind, and an always-REJECT baseline.

Usage:
    python eval2.py --gold data/eval2.jsonl --out results/eval2 [--runs 3]
    python eval2.py --selftest          # offline, no API key needed
"""
import os
import sys
import csv
import json
import time
import argparse
import statistics
from typing import Any, Callable, Dict, List, Tuple

from aida import TARGET_ERROR_TYPES, build_candidate, _norm_ws

POS, NEG = "REJECT", "ACCEPT"
KINDS = ["resolved_full", "resolved_span", "unresolved_original", "unresolved_partial"]


def load_gold(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def build_cases(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    err = {"error_type": item["error_type"], "erroneous_part": item["span"], "explanation": "",
           "start": item["start"], "end": item["end"]}
    others = [{"error_type": o["error_type"], "erroneous_part": o["span"], "explanation": "",
               "start": o["start"], "end": o["end"]} for o in item.get("other_errors", [])]
    cases = [("resolved_full", NEG, item["corrected"]),
             ("resolved_span", NEG, item["fix"]),
             ("unresolved_original", POS, item["text"])]
    if item.get("partial"):
        cases.append(("unresolved_partial", POS, item["partial"]))
    return [{"kind": k, "expected": exp, "learner_input": inp, "current_sentence": item["text"],
             "error_entry": err, "other_errors": others, "error_type": item["error_type"]}
            for k, exp, inp in cases]


def check_cases(cases: List[Dict[str, Any]]) -> None:
    """Offline checks that the cases are what they claim to be: the app's own
    candidate builder turns the span fix into the corrected sentence and reads the
    full corrected sentence as a full sentence."""
    for c in cases:
        cand, mode = build_candidate(c["current_sentence"], c["error_entry"], c["learner_input"])
        if c["kind"] == "resolved_span":
            full = next(x for x in cases if x["current_sentence"] == c["current_sentence"]
                        and x["error_entry"] is c["error_entry"] and x["kind"] == "resolved_full")
            assert mode == "span" and cand == _norm_ws(full["learner_input"]), (c, cand, mode)
        elif c["kind"] in ("resolved_full", "unresolved_partial"):
            assert mode == "full" and cand != _norm_ws(c["current_sentence"]), (c, cand, mode)


def run_eval(eval_fn: Callable[..., Dict[str, Any]], cases: List[Dict[str, Any]],
             sleep: float = 0.0, retries: int = 2) -> Dict[str, Any]:
    records, failures = [], 0
    for k, c in enumerate(cases, 1):
        res = None
        for attempt in range(retries + 1):
            try:
                res = eval_fn(c["current_sentence"], c["error_entry"], c["learner_input"], c["other_errors"])
                break
            except Exception as ex:  # noqa: BLE001
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))
                else:
                    print(f"  [warn] case {k}: gate failed: {ex}", file=sys.stderr)
        if res is None:
            failures += 1
            continue
        pred = POS if str(res.get("decision", "")).upper() == "REJECT" else NEG
        records.append({"error_type": c["error_type"], "kind": c["kind"], "expected": c["expected"],
                        "predicted": pred, "correct": pred == c["expected"],
                        "decided_by": "rule" if res.get("reason") == "unchanged" else "llm",
                        "target_fixed": res.get("target_fixed"), "new_error": res.get("new_error"),
                        "mode": res.get("mode"), "current_sentence": c["current_sentence"],
                        "learner_input": c["learner_input"], "candidate": res.get("updated_sentence")})
        if sys.stderr.isatty():
            print(f"  scored {k}/{len(cases)}", end="\r", file=sys.stderr)
        if sleep:
            time.sleep(sleep)
    return {"records": records, "failures": failures}


def _prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def metrics(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(r["expected"] == POS and r["predicted"] == POS for r in recs)
    fp = sum(r["expected"] == NEG and r["predicted"] == POS for r in recs)
    fn = sum(r["expected"] == POS and r["predicted"] == NEG for r in recs)
    tn = sum(r["expected"] == NEG and r["predicted"] == NEG for r in recs)
    n = len(recs)
    return {"n": n, "n_pos": tp + fn, "n_neg": fp + tn, "acc": (tp + tn) / n if n else 0.0,
            "cm": (tp, fp, fn, tn), "reject": _prf(tp, fp, fn), "accept": _prf(tn, fn, fp)}


def baseline_always_reject(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    return metrics([{**r, "predicted": POS} for r in recs])


def _ms(xs: List[float]) -> str:
    return f"{statistics.mean(xs)*100:.1f}" + (f" ± {statistics.stdev(xs)*100:.1f}" if len(xs) > 1 else "")


def report(runs: List[Dict[str, Any]], n_items: int, out: str):
    recs1 = runs[0]["records"]
    allm = [metrics(r["records"]) for r in runs]
    types = [t for t in TARGET_ERROR_TYPES if any(r["error_type"] == t for r in recs1)]
    kinds = [k for k in KINDS if any(r["kind"] == k for r in recs1)]
    print(f"\nRevision gate: {n_items} gold edits -> {allm[0]['n']} cases "
          f"({allm[0]['n_pos']} should REJECT, {allm[0]['n_neg']} should ACCEPT); "
          f"{len(runs)} run(s); gate failures per run: {[r['failures'] for r in runs]}")
    print(f"Accuracy {_ms([m['acc'] for m in allm])}")
    print(f"REJECT  P {_ms([m['reject'][0] for m in allm])}  R {_ms([m['reject'][1] for m in allm])}  "
          f"F1 {_ms([m['reject'][2] for m in allm])}")
    print(f"ACCEPT  P {_ms([m['accept'][0] for m in allm])}  R {_ms([m['accept'][1] for m in allm])}  "
          f"F1 {_ms([m['accept'][2] for m in allm])}")
    tp, fp, fn, tn = allm[0]["cm"]
    print(f"Confusion, run 1 (positive = REJECT): TP={tp} FP={fp} FN={fn} TN={tn}")
    b = baseline_always_reject(recs1)
    print(f"Always-REJECT baseline: accuracy {b['acc']*100:.1f}, REJECT P {b['reject'][0]*100:.1f} "
          f"R 100.0 F1 {b['reject'][2]*100:.1f}")
    rule = sum(r["decided_by"] == "rule" for r in recs1)
    print(f"Cases decided by the unchanged-input rule (no API call): {rule}")

    def by(field, values):
        rows = []
        for v in values:
            ms = [metrics([r for r in run["records"] if r[field] == v]) for run in runs]
            rows.append((v, ms))
        return rows

    print(f"\n{'By error type':<24}{'n':>5}{'Acc':>14}{'P_rej':>14}{'R_rej':>14}{'F1_rej':>14}{'R_acc':>14}")
    type_rows = by("error_type", types)
    for t, ms in type_rows:
        print(f"{t:<24}{ms[0]['n']:>5}{_ms([m['acc'] for m in ms]):>14}{_ms([m['reject'][0] for m in ms]):>14}"
              f"{_ms([m['reject'][1] for m in ms]):>14}{_ms([m['reject'][2] for m in ms]):>14}"
              f"{_ms([m['accept'][1] for m in ms]):>14}")
    print(f"\n{'By case kind':<24}{'n':>5}{'Acc':>14}")
    kind_rows = by("kind", kinds)
    for k, ms in kind_rows:
        print(f"{k:<24}{ms[0]['n']:>5}{_ms([m['acc'] for m in ms]):>14}")

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "revision_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "scope", "n", "accuracy", "p_reject", "r_reject", "f1_reject",
                    "p_accept", "r_accept", "f1_accept", "tp", "fp", "fn", "tn"])
        for i, run in enumerate(runs, 1):
            groups = [("overall", run["records"])]
            groups += [(t, [r for r in run["records"] if r["error_type"] == t]) for t in types]
            groups += [(k, [r for r in run["records"] if r["kind"] == k]) for k in kinds]
            groups += [("baseline_always_reject", None)]
            for name, rs in groups:
                m = baseline_always_reject(run["records"]) if rs is None else metrics(rs)
                w.writerow([i, name, m["n"], f"{m['acc']:.4f}"] + [f"{x:.4f}" for x in m["reject"] + m["accept"]]
                           + list(m["cm"]))
    with open(os.path.join(out, "revision_cases.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run"] + list(recs1[0].keys()))
        w.writeheader()
        for i, run in enumerate(runs, 1):
            for r in run["records"]:
                w.writerow({"run": i, **r})

    def cell(ms, get):
        xs = [get(m) for m in ms]
        return f"{statistics.mean(xs)*100:.1f}" + (f"$\\pm${statistics.stdev(xs)*100:.1f}" if len(xs) > 1 else "")

    lines = [r"\begin{table}[htb]", r"    \centering", r"    \small", r"    \begin{tabular}{lccccc}",
             r"    \hline",
             r"    \textbf{Target} & \textbf{n} & \textbf{Acc.} & \textbf{P$_{\textsc{rej}}$} & "
             r"\textbf{R$_{\textsc{rej}}$} & \textbf{R$_{\textsc{acc}}$} \\", r"    \hline"]
    for t, ms in type_rows:
        label = t.replace("Subject-Verb Agreement", "Subject--verb agr.")
        lines.append(f"    {label} & {ms[0]['n']} & {cell(ms, lambda m: m['acc'])} & "
                     f"{cell(ms, lambda m: m['reject'][0])} & {cell(ms, lambda m: m['reject'][1])} & "
                     f"{cell(ms, lambda m: m['accept'][1])} \\\\")
    lines += [r"    \hline",
              f"    All types & {allm[0]['n']} & {cell(allm, lambda m: m['acc'])} & "
              f"{cell(allm, lambda m: m['reject'][0])} & {cell(allm, lambda m: m['reject'][1])} & "
              f"{cell(allm, lambda m: m['accept'][1])} \\\\",
              f"    Always REJECT & {b['n']} & {b['acc']*100:.1f} & {b['reject'][0]*100:.1f} & 100.0 & 0.0 \\\\",
              r"    \hline", r"    \end{tabular}",
              r"    \caption{Revision gate (LLM Node 2) on resolved and unresolved revisions built from "
              f"{n_items} EFCAMDAT edits. P/R$_{{\\textsc{{rej}}}}$: precision and recall of REJECT "
              r"(escalate); R$_{\textsc{acc}}$: share of correct revisions accepted." +
              (f" Mean $\\pm$ SD over {len(runs)} runs." if len(runs) > 1 else "") + "}",
              r"    \label{tab:revision}", r"\end{table}"]
    with open(os.path.join(out, "revision_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote: {out}/revision_scores.csv, revision_cases.csv, revision_table.tex")


def _selftest(gold_path: str):
    print("Self-test of the revision cases and scoring (no API calls)...")
    gold = load_gold(gold_path)
    cases = [c for it in gold for c in build_cases(it)]
    check_cases(cases)
    print(f"  {len(gold)} edits -> {len(cases)} cases; span fixes splice into the corrected "
          f"sentence and full revisions are read as full sentences  [OK]")
    def oracle(cur, err, inp, others):
        c = next(c for c in cases if c["current_sentence"] == cur and c["error_entry"] is err
                 and c["learner_input"] == inp)
        return {"decision": c["expected"], "reason": "unchanged" if inp == cur else ""}
    m = metrics(run_eval(oracle, cases)["records"])
    assert m["acc"] == 1.0, m
    print("  oracle gate: accuracy 100%  [OK]")
    m = metrics(run_eval(lambda *a: {"decision": "REJECT"}, cases)["records"])
    assert m["reject"][1] == 1.0 and m["accept"][1] == 0.0
    print(f"  always-REJECT gate: REJECT recall 100%, ACCEPT recall 0%, accuracy {m['acc']*100:.1f}%  [OK]")
    print("Self-test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/eval2.jsonl")
    ap.add_argument("--out", default="results/eval2")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N gold edits")
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest(args.gold)
        return

    from aida import eval_correction_step, MODEL
    gold = load_gold(args.gold)[:args.limit]
    cases = [c for it in gold for c in build_cases(it)]
    check_cases(cases)
    n_api = sum(c["kind"] != "unresolved_original" for c in cases)
    print(f"Loaded {len(gold)} gold edits -> {len(cases)} cases. Model {MODEL}.")
    print(f"This makes {n_api * args.runs} API calls ({n_api} x {args.runs} run(s)); "
          f"{len(cases) - n_api} unchanged cases per run are decided without a call.")
    runs = []
    for i in range(args.runs):
        print(f"Run {i + 1}/{args.runs}")
        runs.append(run_eval(eval_correction_step, cases, sleep=args.sleep))
    report(runs, len(gold), args.out)


if __name__ == "__main__":
    main()
