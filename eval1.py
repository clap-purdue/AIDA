"""
Section 3.1: error detection (LLM Node 1).

Usage:
    python eval1.py --gold data/eval1.jsonl --out results/eval1 [--runs 3]
    python eval1.py --selftest          # offline, no API key needed
"""
import os
import sys
import csv
import json
import time
import argparse
import statistics
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Tuple

from aida import TARGET_ERROR_TYPES, split_sentences_with_offsets

Interval = Tuple[int, int]


# ------------------------------------------------------------------
# Loading and normalisation
# ------------------------------------------------------------------
def load_gold(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            text = obj["text"]
            errs = []
            for e in obj.get("errors", []):
                s, en = e.get("start"), e.get("end")
                if s is None or en is None:
                    idx = text.find(e["span"])
                    if idx < 0:
                        raise ValueError(f"span {e['span']!r} not found in {text!r}")
                    s, en = idx, idx + len(e["span"])
                errs.append({"error_type": e["error_type"].strip(), "span": text[s:en], "start": s, "end": en})
            items.append({"text": text, "errors": errs})
    return items


def normalize_predictions(text: str, detector_output: Dict[int, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Map aida's {sentence_index: [errors with sentence-relative offsets]} onto
    offsets into `text`. aida has already re-anchored each span on its text."""
    sents = split_sentences_with_offsets(text.strip())
    lead = len(text) - len(text.lstrip())
    preds = []
    for idx, errs in (detector_output or {}).items():
        if not (0 <= int(idx) < len(sents)):
            continue
        base = sents[int(idx)][1] + lead
        for e in errs:
            preds.append({"error_type": e["error_type"], "span": e["erroneous_part"],
                          "start": base + e["start"], "end": base + e["end"]})
    return preds


# ------------------------------------------------------------------
# Matching
# ------------------------------------------------------------------
def _overlap(a: Interval, b: Interval) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def match(gold: List[Dict[str, Any]], pred: List[Dict[str, Any]], typed: bool = True) -> Dict[str, List[int]]:
    """Greedy one-to-one matching: a prediction is a TP if it overlaps an unmatched
    gold error (of the same type when typed=True). Returns {type: [tp, fp, fn]}
    (a single key "any" when typed=False)."""
    counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    key = (lambda e: e["error_type"]) if typed else (lambda e: "any")
    for t in {key(g) for g in gold} | {key(p) for p in pred}:
        gs = [g for g in gold if key(g) == t]
        ps = [p for p in pred if key(p) == t]
        used = [False] * len(gs)
        for p in ps:
            hit = next((i for i, g in enumerate(gs)
                        if not used[i] and _overlap((p["start"], p["end"]), (g["start"], g["end"]))), None)
            if hit is None:
                counts[t][1] += 1
            else:
                used[hit] = True
                counts[t][0] += 1
        counts[t][2] += used.count(False)
    return counts


def prf(tp: int, fp: int, fn: int, beta: float = 0.5) -> Tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    b2 = beta * beta
    f = (1 + b2) * p * r / (b2 * p + r) if (b2 * p + r) > 0 else 0.0
    return p, r, f


# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------
def run_eval(detect_fn: Callable[[str], Any], gold: List[Dict[str, Any]],
             sleep: float = 0.0, retries: int = 2) -> Dict[str, Any]:
    per_type: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    span_only = [0, 0, 0]
    rows, failures = [], 0
    for k, item in enumerate(gold, 1):
        preds, ok = [], False
        for attempt in range(retries + 1):
            try:
                preds = normalize_predictions(item["text"], detect_fn(item["text"]))
                ok = True
                break
            except Exception as ex:  # noqa: BLE001
                if attempt < retries:
                    time.sleep(1.0 * (attempt + 1))
                else:
                    print(f"  [warn] item {k}: detector failed: {ex}", file=sys.stderr)
        failures += not ok
        for t, c in match(item["errors"], preds).items():
            for j in range(3):
                per_type[t][j] += c[j]
        for j, v in enumerate(match(item["errors"], preds, typed=False)["any"]):
            span_only[j] += v
        rows.append({"text": item["text"], "n_gold": len(item["errors"]), "n_pred": len(preds),
                     "gold": "; ".join(f"{g['error_type']}:{g['span']}" for g in item["errors"]),
                     "pred": "; ".join(f"{p['error_type']}:{p['span']}" for p in preds),
                     "detector_ok": ok})
        if sys.stderr.isatty():
            print(f"  scored {k}/{len(gold)}", end="\r", file=sys.stderr)
        if sleep:
            time.sleep(sleep)
    if sys.stderr.isatty():
        print(" " * 40, end="\r", file=sys.stderr)
    return {"per_type": dict(per_type), "span_only": span_only, "rows": rows, "failures": failures}


def summarize(per_type: Dict[str, List[int]]) -> Dict[str, Any]:
    order = [t for t in TARGET_ERROR_TYPES if t in per_type] + sorted(set(per_type) - set(TARGET_ERROR_TYPES))
    rows, T = [], [0, 0, 0]
    for t in order:
        tp, fp, fn = per_type[t]
        rows.append((t, tp, fp, fn) + prf(tp, fp, fn))
        T = [T[0] + tp, T[1] + fp, T[2] + fn]
    return {"rows": rows, "micro": tuple(T) + prf(*T)}


# ------------------------------------------------------------------
# Reporting
# ------------------------------------------------------------------
def _ms(xs: List[float]) -> str:
    return f"{statistics.mean(xs)*100:.1f}" + (f" ± {statistics.stdev(xs)*100:.1f}" if len(xs) > 1 else "")


def report(runs: List[Dict[str, Any]], n_items: int, out: str):
    sums = [summarize(r["per_type"]) for r in runs]
    types = [row[0] for row in sums[0]["rows"]]
    print(f"\nDetection on {n_items} sentences, {len(runs)} run(s); detector failures per run: "
          f"{[r['failures'] for r in runs]}\n")
    h = f"{'Target':<24}{'gold':>5}{'TP':>5}{'FP':>5}{'FN':>5}{'P':>14}{'R':>14}{'F0.5':>14}"
    print(h); print("-" * len(h))

    def line(name, getter):
        vals = [getter(s) for s in sums]
        tp, fp, fn = vals[0][0], vals[0][1], vals[0][2]
        print(f"{name:<24}{tp + fn:>5}{tp:>5}{fp:>5}{fn:>5}"
              f"{_ms([v[3] for v in vals]):>14}{_ms([v[4] for v in vals]):>14}{_ms([v[5] for v in vals]):>14}")
        return vals

    table = {}
    for t in types:
        table[t] = line(t, lambda s, t=t: next((r[1:] for r in s["rows"] if r[0] == t), (0, 0, 0, 0, 0, 0)))
    print("-" * len(h))
    table["micro-average"] = line("Micro-average", lambda s: s["micro"])
    so = [tuple(r["span_only"]) + prf(*r["span_only"]) for r in runs]
    print(f"{'Span only (any type)':<24}{so[0][0] + so[0][2]:>5}{so[0][0]:>5}{so[0][1]:>5}{so[0][2]:>5}"
          f"{_ms([v[3] for v in so]):>14}{_ms([v[4] for v in so]):>14}{_ms([v[5] for v in so]):>14}")
    if len(runs) > 1:
        print("(counts are from run 1; P/R/F0.5 are mean ± SD over runs)")

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "detection_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run", "target", "n_gold", "tp", "fp", "fn", "precision", "recall", "f0.5"])
        for i, s in enumerate(sums, 1):
            for t, tp, fp, fn, p, r, f5 in s["rows"]:
                w.writerow([i, t, tp + fn, tp, fp, fn, f"{p:.4f}", f"{r:.4f}", f"{f5:.4f}"])
            tp, fp, fn, p, r, f5 = s["micro"]
            w.writerow([i, "micro-average", tp + fn, tp, fp, fn, f"{p:.4f}", f"{r:.4f}", f"{f5:.4f}"])
            tp, fp, fn = runs[i - 1]["span_only"]
            p, r, f5 = prf(tp, fp, fn)
            w.writerow([i, "span-only", tp + fn, tp, fp, fn, f"{p:.4f}", f"{r:.4f}", f"{f5:.4f}"])
    with open(os.path.join(out, "detection_items.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run"] + list(runs[0]["rows"][0].keys()))
        w.writeheader()
        for i, r in enumerate(runs, 1):
            for row in r["rows"]:
                w.writerow({"run": i, **row})

    def cell(vals, j):
        m = statistics.mean(v[j] for v in vals) * 100
        return f"{m:.1f}" + (f"$\\pm${statistics.stdev([v[j] for v in vals])*100:.1f}" if len(vals) > 1 else "")

    lines = [r"\begin{table}[htb]", r"    \centering", r"    \small", r"    \begin{tabular}{lcccc}",
             r"    \hline",
             r"    \textbf{Target} & \textbf{n} & \textbf{P} & \textbf{R} & \textbf{$F_{0.5}$} \\",
             r"    \hline"]
    for t in types:
        v = table[t]
        label = t.replace("Subject-Verb Agreement", "Subject--verb agr.")
        lines.append(f"    {label} & {v[0][0] + v[0][2]} & {cell(v, 3)} & {cell(v, 4)} & {cell(v, 5)} \\\\")
    v = table["micro-average"]
    lines += [r"    \hline",
              f"    Micro-average & {v[0][0] + v[0][2]} & {cell(v, 3)} & {cell(v, 4)} & {cell(v, 5)} \\\\",
              f"    Span only (any type) & {so[0][0] + so[0][2]} & {cell(so, 3)} & {cell(so, 4)} & {cell(so, 5)} \\\\",
              r"    \hline", r"    \end{tabular}",
              r"    \caption{Span-and-type error-detection performance of AIDA's LLM Node 1 on "
              f"{n_items} EFCAMDAT learner sentences. n is the number of gold errors." +
              (f" Mean $\\pm$ SD over {len(runs)} runs." if len(runs) > 1 else "") + "}",
              r"    \label{tab:detection}", r"\end{table}"]
    with open(os.path.join(out, "detection_table.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote: {out}/detection_scores.csv, detection_items.csv, detection_table.tex")


# ------------------------------------------------------------------
# Self-test (offline)
# ------------------------------------------------------------------
def _selftest(gold_path: str):
    print("Self-test of the detection scorer (no API calls)...")
    gold = load_gold(gold_path)

    def oracle(text):
        item = next(g for g in gold if g["text"] == text)
        return {0: [{"error_type": e["error_type"], "erroneous_part": e["span"], "explanation": "",
                     "start": e["start"], "end": e["end"]} for e in item["errors"]]}

    s = summarize(run_eval(oracle, gold)["per_type"])
    assert s["micro"][3:] == (1.0, 1.0, 1.0), s["micro"]
    print(f"  oracle detector on {len(gold)} sentences: micro P/R/F0.5 = 1/1/1  [OK]")

    r = run_eval(lambda text: {}, gold)
    s = summarize(r["per_type"])
    assert s["micro"][0] == 0 and s["micro"][2] == sum(len(g["errors"]) for g in gold)
    print("  empty detector: recall 0, every gold error a false negative  [OK]")

    def wrong_type(text):
        out = oracle(text)
        absent = [t for t in TARGET_ERROR_TYPES if t not in {e["error_type"] for e in out[0]}]
        for e in out[0]:
            e["error_type"] = absent[0]
        return out
    r = run_eval(wrong_type, gold)
    assert summarize(r["per_type"])["micro"][0] == 0 and r["span_only"][1] == 0
    print("  right spans, wrong types: typed TP 0, span-only perfect  [OK]")
    print("Self-test passed.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/eval1.jsonl")
    ap.add_argument("--out", default="results/eval1")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between API calls")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest(args.gold)
        return

    from aida import build_error_correction_dataset, MODEL
    gold = load_gold(args.gold)[:args.limit]
    print(f"Loaded {len(gold)} gold sentences ({sum(len(g['errors']) for g in gold)} errors) "
          f"from {args.gold}. Model {MODEL}.")
    print(f"This makes {len(gold) * args.runs} API calls ({len(gold)} x {args.runs} run(s)).")
    runs = []
    for i in range(args.runs):
        print(f"Run {i + 1}/{args.runs}")
        runs.append(run_eval(build_error_correction_dataset, gold, sleep=args.sleep))
    report(runs, len(gold), args.out)


if __name__ == "__main__":
    main()
