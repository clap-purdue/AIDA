"""
Build the evaluation gold files from the 60 EFCAMDAT texts (data/efcamdat_60.csv).

Usage:  python build_gold.py --csv data/efcamdat_60.csv --out data
"""
import re
import csv
import json
import difflib
import argparse
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from aida import split_sentences_with_offsets, TARGET_ERROR_TYPES

TAG2TYPE = {"AG": "Subject-Verb Agreement", "AR": "Article Usage", "PL": "Plural",
            "PR": "Preposition", "SP": "Spelling", "VT": "Verb Tense"}

# ---------------------------------------------------------------------------
# Annotation decisions, keyed by (tag, row number in the CSV counting the header
# as row 1, selection, correction). Each is stated with its reason and is
# written to gold_log.csv.
#   ("relabel", new_type, reason)  the edit is plainly another target type
#   ("drop", reason)               the edit is not one of the six target types
#   ("extend", sel, cor, reason)   the annotated edit alone is not a correct
#                                  fix; widen it to the smallest correct one
# ---------------------------------------------------------------------------
DECISIONS: Dict[Tuple[str, int, str, str], Tuple] = {
    # Tagged AG (agreement)
    ("AG", 3, "is ", "are"): ("drop", "the correction changes the subject pronoun (it is -> they are); "
                                      "'it is' has no agreement error, and 'it are' would be wrong"),
    ("AG", 5, "ends ", "end"): ("relabel", "Verb Tense", "verb form after 'will' (will begin ... and end)"),
    ("AG", 7, "I've", "I am"): ("relabel", "Verb Tense", "wrong auxiliary in a progressive form (I've going)"),
    ("AG", 9, "", "am"): ("relabel", "Verb Tense", "missing auxiliary in 'going to' future (i going)"),
    # Tagged PL (plural)
    ("PL", 26, "", "s"): ("extend", "trip", "trips", "the corpus writes the plural suffix as a separate token 's'"),
    ("PL", 28, "lives", "live"): ("relabel", "Subject-Verb Agreement", "verb agreement with 'they', not a noun plural"),
    # Tagged PR (preposition)
    ("PR", 40, "", "to"): ("relabel", "Verb Tense", "infinitive marker 'to' before a verb (verb form), not a preposition"),
    # Tagged SP (spelling)
    ("SP", 44, "2 ", "two"): ("drop", "numeral written as a word: a style choice, not a spelling error"),
    ("SP", 44, "childs", "children"): ("relabel", "Plural", "irregular plural noun form"),
    ("SP", 44, "german", "German"): ("drop", "capitalization only (a separate EFCAMDAT category)"),
    # Tagged VT (verb tense)
    ("VT", 54, "offers", "are offering"): ("relabel", "Subject-Verb Agreement", "'They offers': the verb does not agree with 'they'"),
    ("VT", 59, "like", "likes"): ("relabel", "Subject-Verb Agreement", "'She like': the verb does not agree with 'she'"),
}

Edit = Dict[str, Any]


def parse_corrections(s: str) -> List[Tuple[str, str]]:
    return [(a, b) for a, b in re.findall(r'Selection: "(.*?)" -> Correction: "(.*?)"', s)]


def tokens_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _norm(tok: str) -> str:
    return tok.lower()


def diff_blocks(orig: str, corr: str):
    """Word-level, case-insensitive diff. Yields (tag, i1, i2, j1, j2) over token lists."""
    ot, ct = tokens_with_offsets(orig), tokens_with_offsets(corr)
    sm = difflib.SequenceMatcher(None, [_norm(t) for t, _, _ in ot], [_norm(t) for t, _, _ in ct],
                                 autojunk=False)
    return ot, ct, [op for op in sm.get_opcodes() if op[0] != "equal"]


def locate(orig: str, corr: str, sel: str, cor: str, used: set) -> Optional[Edit]:
    """Return {start, end, repl} in original-text characters for one annotation."""
    ot, ct, ops = diff_blocks(orig, corr)
    sel_t = [_norm(t) for t in sel.split()]
    cor_t = [_norm(t) for t in cor.split()]
    cands = []
    for tag, i1, i2, j1, j2 in ops:
        o = [_norm(t) for t, _, _ in ot[i1:i2]]
        c = [_norm(t) for t, _, _ in ct[j1:j2]]
        # Try every place inside the block where the annotation fits.
        for a in range(i1, i2 + 1):
            if [_norm(t) for t, _, _ in ot[a:a + len(sel_t)]] != sel_t or a + len(sel_t) > i2:
                continue
            for b in range(j1, j2 - len(cor_t) + 1):
                if [_norm(t) for t, _, _ in ct[b:b + len(cor_t)]] != cor_t:
                    continue
                exact = (o == sel_t and c == cor_t)
                # relative position agreement inside the block
                skew = abs((a - i1) - (b - j1))
                cands.append((0 if exact else 1, skew, a, a + len(sel_t)))
    # Fall back: annotation selection present in the original near any diff block.
    if not cands and sel_t:
        for tag, i1, i2, j1, j2 in ops:
            for a in range(max(0, i1 - 2), min(len(ot), i2 + 2)):
                if [_norm(t) for t, _, _ in ot[a:a + len(sel_t)]] == sel_t:
                    cands.append((2, 0, a, a + len(sel_t)))
    for _, _, a, b in sorted(cands):
        if (a, b, cor) in used:
            continue
        used.add((a, b, cor))
        if b > a:   # replacement of tokens a..b
            start, end = ot[a][1], ot[b - 1][2]
            return {"start": start, "end": end, "repl": cor.strip(), "kind": "replace"}
        # insertion before token a (or at the end)
        pos = ot[a][1] if a < len(ot) else len(orig)
        return {"start": pos, "end": pos, "repl": cor.strip(), "kind": "insert"}
    return None


def apply_edits(text: str, edits: List[Edit]) -> str:
    out = text
    for e in sorted(edits, key=lambda e: e["start"], reverse=True):
        if e["kind"] == "insert":
            out = out[:e["start"]] + e["repl"] + " " + out[e["start"]:]
        else:
            out = out[:e["start"]] + e["repl"] + out[e["end"]:]
    return re.sub(r"\s+", " ", out).strip()


def span_for(sentence: str, e: Edit) -> Tuple[int, int]:
    """Gold span: the replaced words; for an insertion, the words on each side of the gap."""
    if e["kind"] == "replace":
        return e["start"], e["end"]
    toks = tokens_with_offsets(sentence)
    before = [t for t in toks if t[2] <= e["start"]]
    after = [t for t in toks if t[1] >= e["start"]]
    s = before[-1][1] if before else e["start"]
    en = after[0][2] if after else e["start"]
    while en > s + 1 and sentence[en - 1] in ".,!?;:":
        en -= 1
    return s, en


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/efcamdat_60.csv")
    ap.add_argument("--out", default="data")
    ap.add_argument("--show", action="store_true", help="print every located edit")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    log, located = [], []
    for rnum, r in enumerate(rows, start=2):
        tag, orig, corr = r["Tag"], r["Original Sentence"], r["Corrected Sentence"]
        used: set = set()
        for sel, cor in parse_corrections(r["Correction"]):
            entry = {"row": rnum, "tag": tag, "selection": sel, "correction": cor,
                     "type": TAG2TYPE[tag], "action": "kept", "reason": ""}
            dec = DECISIONS.get((tag, rnum, sel, cor))
            s_sel, s_cor = sel, cor
            if dec and dec[0] == "drop":
                entry.update(action="dropped", reason=dec[1]); log.append(entry); continue
            if dec and dec[0] == "relabel":
                entry.update(action="relabelled", type=dec[1], reason=dec[2])
            if dec and dec[0] == "extend":
                s_sel, s_cor = dec[1], dec[2]
                entry.update(action="extended", reason=dec[3])
            e = locate(orig, corr, s_sel, s_cor, used)
            if e is None:
                entry.update(action="unplaced", reason="no matching diff block")
                log.append(entry); continue
            sent = next(((s, a, b) for s, a, b in split_sentences_with_offsets(orig)
                         if a <= e["start"] <= b), None)
            if sent is None:
                entry.update(action="unplaced", reason="edit outside any sentence")
                log.append(entry); continue
            s_text, s_a, _ = sent
            e = {**e, "start": e["start"] - s_a, "end": e["end"] - s_a,
                 "type": entry["type"], "row": rnum, "tag": tag, "sel": sel, "cor": cor}
            entry["sentence"] = s_text
            log.append(entry)
            located.append((s_text, e))

    # Merge edits per sentence (the same essay appears under several tags).
    by_sent: Dict[str, List[Edit]] = {}
    for s, e in located:
        lst = by_sent.setdefault(s, [])
        if not any(x["start"] == e["start"] and x["end"] == e["end"] and x["repl"] == e["repl"] for x in lst):
            lst.append(e)

    eval1, eval2 = [], []
    for s, edits in by_sent.items():
        edits.sort(key=lambda x: x["start"])
        spans = [span_for(s, e) for e in edits]
        eval1.append({"text": s, "errors": [{"error_type": e["type"], "span": s[a:b], "start": a, "end": b}
                                            for e, (a, b) in zip(edits, spans)]})
        for k, (e, (a, b)) in enumerate(zip(edits, spans)):
            corrected = apply_edits(s, [e])
            fix = apply_edits(s[a:b], [{**e, "start": e["start"] - a, "end": e["end"] - a}])
            others = [x for i, x in enumerate(edits) if i != k]
            partial = apply_edits(s, others) if others else None
            eval2.append({"text": s, "error_type": e["type"], "span": s[a:b], "start": a, "end": b,
                          "fix": fix, "corrected": corrected, "partial": partial,
                          "other_errors": [{"error_type": x["type"], "span": s[c:d], "start": c, "end": d}
                                           for i, (x, (c, d)) in enumerate(zip(edits, spans)) if i != k],
                          "source_row": e["row"], "source_tag": e["tag"]})
            if args.show:
                print(f"[{e['tag']} r{e['row']}] {e['type']}: {e['sel']!r}->{e['cor']!r}\n"
                      f"   span={s[a:b]!r} fix={fix!r}\n   ORIG: {s}\n   FULL: {corrected}\n"
                      f"   PART: {partial}")

    # Checks: spans point at their text; each corrected sentence differs from the
    # original; each partial revision differs from the original and still holds the
    # target span's words.
    for x in eval2:
        assert x["text"][x["start"]:x["end"]] == x["span"], x
        assert x["corrected"] != re.sub(r"\s+", " ", x["text"]).strip(), x
        if x["partial"]:
            assert x["partial"] != re.sub(r"\s+", " ", x["text"]).strip(), x
            assert re.sub(r"[.,!?;:]+$", "", x["span"].split()[0]) in x["partial"], x
    for x in eval1:
        for e in x["errors"]:
            assert x["text"][e["start"]:e["end"]] == e["span"], x

    with open(f"{args.out}/eval1.jsonl", "w", encoding="utf-8") as f:
        for x in eval1:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(f"{args.out}/eval2.jsonl", "w", encoding="utf-8") as f:
        for x in eval2:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(f"{args.out}/gold_log.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["row", "tag", "selection", "correction", "type",
                                          "action", "reason", "sentence"])
        w.writeheader()
        for x in log:
            w.writerow({k: x.get(k, "") for k in w.fieldnames})

    acts = Counter(x["action"] for x in log)
    print(f"annotations: {len(log)}  " + "  ".join(f"{k}={v}" for k, v in sorted(acts.items())))
    print(f"eval1: {len(eval1)} sentences, {sum(len(x['errors']) for x in eval1)} gold errors")
    print(f"eval2: {len(eval2)} edits; with a partial revision: {sum(1 for x in eval2 if x['partial'])}")
    print("eval2 per type:", dict(Counter(x["error_type"] for x in eval2)))
    for x in log:
        if x["action"] == "unplaced":
            print("UNPLACED:", x)


if __name__ == "__main__":
    main()
