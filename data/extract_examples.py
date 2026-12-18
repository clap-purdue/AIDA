import re
from collections import defaultdict
import pandas as pd
from bs4 import BeautifulSoup

INPUT_CSV = "ef2_tbc.csv"
OUTPUT_CSV = "efcamdat_60.csv"
N_PER_TAG = 10

TAGS = ["SP", "AR", "PR", "VT", "PL", "AG"]


SYMBOL_RE = re.compile(r"<symbol>\s*(.*?)\s*</symbol>", re.DOTALL)


def normalize(text: str) -> str:
    """Collapse whitespace introduced when <change> tags are replaced."""
    return re.sub(r"\s+", " ", text).strip()


def symbols_in(entry: str) -> set:
    """Return the set of error-tag symbols present in one annotated entry."""
    return {s.strip() for s in SYMBOL_RE.findall(entry)}


def parse_entry(annotated_text: str):
    soup_o = BeautifulSoup(annotated_text, "html.parser")
    for change in soup_o.find_all("change"):
        sel = change.find("selection")
        change.replace_with(sel.get_text() if sel else "")
    original = normalize(soup_o.get_text(separator=" "))

    # Corrected: keep the correction.
    soup_c = BeautifulSoup(annotated_text, "html.parser")
    for change in soup_c.find_all("change"):
        cor = change.find("correct")
        change.replace_with(cor.get_text() if cor else "")
    corrected = normalize(soup_c.get_text(separator=" "))

    # Group each change by its symbol.
    soup_s = BeautifulSoup(annotated_text, "html.parser")
    by_symbol = defaultdict(list)
    for change in soup_s.find_all("change"):
        sym = change.find("symbol")
        if not sym:
            continue
        sel = change.find("selection")
        cor = change.find("correct")
        sel_text = sel.get_text() if sel else ""
        cor_text = cor.get_text() if cor else ""
        by_symbol[sym.get_text().strip()].append(
            f'Selection: "{sel_text}" -> Correction: "{cor_text}"'
        )
    return original, corrected, by_symbol

def collect_examples(texts, tags=None, n_per_tag=N_PER_TAG) -> pd.DataFrame:
    allowed = set(tags) if tags else None
    examples = defaultdict(list)
    for entry in texts:
        if not isinstance(entry, str):
            continue
        syms = symbols_in(entry)
        if allowed is not None:
            syms &= allowed  # keep only the tags we asked for
        # Only pay for a full parse if this entry can still fill a quota.
        needed = [s for s in syms if len(examples[s]) < n_per_tag]
        if not needed:
            # If we asked for specific tags and all are full, stop early.
            if allowed is not None and all(
                len(examples[t]) >= n_per_tag for t in allowed
            ):
                break
            continue
        original, corrected, by_symbol = parse_entry(entry)
        for sym in needed:
            examples[sym].append(
                {
                    "Tag": sym,
                    "Original Sentence": original,
                    "Corrected Sentence": corrected,
                    "Correction": " | ".join(by_symbol.get(sym, []))
                    or "No matching tag found",
                }
            )

    rows = [row for rows in examples.values() for row in rows]
    df = pd.DataFrame(
        rows,
        columns=["Tag", "Original Sentence", "Corrected Sentence", "Correction"],
    )
    return df.sort_values("Tag").reset_index(drop=True)


if __name__ == "__main__":
    df1 = pd.read_csv(INPUT_CSV)
    error_tagged = df1[df1["error.tagged"] == True]  # noqa: E712
    texts = error_tagged["text"].to_list()

    result = collect_examples(texts, tags=TAGS, n_per_tag=N_PER_TAG)

    # Coverage report.
    counts = result["Tag"].value_counts().sort_index()
    print(f"Found {counts.size} distinct tags.\n")
    print(counts.to_string())

    short = counts[counts < N_PER_TAG]
    if not short.empty:
        print(f"\nTags with fewer than {N_PER_TAG} examples:")
        print(short.to_string())

    # Flag any requested tags that never appeared in the corpus.
    if TAGS:
        missing = set(TAGS) - set(counts.index)
        if missing:
            print(f"\nRequested tags with no matches: {sorted(missing)}")

    result.to_csv(OUTPUT_CSV, index=False)
    print(f"\nWrote {len(result)} rows to {OUTPUT_CSV}")