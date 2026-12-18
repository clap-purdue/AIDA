# AIDA: AI-assisted Dynamic Assessment for L2 Writing

AIDA is an open-source chatbot that gives **written corrective feedback on second-language (L2) English writing** using the principles of **Dynamic Assessment (DA)**. It does not correct errors for the learner. For each error it first gives the least explicit prompt that might lead to self-correction. The prompts become more explicit only when a revision is still wrong.

- **Paper:** *Designing AI-assisted Dynamic Assessment (AIDA) Chatbot for L2 Writing* (under review)
- **Demo video:** _to be added_

---

## How it works

```
Learner text ──► LLM Node 1: error detection (six target types, JSON)
                        │
                        ▼
              one erroneous sentence at a time
                        │
   ┌────────────► show DA prompt (level 1 → 4)
   │                    │
   │              learner revision
   │                    │
   │            LLM Node 2: revision gate
   │             ACCEPT │        │ REJECT
   │                    ▼        └───────► escalate one DA level ──┐
   │      re-analyze sentence; next error / next sentence          │
   └───────────────────────────────────────────────────────────────┘
```

| Component | Where in `aida.py` | Role |
|---|---|---|
| Error detection (LLM Node 1) | `build_error_correction_dataset`, `reanalyze_sentence_errors` | Finds target errors and returns type, span, character offsets and an explanation |
| Revision gate (LLM Node 2) | `eval_correction_step` | Decides ACCEPT (target error fixed) or REJECT (escalate) |
| Mediation scale | `HINTS_BY_TYPE` | Four fixed, hand-written prompts for each error type (DA1 orient → DA4 explicit rule) |
| Orchestration | `build_graph` (LangGraph) | Deterministic routing: `analyze → show`, `attempt → show` |
| Interface | `page_text_input`, `page_chatbot` (Streamlit) | Text entry screen and chat screen |

### Target error types

| Type | Examples of what is flagged |
|---|---|
| Spelling | *beautifull*, *recieved* |
| Article Usage | missing or wrong *a / an / the* |
| Preposition | missing or wrong *in / on / at / to / for* |
| Verb Tense | wrong tense for the time frame |
| Plural | missing or wrong plural noun form |
| Subject-Verb Agreement | subject and verb disagree in number |

The categories were selected from error frequencies in the EF-Cambridge Open Language Database (EFCAMDAT); see Section 2.1 of the paper.

### Mediation levels

| Level | Kind | Shared or per type |
|---|---|---|
| DA1 | Orienting: "Do you think something small is missing or incorrect?" | Shared |
| DA2 | Localizing: points to the erroneous span, which is highlighted in red | Shared |
| DA3 | Metalinguistic hint | Per type |
| DA4 | Explicit rule with examples | Per type |

---

## Repository layout

```
aida.py                 # the chatbot (Streamlit + LangGraph + Anthropic API)
requirements.txt
eval1.py / eval1.jsonl  # Sec. 3.1  error-detection evaluation
eval2.py / eval2.jsonl  # Sec. 3.2  revision-gate evaluation
eval3.py                # Sec. 3.3  simulated-learner evaluation (uses eval2.jsonl texts)
results/                # outputs reported in the paper (CSV, JSONL, LaTeX tables)
logs/                   # created at runtime; per-session chat logs (git-ignored)
```

---

## Installation

Requirements: Python 3.10 or later and an [Anthropic API key](https://console.anthropic.com/).

```bash
git clone https://github.com/<org>/AIDA.git
cd AIDA
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the repository root (it is read with `python-dotenv`):

```bash
ANTHROPIC_API_KEY=sk-ant-...
# optional
AIDA_LOG_DIR=logs
```

Do not commit `.env`. Add it to `.gitignore` together with `logs/`.

---

## Running the chatbot

```bash
streamlit run aida.py
```

Then open the URL that Streamlit prints (by default http://localhost:8501).

1. **Paste or type a text** and click **Analyze Text**. AIDA reports how many target errors it found.
2. Click **Start Chatbot**. AIDA shows one erroneous sentence at a time with a DA1 prompt.
3. **Answer in either of two ways:**
   - (a) type the **whole sentence** with only the current error fixed, or
   - (b) type only the **replacement for the highlighted part** (from DA2 on, when the span is highlighted).
4. A correct revision moves you to the next error. An incorrect one moves you one level up the mediation scale.

Sidebar controls:

| Button | Effect |
|---|---|
| New conversation | Clears the chat and starts a new log file; keeps your progress on the sentences |
| Reset Practice | Restores the original sentences and re-analyzes them |
| Analyze New Text | Returns to the text entry screen |

### Configuration

| Setting | Where | Default |
|---|---|---|
| Model | `MODEL` in `aida.py` | `claude-haiku-4-5-20251001` |
| Log folder | `AIDA_LOG_DIR` environment variable | `logs` |
| API key | `ANTHROPIC_API_KEY` environment variable or `.env` | none (required) |

### Logs and privacy

For each session AIDA writes to `AIDA_LOG_DIR`:

- `session_<id>.jsonl`: every chat turn, with timestamp and the optional display name
- `session_<id>_errors.csv`: the errors detected in the submitted text

These files contain learner writing and possibly names, and are stored **unencrypted on the machine that runs the app**. Learner text is also sent to the Anthropic API. If you use AIDA with students, get the consent and ethics approval that your institution requires, and do not commit `logs/`.

---

## Adding a new error type

1. Add the four prompts to `HINTS_BY_TYPE` in `aida.py`. DA1 and DA2 can reuse `SHARED_DA1` and `SHARED_DA2`. Only DA2 may contain the `{span}` placeholder; keep every other prompt free of `{` and `}`, because each prompt is passed through `str.format(span=...)`.
2. Add the type's name and a one-line definition to the list that builds `ERROR_TYPE_DEFINITIONS`, using **exactly** the same name as the key in `HINTS_BY_TYPE`.

The detection and gate prompts are generated from these two structures, so no other code needs to change. Error types that the model returns but that are not in `HINTS_BY_TYPE` currently fall back to the Article Usage prompts.

---

## Reproducing the evaluation

All scripts import from `aida.py`, so **run them from the repository root** with `ANTHROPIC_API_KEY` set (also for `--selftest`, because importing `aida` creates the API client). LLM outputs are not deterministic, so numbers will vary slightly between runs.

### 1. Error detection (Section 3.1)

```bash
python eval1.py --gold eval1.jsonl --out results/eval1
```

Gold format, one JSON object per line:

```json
{"text": "She is a beautifull person.", "errors": [{"error_type": "Spelling", "span": "beautifull"}]}
```

A prediction counts as a true positive when its type matches an unmatched gold error and its span overlaps the gold span. Reports per-type precision, recall and F0.5 and a micro-average.

Outputs: `detection_scores.csv`, `detection_items.csv` (gold and predicted errors for each sentence), `detection_table.tex`.

### 2. Revision gate (Section 3.2)

```bash
python eval2.py --selftest                        # check the scoring logic
python eval2.py --gold eval2.jsonl --out results/eval2
```

Gold format, one JSON object per line:

```json
{"text": "...", "error_type": "Plural", "span": "cat", "fix": "cats", "partial": "a revision that leaves the error in place"}
```

From each item the script builds four cases: the full corrected sentence and the corrected span alone (both should be ACCEPTed), and the original sentence and the partial revision (both should be REJECTed). REJECT is the positive class.

Outputs: `revision_scores.csv`, `revision_cases.csv` (one row per case with the gate's decision), `revision_table.tex`.

### 3. Simulated learners (Section 3.3)

```bash
python eval3.py --selftest                        # offline check of the driver and metrics
python eval3.py --texts eval2.jsonl --out results/eval3 \
                --bands high mid low --limit-texts 8
```

Runs the full LangGraph loop with an LLM persona at three proficiency levels (high, mid, low) in place of a human learner. Limits: `--max-turns 24`, `--max-attempts 6` per error. Reports resolution rate, mean and maximum DA level, termination rate, escalation validity and format validity.

Outputs: `simulated_scores.csv`, `simulated_sessions.jsonl` (one trajectory per session), `simulated_table.tex`.

This evaluation checks the system's control flow. It does not measure learning.

### Data

The evaluation sentences are learner sentences from EFCAMDAT (Geertzen et al., 2013). EFCAMDAT is distributed under its own terms of use; check them before redistributing `eval1.jsonl` and `eval2.jsonl`, and request the corpus from the EF Research Lab at the University of Cambridge if you need more data.

---

## Limitations

- Detection and revision judgments come from a general-purpose LLM with zero-shot prompts; they can be wrong.
- The gate returns only ACCEPT or REJECT, so partial progress is not recognized.
- The mediation prompts are fixed, English-only and do not adapt to a learner's history.
- Only six error types are covered; word choice, word order and discourse errors are not.

---

## Citation

```bibtex
@inproceedings{aida2026,
  title     = {Designing {AI}-assisted Dynamic Assessment ({AIDA}) Chatbot for {L2} Writing},
  author    = {<authors>},
  booktitle = {<venue>},
  year      = {2026}
}
```

## License

<license>
