import json
import re
from types import SimpleNamespace

TEXT = "She have two cat."
ERRS = {
    "sva": {"error_type": "Subject-Verb Agreement", "erroneous_part": "have", "start": 4, "end": 8,
            "explanation": "'She' is singular, so the verb is 'has'."},
    "pl": {"error_type": "Plural", "erroneous_part": "cat", "start": 13, "end": 16,
           "explanation": "After 'two' the noun is plural: 'cats'."},
}


def _remaining(sentence):
    out = []
    if re.search(r"\bShe have\b", sentence):
        out.append(dict(ERRS["sva"]))
    if re.search(r"\btwo cat\b", sentence):
        out.append(dict(ERRS["pl"]))
    return out


class _Messages:
    def __init__(self, log):
        self.log = log

    def create(self, **kw):
        prompt = kw["messages"][0]["content"]
        self.log.append(prompt)
        if "TEXT (numbered sentences)" in prompt:
            sents = re.findall(r"^(\d+): (.*)$", prompt, re.M)
            out = [{"sentence_index": int(i), "sentence": s, **e} for i, s in sents for e in _remaining(s)]
            out.append({"sentence_index": 0, "error_type": "Word Choice", "erroneous_part": "two", "start": 9, "end": 12, "explanation": ""})
            out.append({"sentence_index": 0, "error_type": "Spelling", "erroneous_part": "zzz", "start": 90, "end": 93, "explanation": ""})
            text = "```json\n" + json.dumps(out) + "\n```"
        elif "Analyze this EXACT sentence" in prompt:
            s = re.search(r"<sentence>(.*)</sentence>", prompt, re.S).group(1)
            text = json.dumps(_remaining(s))
        elif "checking ONE targeted grammar fix" in prompt:
            rev = re.search(r"<revision>(.*)</revision>", prompt, re.S).group(1)
            target = re.search(r"TARGET ERROR: (.*?) in", prompt).group(1)
            fixed = ("She has" in rev) if target == "Subject-Verb Agreement" else ("two cats" in rev)
            text = '{"target_fixed": %s, "new_error": false,}' % ("true" if fixed else "false")
        else:
            raise AssertionError("unexpected prompt: " + prompt[:80])
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


class FakeClient:
    def __init__(self):
        self.calls = []
        self.messages = _Messages(self.calls)
