import os
import sys
import aida
import aida as _a
from streamlit.testing.v1 import AppTest
import tempfile
from fake_client import FakeClient, TEXT  

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]


def _graph():
    aida._client = FakeClient()
    return aida.build_graph(), aida.fresh_state()


def _send(g, st, ev):
    st["event"] = ev
    st.update(g.invoke(st))
    return st


def test_mediation_loop():
    g, st = _graph()
    _send(g, st, {"type": "analyze", "text": TEXT})
    assert len(st["sentences"]) == 1 and len(st["sentences"][0]["errors"]) == 2, st["sentences"]
    assert [e["error_type"] for e in st["sentences"][0]["errors"]] == ["Subject-Verb Agreement", "Plural"]
    assert aida.progress(st) == (0, 2)
    assert st["conversation_history"][-1]["msg"].endswith(aida.SHARED_DA1)

    def attempt(text):
        n = len(st["conversation_history"])
        st["conversation_history"].append({"role": "user", "msg": text})
        _send(g, st, {"type": "attempt", "user_input": text})
        return [m["msg"] for m in st["conversation_history"][n + 1:]]

    n_calls = len(aida._client.calls)
    msgs = attempt(TEXT)
    assert len(aida._client.calls) == n_calls, "unchanged input should not call the API"
    assert msgs[0] == "❌ Not quite." and ":red[have]" in msgs[1] and '"have"' in msgs[1], msgs
    assert st["current_hint_idx"] == 1

    msgs = attempt("has")
    assert msgs[0].startswith("✅ Good fix"), msgs
    assert st["sentences"][0]["current"] == "She has two cat."
    assert st["current_hint_idx"] == 0 and aida.progress(st) == (1, 2)
    assert "Plural" in "".join(aida._client.calls[-2:]) or msgs[1].endswith(aida.SHARED_DA1)
    gate_prompt = [c for c in aida._client.calls if "checking ONE targeted" in c][-1]
    assert 'Plural: "cat"' in gate_prompt, "other known errors must be passed to the gate"

    # Four wrong answers: DA1 -> DA2 -> DA3 -> DA4, then the explanation and the end.
    levels = []
    for _ in range(3):
        msgs = attempt("She has three cat.")
        assert msgs[0] == "❌ Not quite.", msgs
        levels.append(st["current_hint_idx"])
    assert levels == [1, 2, 3]
    assert aida.ERROR_TYPES["Plural"]["da4"] in st["conversation_history"][-1]["msg"]
    msgs = attempt("She has three cat.")
    assert msgs[0].startswith("📘 Here is the explanation: After 'two'"), msgs
    assert msgs[-1] == aida.ALL_DONE_MSG, msgs
    assert aida.progress(st) == (2, 2) and st["n_resolved"] == 1 and st["n_explained"] == 1
    print("mediation loop: detection cleanup, rule REJECT, span splice, ACCEPT + re-analysis, "
          "DA1-DA4 escalation, explanation and termination  [OK]")


def test_helpers():
    s = "Interesteds : To send C.V. for our office. Mr. Smith came. He left!"
    assert aida.split_sentences(s) == ["Interesteds : To send C.V. for our office.","Mr. Smith came.", "He left!"], aida.split_sentences(s)
    assert aida.normalize_error_type("subject verb agreement") == "Subject-Verb Agreement"
    assert aida.normalize_error_type("Word Choice") is None
    assert aida._now_iso().endswith("Z") and "+00:00" not in aida._now_iso()
    assert aida._safe_extract_json('{"a": 1,}') == {"a": 1}
    for t, hints in aida.HINTS_BY_TYPE.items():
        for i, h in enumerate(hints):
            assert ("{span}" in h) == (i == 1), (t, i)
            h.format(span="x")
    print("helpers: splitter keeps C.V./Mr., label normalization, timestamp, JSON repair, hints  [OK]")


def test_streamlit_ui():
    def app():
        sys.path[:0] = [os.environ["AIDA_TEST_HERE"], os.path.dirname(os.environ["AIDA_TEST_HERE"])]
        if aida._client is None:
            aida._client = FakeClient()
        aida.LOG_DIR = os.environ["AIDA_TEST_LOGS"]
        aida._ui()

    os.environ["AIDA_TEST_HERE"] = HERE
    os.environ["AIDA_TEST_LOGS"] = tempfile.mkdtemp()
    at = AppTest.from_function(app, default_timeout=30).run()
    assert not at.exception, at.exception
    at.text_area[0].set_value(TEXT).run()
    at.button[0].click().run()                        # Analyze
    assert not at.exception, at.exception
    assert any("Found 2 error(s)" in s.value for s in at.success), [s.value for s in at.success]
    at.button[1].click().run()                        # Start Chatbot
    assert not at.exception, at.exception
    assert at.chat_message, "chat should show the first prompt"
    at.chat_input[0].set_value("has").run()
    assert not at.exception, at.exception
    texts = [m.markdown[0].value for m in at.chat_message if m.markdown]
    assert any(t.startswith("✅ Good fix") for t in texts), texts
    assert any("Errors done: 1 / 2" in m.value for m in at.markdown), [m.value for m in at.markdown]
    logs = os.listdir(os.environ["AIDA_TEST_LOGS"])
    assert any(f.endswith(".jsonl") for f in logs) and any(f.endswith("_errors.csv") for f in logs), logs
    print("Streamlit UI: analyze -> start -> answer, progress counter and log files  [OK]")

    # A failing API call must not crash the app or lose the learner's state.
    class Boom:
        class messages:
            @staticmethod
            def create(**kw):
                raise RuntimeError("API down")
    saved = _a._client
    _a._client = Boom()
    at.chat_input[0].set_value("She has two cats.").run()
    assert not at.exception, at.exception
    assert any("something went wrong" in e.value for e in at.error), [e.value for e in at.error]
    _a._client = saved
    at.chat_input[0].set_value("She has two cats.").run()
    texts = [m.markdown[0].value for m in at.chat_message if m.markdown]
    assert texts[-1] == aida.ALL_DONE_MSG, texts[-3:]
    print("Streamlit UI: an API failure shows an error, keeps the state, and the retry works  [OK]")


if __name__ == "__main__":
    test_helpers()
    test_mediation_loop()
    test_streamlit_ui()
    print("All offline tests passed.")
