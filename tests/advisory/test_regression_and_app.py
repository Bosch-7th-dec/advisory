"""Test 8: Existing Analysis Agent, narrator, CLI, and Streamlit UI regression tests."""
from pathlib import Path
import warnings

from streamlit.testing.v1 import AppTest

from log_agent_app import cli, engine, narrator

from .conftest import DEMO_DIR, ROOT


def test_existing_engine_all_four_demo_files_and_605_line_boundary():
    for fname in (
        "bgl_2k_sample.log",
        "hdfs_2k_sample.log",
        "openstack_2k_sample.log",
        "openssh_2k_sample.log",
    ):
        txt = (DEMO_DIR / fname).read_text(encoding="utf-8")
        res = engine.analyse(txt)
        assert res["info"]["lines"] == 2000
        assert len(res["timeline"]) > 0

    # Regression check for 600-619 line ECDF boundary (no NaN, no ZeroDivisionError)
    bgl_lines = (DEMO_DIR / "bgl_2k_sample.log").read_text(encoding="utf-8").splitlines()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        short_res = engine.analyse("\n".join(bgl_lines[:605]))
    assert short_res["info"]["lines"] == 605
    assert all(pt["score"] == pt["score"] for pt in short_res["timeline"])
    assert not any("divide" in str(w.message).lower() for w in caught)


def test_narrator_and_cli_backward_compatibility():
    res = engine.analyse((DEMO_DIR / "bgl_2k_sample.log").read_text(encoding="utf-8"))
    # Narrator fallback still works without Ollama
    ans = narrator.ask(res, "Why was A1 flagged?", model="nonexistent-model", timeout=1)
    assert ans["source"] == "template"
    assert "A1" in ans["ids"]
    # CLI command handler still works
    assert cli.handle("list", res, "bgl_2k_sample.log", None) is True
    assert cli.handle("show 1", res, "bgl_2k_sample.log", None) is True
    assert cli.handle("quit", res, "bgl_2k_sample.log", None) is False


def test_streamlit_app_smoke_and_bgl_sample():
    app_path = str(ROOT / "log_agent_app" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=60)
    at.run()
    assert not at.exception

    # Select BGL sample in sidebar
    sample_box = next(s for s in at.sidebar.selectbox if "sample" in s.label)
    sample_box.select("BGL supercomputer (has labelled, known failures)").run()
    assert not at.exception
    assert any("Incident Overview" in s.value for s in at.subheader)
    assert any("Correlation Insights" in s.value for s in at.subheader)
    assert any("Predictive Insights" in s.value for s in at.subheader)
    assert any("Advisory Chat" in s.value for s in at.subheader)

    # Trigger quick Advisory Chat button without Ollama running
    btn = next(b for b in at.button if "What happened in this incident?" in b.label)
    btn.click().run()
    assert not at.exception
    assert len(at.chat_message) >= 2

    # Switch to OpenSSH sample (generic format fallback) and ensure chat history isolates
    sample_box = next(s for s in at.sidebar.selectbox if "sample" in s.label)
    sample_box.select("OpenSSH (unknown format: generic model)").run()
    assert not at.exception
    assert any("Incident Overview" in s.value for s in at.subheader)
    assert len(at.chat_message) == 0
