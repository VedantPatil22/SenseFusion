"""One command for judges: fetch the data, build features, train, then start the site."""

import sys

from sensefusion import prepare


def _record(monkeypatch, models_present):
    calls = []
    monkeypatch.setattr(prepare.get_data, "fetch", lambda: calls.append("fetch") or [])
    monkeypatch.setattr(prepare, "_models_present", lambda: models_present)
    monkeypatch.setattr(prepare, "_run", lambda *args: calls.append(args))
    return calls


def test_trains_when_models_are_missing(monkeypatch):
    calls = _record(monkeypatch, models_present=False)
    assert prepare.main([]) == 0
    assert calls == [
        "fetch",
        (sys.executable, "-m", "sensefusion.dataset"),
        (sys.executable, "-m", "sensefusion.train"),
    ]


def test_skips_training_when_models_exist(monkeypatch):
    calls = _record(monkeypatch, models_present=True)
    prepare.main([])
    assert (sys.executable, "-m", "sensefusion.train") not in calls


def test_run_flag_starts_the_site_with_extra_streamlit_options(monkeypatch):
    calls = _record(monkeypatch, models_present=True)
    prepare.main(["--run", "--server.port", "7860"])
    assert calls[-1] == (
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port",
        "7860",
    )
