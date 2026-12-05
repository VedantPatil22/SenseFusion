"""One command for judges: fetch the data, build features, train, then start the site."""

import sys

from sensefusion import prepare


def _record(monkeypatch, models_present):
    calls = []
    monkeypatch.setattr(prepare.get_data, "fetch", lambda: calls.append("fetch") or [])
    monkeypatch.setattr(prepare, "models_ready", lambda: models_present)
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


def test_models_that_fail_the_integrity_check_count_as_not_ready(tmp_path, monkeypatch):
    # A host can reset the committed manifest while keeping its own retrained model files; those
    # must be retrained, not reported as an error to visitors.
    from sensefusion import artifacts

    files = [tmp_path / "a.joblib", tmp_path / "b.joblib"]
    for f in files:
        artifacts.save_artifact({"n": f.name}, f)
    monkeypatch.setattr(prepare, "MODEL_FILES", tuple(files))
    assert prepare.models_ready()
    files[0].write_bytes(files[0].read_bytes() + b"x")
    assert not prepare.models_ready()
    files[1].unlink()
    assert not prepare.models_ready()
