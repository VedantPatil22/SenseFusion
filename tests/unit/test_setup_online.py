"""On a fresh server the site prepares itself once, in the background, and says what it is doing."""

import time

from sensefusion import setup_online


def _wait(job, timeout=5.0):
    end = time.time() + timeout
    while job.running and time.time() < end:
        time.sleep(0.01)


def test_runs_the_steps_in_order_and_finishes():
    order = []
    steps = [("Downloading", lambda: order.append("a")), ("Training", lambda: order.append("b"))]
    job = setup_online.SetupJob(steps)
    job.start()
    _wait(job)
    assert order == ["a", "b"]
    assert job.done and job.error is None and job.step == "Done"


def test_a_failing_step_stops_the_job_and_keeps_the_reason():
    def boom():
        raise OSError("server unreachable")

    job = setup_online.SetupJob([("Downloading", boom), ("Training", lambda: None)])
    job.start()
    _wait(job)
    assert not job.done
    assert "server unreachable" in job.error
    assert job.step == "Downloading"


def test_starting_twice_runs_the_steps_once():
    calls = []
    job = setup_online.SetupJob([("Downloading", lambda: calls.append(1))])
    job.start()
    job.start()
    _wait(job)
    assert calls == [1]


def test_setup_is_needed_when_models_fail_their_check(monkeypatch):
    monkeypatch.setattr(setup_online.prepare, "models_ready", lambda: False)
    assert setup_online.needed()
    monkeypatch.setattr(setup_online.prepare, "models_ready", lambda: True)
    assert not setup_online.needed()
