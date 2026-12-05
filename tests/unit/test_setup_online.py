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


def test_a_finished_job_is_replaced_when_setup_is_needed_again(monkeypatch):
    # After an update, the server may need setup again while its last job, still in memory, is
    # already done. Reusing it made the page reload forever without retraining.
    monkeypatch.setattr(setup_online, "STEPS", [("Training", lambda: None)])
    monkeypatch.setattr(setup_online, "_JOB", None)
    first = setup_online.current_job()
    first.start()
    _wait(first)
    assert first.done
    second = setup_online.current_job()
    assert second is not first and not second.done


def test_a_running_job_is_shared_by_every_visitor(monkeypatch):
    import threading

    hold = threading.Event()
    monkeypatch.setattr(setup_online, "STEPS", [("Training", hold.wait)])
    monkeypatch.setattr(setup_online, "_JOB", None)
    job = setup_online.current_job()
    job.start()
    try:
        assert setup_online.current_job() is job
    finally:
        hold.set()
        _wait(job)
