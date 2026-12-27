import base64
from starlette.websockets import WebSocketDisconnect
import threading
import time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from backend.app.main import create_app
from backend.app.live import Latest
from ml.signals import Signals


def test_roles_camera_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("CS_CAMERA_NORTH", "rtsp://private.example/local")
    monkeypatch.setenv("CS_OPERATOR_PASSWORD", "operator-test")
    monkeypatch.setenv("CS_VIEWER_PASSWORD", "viewer-test")
    with TestClient(create_app(tmp_path)) as c:
        assert c.get("/api/jobs").status_code == 401
        with pytest.raises(WebSocketDisconnect) as caught:
            with c.websocket_connect("/ws/jobs/unknown"):
                pass
        assert caught.value.code == 1008
        c.auth = ("viewer", "viewer-test")
        assert "private.example" not in c.get("/api/cameras").text
        assert c.post("/api/cameras", json={"camera": "NORTH"}).status_code == 403
        c.auth = ("operator", "operator-test")
        assert (
            c.post("/api/cameras", json={"camera": "rtsp://other"}).status_code == 422
        )
        j = c.post("/api/cameras", json={"camera": "NORTH"}).json()
        assert "private.example" not in str(j)
        assert c.post("/api/cameras", json={"camera": "NORTH"}).status_code == 409
        path = "/api/jobs/" + j["id"]
        with c.websocket_connect(
            "/ws/jobs/" + j["id"],
            headers={
                "authorization": "Basic "
                + base64.b64encode(b"operator:operator-test").decode()
            },
        ) as ws:
            assert ws.receive_json()["stream"] == "idle"
        assert c.delete(path).status_code == 200
        assert c.get(path).status_code == 404
        assert not c.app.state.store.jobs()


def test_bounded_capture_reconnect():
    stop = threading.Event()

    class Device:
        def __init__(self, online):
            self.online = online

        def isOpened(self):
            return self.online

        def read(self):
            time.sleep(0.005)
            return True, np.zeros((16, 32, 3), np.uint8)

        def release(self):
            pass

    devices = iter([Device(False), Device(True)])
    stream = Latest(0, 16, 10, stop, lambda _: next(devices))
    try:
        deadline = time.monotonic() + 4
        while stream.dropped < 3 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert stream.dropped >= 3
        _, frame, epoch = stream.take()
        assert frame.shape == (8, 16, 3) and epoch == 2
    finally:
        stream.release()
    assert not stream.thread.is_alive()


def test_crossings_are_not_track_births():
    f = Signals()

    def step(t, x, density=2):
        d = dict(track_id=7, confidence=0.8, box=[x, 0, x + 0.1, 0.8])
        return f.observe([d], [d] if x > 0.4 else [], density, t, 0.5)

    assert step(0, 0.1)["entered"] == 0
    r = step(1, 0.5)
    assert r["entered"] == 1 and 1 < r["estimated_count"] < 2
    assert step(2, 0.1)["exited"] == 1
    r = step(7, 0.6, None)
    assert r["entered"] == 0 and r["estimated_count"] == 1


def test_tracking_metrics_identity():
    pytest.importorskip("trackeval")
    from training.tracking import evaluate

    boxes = [[1, 3, 0, 0, 10, 10], [2, 3, 1, 0, 10, 10]]
    r = evaluate(boxes, boxes, 2)
    assert r["HOTA"] == r["IDF1"] == 1 and r["IDSW"] == 0
    assert evaluate(boxes, [boxes[0], [2, 4, 1, 0, 10, 10]], 2)["IDSW"] == 1


def test_forecast_pipeline_fixture(tmp_path):
    import json
    from ml.forecast import CountForecaster
    from training.event_forecast import evaluate, windows

    events = []
    for i, split in enumerate(["train", "val", "test"]):
        history = tmp_path / (split + ".json")
        series = [
            dict(
                timestamp=t,
                zones=[dict(id="z", runtime_vector=[float(t + i)] + [0.0] * 13)],
            )
            for t in range(25)
        ]
        history.write_text(json.dumps(series))
        events.append(
            dict(
                split=split,
                history=str(history),
                event=split,
                recording=split,
                zone="z",
                labels=[dict(timestamp=t, count=t + i) for t in range(18, 25)],
            )
        )
    evaluate(events, tmp_path, epochs=2)
    f = CountForecaster(tmp_path / "multivariate_3s.pt")
    for t in range(9):
        f.update(t, t, [t] + [0.0] * 13)
    assert f.predict()["count"] is not None
    events[2]["recording"] = "train"
    with pytest.raises(ValueError, match="crosses splits"):
        windows(events, 3)


def test_backup(tmp_path):
    from backend.app.store import Store
    from scripts.maintain import maintain

    root = tmp_path
    store = Store(root / "crowdshield.sqlite3")
    store.save_job(
        dict(id="job", status="completed", created_at="2020-01-01T00:00:00+00:00")
    )
    store.close()
    saved = maintain(root, 1, True)
    assert len(Store(saved).jobs()) == 1
    assert Store(root / "crowdshield.sqlite3").jobs() == []


def test_two_camera_workers(monkeypatch, tmp_path):
    import backend.app.worker as w
    import backend.app.live as live

    class Device:
        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((64, 96, 3), dtype=np.uint8)

        def release(self):
            pass

    class Detector:
        device = "test"

        def __init__(self, path):
            pass

        def detect(self, frame):
            return []

    monkeypatch.setattr(
        w, "Latest", lambda *a: live.Latest(*a, opener=lambda _: Device())
    )
    monkeypatch.setattr(w, "PersonDetector", Detector)
    monkeypatch.setattr(w, "detector_path", lambda root: root / "README.md")
    monkeypatch.setattr(
        w, "density_checkpoint", lambda root: (tmp_path / "missing.pt", True)
    )
    for name in ["A", "B"]:
        monkeypatch.setenv("CS_CAMERA_" + name, "0")
    with TestClient(create_app(tmp_path)) as c:
        jobs = []
        for name in ["A", "B"]:
            j = c.post("/api/cameras", json={"camera": name}).json()
            url = "/api/jobs/" + j["id"]
            jobs.append(url)
            res = c.post(
                url + "/start",
                json={
                    "zones": [
                        dict(
                            id="test",
                            name="Zone",
                            polygon=[[0, 0], [1, 0], [1, 1], [0, 1]],
                        )
                    ]
                },
            )
            assert res.status_code == 200
        deadline = time.monotonic() + 10
        for url in jobs:
            while not c.get(url).json()["latest"] and time.monotonic() < deadline:
                time.sleep(0.05)
            result = c.get(url).json()
            assert (
                result["stream"] == "online"
                and result["latest"]["density_status"] == "unavailable"
            )
            assert c.delete(url).status_code == 409
            assert c.post(url + "/stop").status_code == 200


def test_ties_dates_and_thresholds():
    from training.evaluate_risk import compute_pr_auc
    from ml.risk import assess
    from backend.app.main import Zone

    assert compute_pr_auc([1, 0], [0.5, 0.5]) == 0.5
    assert compute_pr_auc([0, 1], [0.5, 0.5]) == 0.5
    assert assess(5, 10, {}, {}, thresholds=(20, 30, 50))["tier"] == "High"
    with pytest.raises(ValueError):
        Zone(
            id="z",
            name="zone",
            polygon=[(0, 0), (1, 0), (1, 1)],
            thresholds=(60, 50, 80),
        )


def test_advisory_review_cannot_delete_warning(tmp_path):
    import time
    from backend.app.store import Store

    db = Store(tmp_path / "history.sqlite3")
    db.add_alert(dict(id="a", job_id="j", captured_unix=time.time(), tier="High"))
    db.acknowledge("a")
    delay = db.received("a")
    db.add_alert_verification(
        dict(
            id="a", job_id="j", verification=dict(status="rejected", advisory_only=True)
        )
    )
    alert = db.alert("a")
    assert alert["acknowledged"] and alert["tier"] == "High"
    assert delay == db.received("a")
    db.close()
