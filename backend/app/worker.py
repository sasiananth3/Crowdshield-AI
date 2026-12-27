"""Bounded video and live camera worker. CPU inference stays off the HTTP event loop."""

import copy
from backend.app.live import Latest, sources
from ml.signals import Signals, runtime_features
from functools import lru_cache

import logging
import os
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from backend.app.density_config import density_checkpoint
from ml.alert_verifier import OpenClawAlertVerifier, infer_alert_type
from ml.density import DensityEstimator
from ml.detection import PersonDetector, detector_path
from ml.features import zone_inputs
from ml.forecast import create_forecaster
from ml.kinematics import MotionAnalyzer
from ml.pose import PoseAnalyzer
from ml.risk import AlertDebouncer, assess, load_adaptive_weights

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def shared_density(path, mtime, device):
    from ml.phase4_estimator import Phase4DensityEstimator

    return Phase4DensityEstimator(path, device=device)


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def within(point, polygon):
    return cv2.pointPolygonTest(np.array(polygon, dtype=np.float32), point, False) >= 0


class Manager:
    def __init__(self, root, runtime, store):
        self.root, self.runtime, self.store = Path(root), Path(runtime), store
        self.alert_verifier = OpenClawAlertVerifier(
            project_root=self.root,
            runtime_root=self.runtime,
        )
        self.lock = threading.RLock()
        self.jobs = {job["id"]: job for job in store.jobs()}
        self.threads = {}
        self.stops = {}
        for job in self.jobs.values():
            if job["status"] in {"processing", "stopping"}:
                job["status"] = "interrupted"
                job["error"] = "Server restarted; create a new analysis to resume"
                self.store.save_job(job)

    def create(self, path, name):
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            width, height = cap.get(3), cap.get(4)
            if (
                not cap.isOpened()
                or not np.isfinite(fps)
                or fps <= 0
                or not np.isfinite(frames)
                or frames <= 0
            ):
                raise ValueError("Unsupported, corrupt, or empty video")
            if frames / fps > 3600 or width * height > 3840 * 2160:
                raise ValueError("Use a video under 60 minutes and no larger than 4K")
            ok, frame = cap.read()
            if not ok:
                raise ValueError("Cannot decode the first video frame")
        finally:
            cap.release()
        job_id = uuid.uuid4().hex
        folder = self.runtime / "jobs" / job_id
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "frame.jpg"), frame)
        job = {
            "id": job_id,
            "name": name,
            "path": str(path),
            "status": "ready",
            "created_at": utcnow(),
            "duration_seconds": round(frames / fps, 2),
            "source_fps": fps,
            "width": int(width),
            "height": int(height),
            "progress": 0,
            "processed_samples": 0,
            "latest": None,
            "error": None,
            "zones": [],
        }
        with self.lock:
            self.jobs[job_id] = job
        self.store.save_job(job)
        return self.public(job)

    def camera(self, key, width):
        with self.lock:
            if key not in sources():
                raise ValueError("Unknown camera")
            if any(
                j.get("camera") == key
                and j["status"] in {"ready", "processing", "stopping"}
                for j in self.jobs.values()
            ):
                raise ValueError("Camera already registered")
            uid = uuid.uuid4().hex
            (self.runtime / "jobs" / uid).mkdir(parents=True)
            job = dict(
                id=uid,
                camera=key,
                name=key,
                status="ready",
                created_at=utcnow(),
                width=width,
                height=0,
                duration_seconds=0,
                source_fps=0,
                progress=0,
                processed_samples=0,
                latest=None,
                error=None,
                zones=[],
                stream="idle",
            )
            self.store.save_job(job)
            self.jobs[uid] = job
            return self.public(job)

    def public(self, job):
        return {k: copy.deepcopy(v) for k, v in job.items() if k != "path"}

    def get(self, job_id):
        with self.lock:
            return self.public(self.jobs[job_id]) if job_id in self.jobs else None

    def frame_bytes(self, job_id, heatmap=False):
        """Read a published frame without racing the Windows file replacement."""
        name = "heatmap.jpg" if heatmap else "frame.jpg"
        path = self.runtime / "jobs" / job_id / name
        with self.lock:
            return path.read_bytes() if path.is_file() else None

    def _publish_image(self, folder, name, image):
        """Encode and atomically publish an image, retrying transient file locks."""
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / name
        temporary = folder / f"{target.stem}-next{target.suffix}"
        if not cv2.imwrite(str(temporary), image):
            raise RuntimeError(f"Could not encode {name}")
        for attempt in range(7):
            try:
                # API frame reads use the same lock. The retry also covers short
                # locks held by antivirus scanners and filesystem indexers.
                with self.lock:
                    temporary.replace(target)
                return
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(min(0.01 * (2**attempt), 0.2))

    def _alert_frame_path(self, alert):
        """Resolve an internally named alert image without accepting path fragments."""
        job_id = str(alert.get("job_id") or "")
        alert_id = str(alert.get("id") or "")
        safe_id = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
        if not safe_id.fullmatch(job_id) or not safe_id.fullmatch(alert_id):
            return None
        path = (self.runtime / "jobs" / job_id / "alerts" / f"{alert_id}.jpg").resolve()
        try:
            path.relative_to(self.runtime.resolve())
        except ValueError:
            return None
        return path

    def alert_frame_bytes(self, alert):
        path = self._alert_frame_path(alert)
        if path is None or not path.is_file():
            return None
        with self.lock:
            return path.read_bytes()

    @staticmethod
    def _render_alert_frame(frame, detections, zone, alert):
        """Create the durable evidence image shown in alert history."""
        image = frame.copy()
        height, width = image.shape[:2]
        points = (np.array(zone["polygon"]) * np.array([width, height])).astype(
            np.int32
        )
        cv2.polylines(image, [points], True, (0, 215, 255), 3)
        for item in detections:
            x1, y1, x2, y2 = (
                np.array(item["box"]) * np.array([width, height, width, height])
            ).astype(int)
            cv2.rectangle(image, (x1, y1), (x2, y2), (94, 210, 72), 2)
        label = f"{alert['tier']}: {alert['alert_type']}"
        cv2.rectangle(image, (0, 0), (width, min(38, height)), (20, 32, 50), -1)
        cv2.putText(
            image,
            label[:80],
            (10, min(25, height - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return image

    def _save_alert_frame(self, alert, frame, detections, zone):
        path = self._alert_frame_path(alert)
        if path is None:
            return False
        image = self._render_alert_frame(frame, detections, zone, alert)
        self._publish_image(path.parent, path.name, image)
        return True

    def start(
        self,
        job_id,
        zones,
        enable_pose,
        sample_fps,
        forecast_mode="persistence",
        verify_alerts=False,
    ):
        with self.lock:
            if sum(
                j["status"] in {"processing", "stopping"} for j in self.jobs.values()
            ) >= int(os.getenv("CS_WORKERS", "2")):
                raise ValueError("Worker limit reached")
            job = self.jobs[job_id]
            if job["status"] != "ready":
                raise ValueError(
                    "This analysis has already run; upload again to use different settings"
                )
            if not (detector_path(self.root)).exists():
                raise ValueError(
                    "YOLOv8 weights missing. Run python scripts/setup_models.py"
                )
            if (
                forecast_mode == "lstm"
                and not (
                    Path(
                        os.getenv(
                            "CROWDSHIELD_FORECAST", self.root / "models/forecast.pt"
                        )
                    )
                ).exists()
            ):
                raise ValueError("LSTM checkpoint missing; train or install it first")
            if verify_alerts and not self.alert_verifier.available:
                raise ValueError(
                    "OpenClaw CLI was not found. Install and configure OpenClaw before enabling alert verification."
                )
            if verify_alerts and not self.alert_verifier.configured:
                raise ValueError(
                    "OpenClaw authentication is not verified. Run python scripts/configure_openclaw.py first."
                )
            job.update(
                status="processing",
                zones=zones,
                enable_pose=enable_pose,
                sample_fps=sample_fps,
                forecast_mode=forecast_mode,
                verify_alerts=verify_alerts,
            )
            self.stops[job_id] = threading.Event()
            self.store.save_job(job)
            thread = threading.Thread(target=self._run, args=(job_id,), daemon=True)
            self.threads[job_id] = thread
            thread.start()
        return self.get(job_id)

    def stop(self, job_id):
        with self.lock:
            job = self.jobs[job_id]
            if job["status"] == "processing":
                job["status"] = "stopping"
                self.stops[job_id].set()
                self.store.save_job(job)
        return self.get(job_id)

    def _run(self, job_id):
        import torch

        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        job = self.jobs[job_id]
        logger.info(
            "analysis_started job_id=%s name=%s sample_fps=%s zones=%s",
            job_id,
            job.get("name"),
            job.get("sample_fps"),
            len(job.get("zones", [])),
        )
        cap = None
        pose = None
        try:
            detector = PersonDetector(detector_path(self.root))
            job["device"] = str(detector.device)
            checkpoint, use_phase4 = density_checkpoint(self.root)
            if use_phase4:
                density = (
                    shared_density(
                        checkpoint,
                        checkpoint.stat().st_mtime_ns,
                        os.getenv("CROWDSHIELD_DEVICE"),
                    )
                    if checkpoint.is_file()
                    else None
                )
            else:
                density = DensityEstimator(
                    checkpoint,
                    os.getenv("CROWDSHIELD_HEADS"),
                    blend=os.getenv("CROWDSHIELD_BLEND") == "1",
                )
            weights_path = os.getenv("CROWDSHIELD_RISK_WEIGHTS")
            adaptive_weights = (
                load_adaptive_weights(weights_path) if weights_path else None
            )
            pose = (
                PoseAnalyzer(self.root / "models/pose_landmarker_lite.task")
                if job["enable_pose"]
                else None
            )
            motion = MotionAnalyzer()
            forecasters = {
                z["id"]: create_forecaster(
                    job["forecast_mode"],
                    Path(
                        os.getenv(
                            "CROWDSHIELD_FORECAST", self.root / "models/forecast.pt"
                        )
                    ),
                )
                for z in job["zones"]
            }
            debouncer = AlertDebouncer()
            live = job.get("camera")
            job["density_model"] = checkpoint.name if density else "unavailable"
            cap = (
                Latest(
                    sources()[live], job["width"], job["sample_fps"], self.stops[job_id]
                )
                if live
                else cv2.VideoCapture(job["path"])
            )
            generation = None
            signals = {}
            origin = None
            fps = job["source_fps"]
            stride = max(1, round(fps / job["sample_fps"]))
            frame_id = 0
            started = time.perf_counter()
            folder = self.runtime / "jobs" / job_id
            previous_hist = None
            recent_frames = deque(maxlen=3)
            while not self.stops[job_id].is_set():
                reset = False
                if live:
                    item = cap.take()
                    with self.lock:
                        job.update(stream=cap.state, dropped=cap.dropped)
                    if item is None:
                        continue
                    captured, frame, epoch = item
                    reset = generation is not None and epoch != generation
                    generation = epoch
                    if origin is None:
                        origin = captured
                    timestamp = captured - origin
                else:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    current_id = frame_id
                    frame_id += 1
                    if current_id % stride:
                        continue
                    timestamp = current_id / fps
                    captured = time.monotonic()
                sample_started = time.perf_counter()
                # A cut invalidates image-space trajectories and temporal history.
                hist = cv2.calcHist([frame], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3)
                cv2.normalize(hist, hist)
                scene_cut = reset or (
                    previous_hist is not None
                    and cv2.compareHist(previous_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                    > 0.55
                )
                if scene_cut:
                    if pose:
                        pose.histories.clear()
                    detector = PersonDetector(detector_path(self.root))
                    motion = MotionAnalyzer()
                    forecasters = {
                        z["id"]: create_forecaster(
                            job["forecast_mode"],
                            Path(
                                os.getenv(
                                    "CROWDSHIELD_FORECAST",
                                    self.root / "models/forecast.pt",
                                )
                            ),
                        )
                        for z in job["zones"]
                    }
                    debouncer = AlertDebouncer()
                    recent_frames.clear()
                    signals.clear()
                previous_hist = hist
                recent_frames.append((timestamp, frame.copy()))
                detections = detector.detect(frame)
                global_motion = motion.update(detections, timestamp)
                try:
                    estimated = density.predict(frame) if density else None
                except (RuntimeError, ValueError):
                    logger.exception("density_unavailable job_id=%s", job_id)
                    estimated = None
                    density = None
                    job["density_model"] = "unavailable"
                body = (
                    pose.analyze(frame, detections, timestamp)
                    if pose
                    else {"status": "disabled", "poses": []}
                )
                zone_results = []
                for zone in job["zones"]:
                    selected = [
                        d
                        for d in detections
                        if within(
                            ((d["box"][0] + d["box"][2]) / 2, d["box"][3]),
                            zone["polygon"],
                        )
                    ]
                    count = len(selected)
                    # Per-zone trajectories are assessed independently.
                    zone_motion_engine = getattr(motion, "zone_engines", None)
                    if zone_motion_engine is None:
                        motion.zone_engines = {}
                    zone_motion = motion.zone_engines.setdefault(
                        zone["id"], MotionAnalyzer()
                    ).update(selected, timestamp)
                    density_count, pose_score, features = zone_inputs(
                        selected, zone_motion, body["poses"], estimated, zone["polygon"]
                    )
                    signals.setdefault(zone["id"], Signals())
                    prior = zone.get("density_prior")
                    if prior is None:
                        prior = 0.5 if os.getenv("CROWDSHIELD_FUSION") == "1" else 0
                    flow = signals[zone["id"]].observe(
                        detections,
                        selected,
                        max(0, density_count + zone.get("density_offset", 0))
                        if density_count is not None
                        else None,
                        timestamp,
                        prior,
                    )
                    combined = flow["estimated_count"]
                    features[0] = combined
                    runtime_vector = runtime_features(
                        features, flow, zone_motion, density_count
                    )
                    predictor = forecasters[zone["id"]]
                    predictor.update(
                        timestamp,
                        combined,
                        runtime_vector
                        if predictor.input_size == len(runtime_vector)
                        else features,
                    )
                    forecast = forecasters[zone["id"]].predict()
                    fusion = flow["density_weight"] > 0
                    risk = assess(
                        combined,
                        zone["capacity"],
                        zone_motion,
                        forecast,
                        combined if fusion else None,
                        pose_score if fusion else None,
                        weights=adaptive_weights if fusion else None,
                        thresholds=zone.get("thresholds"),
                    )
                    if zone.get("persistence_s") is not None:
                        risk["alert_persistence_seconds"] = zone["persistence_s"]
                    entry = {
                        "signals": flow,
                        "runtime_vector": runtime_vector,
                        "density_count": density_count,
                        "pose_score": pose_score,
                        "fusion": fusion,
                        "id": zone["id"],
                        "name": zone["name"],
                        "count": count,
                        "capacity": zone["capacity"],
                        "people_per_m2": round(count / zone["area_m2"], 3)
                        if zone.get("area_m2")
                        else None,
                        "motion": zone_motion,
                        "forecast": forecast,
                        "risk": risk,
                    }
                    zone_results.append(entry)
                    if debouncer.update(zone["id"], timestamp, risk):
                        alert_id = uuid.uuid4().hex
                        evidence = {
                            **entry,
                            "risk": risk,
                            "frame_timestamps": [
                                round(frame_timestamp, 3)
                                for frame_timestamp, _ in recent_frames
                            ],
                        }
                        alert_type = infer_alert_type(evidence)
                        verification = {
                            "reviewer": "rule_engine",
                            "status": "not_requested",
                            "decision": "not_requested",
                            "display_alert": True,
                            "alert_type": alert_type,
                            "confidence": None,
                            "summary": "OpenClaw verification was not enabled for this analysis.",
                            "provider": None,
                            "model": None,
                            "latency_ms": 0,
                        }
                        alert = dict(
                            captured_unix=time.time() - (time.monotonic() - captured),
                            id=alert_id,
                            job_id=job_id,
                            camera=live,
                            zone_id=zone["id"],
                            zone=zone["name"],
                            created_at=utcnow(),
                            video_timestamp=round(timestamp, 2),
                            alert_type=alert_type,
                            verification=(
                                {
                                    **verification,
                                    "status": "pending",
                                    "summary": "Advisory review requested",
                                }
                                if job.get("verify_alerts")
                                else verification.copy()
                            ),
                            **risk,
                        )
                        try:
                            alert["frame_available"] = self._save_alert_frame(
                                alert, frame, selected, zone
                            )
                        except Exception:
                            alert["frame_available"] = False
                            logger.warning("snapshot_failed job_id=%s", job_id)
                        alert["capture_to_store_start_ms"] = round(
                            1000 * (time.monotonic() - captured), 2
                        )
                        self.store.add_alert(alert)
                        logger.info(
                            "warning_saved job_id=%s alert_id=%s", job_id, alert_id
                        )
                        if job.get("verify_alerts"):
                            evidence_paths = []
                            try:
                                for index, (_, evidence_frame) in enumerate(
                                    recent_frames
                                ):
                                    marked = evidence_frame.copy()
                                    frame_height, frame_width = marked.shape[:2]
                                    zone_points = (
                                        np.array(zone["polygon"])
                                        * np.array([frame_width, frame_height])
                                    ).astype(np.int32)
                                    cv2.polylines(
                                        marked,
                                        [zone_points],
                                        True,
                                        (0, 215, 255),
                                        3,
                                    )
                                    evidence_path = (
                                        folder
                                        / f".openclaw-review-{alert_id}-{index}.jpg"
                                    )
                                    if cv2.imwrite(str(evidence_path), marked):
                                        evidence_paths.append(evidence_path)
                                verification = self.alert_verifier.verify(
                                    evidence, evidence_paths
                                )

                            except Exception:
                                verification.update(
                                    status="unavailable",
                                    summary="Review failed. Warning retained.",
                                )
                            finally:
                                for evidence_path in evidence_paths:
                                    evidence_path.unlink(missing_ok=True)
                            verification["advisory_only"] = True
                            verification["display_alert"] = True
                            self.store.add_alert_verification(
                                {
                                    "id": alert_id,
                                    "job_id": job_id,
                                    "zone": zone["name"],
                                    "created_at": alert["created_at"],
                                    "video_timestamp": alert["video_timestamp"],
                                    "candidate_tier": risk["tier"],
                                    "candidate_reasons": risk.get("reasons", []),
                                    "verification": verification,
                                }
                            )
                # Do not sum detector and density estimates: they count the same people.
                sample = {
                    "timestamp": round(timestamp, 3),
                    "detected_people": len(detections),
                    "detections": detections,
                    "density_estimate": round(estimated["count"], 1)
                    if estimated
                    else None,
                    "density_status": estimated["status"]
                    if estimated
                    else "unavailable",
                    "motion": global_motion,
                    "pose": body,
                    "zones": zone_results,
                    "scene_cut": bool(scene_cut),
                    "inference_ms": round(
                        (time.perf_counter() - sample_started) * 1000, 1
                    ),
                }
                h, w = frame.shape[:2]
                for zone in job["zones"]:
                    points = (np.array(zone["polygon"]) * np.array([w, h])).astype(
                        np.int32
                    )
                    cv2.polylines(frame, [points], True, (255, 195, 70), 1)
                for item in detections:
                    x1, y1, x2, y2 = (
                        np.array(item["box"]) * np.array([w, h, w, h])
                    ).astype(int)
                    trail = motion.tracks.get(item["track_id"], [])
                    if len(trail) > 1:
                        line = np.array(
                            [entry[1] * [w, h] for entry in trail], dtype=np.int32
                        )
                        cv2.polylines(frame, [line], False, (255, 180, 30), 1)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (94, 210, 72), 1)
                    cv2.putText(
                        frame,
                        f"#{item['track_id'] or '-'}",
                        (x1, max(10, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (94, 210, 72),
                        1,
                    )
                # Body-only pose overlay; no face landmarks or identity features.
                connections = [
                    (11, 12),
                    (11, 13),
                    (13, 15),
                    (12, 14),
                    (14, 16),
                    (11, 23),
                    (12, 24),
                    (23, 24),
                    (23, 25),
                    (25, 27),
                    (24, 26),
                    (26, 28),
                ]
                for skeleton in body.get("poses", []):
                    joints = {
                        p["id"]: (int(p["x"] * w), int(p["y"] * h))
                        for p in skeleton["joints"]
                    }
                    for a, b in connections:
                        if a in joints and b in joints:
                            cv2.line(frame, joints[a], joints[b], (255, 205, 40), 1)
                self._publish_image(folder, "frame.jpg", frame)
                if estimated:
                    density_map = estimated["map"]
                    normalized = (
                        density_map / max(1e-8, float(density_map.max())) * 255
                    ).astype(np.uint8)
                    heat = cv2.applyColorMap(
                        cv2.resize(normalized, (w, h)), cv2.COLORMAP_TURBO
                    )
                    self._publish_image(
                        folder,
                        "heatmap.jpg",
                        cv2.addWeighted(frame, 0.45, heat, 0.55, 0),
                    )
                self.store.sample(job_id, sample)
                with self.lock:
                    job.update(
                        latest=sample,
                        processed_samples=job["processed_samples"] + 1,
                        progress=0
                        if live
                        else min(99.9, 100 * timestamp / job["duration_seconds"]),
                        processing_fps=round(
                            (job["processed_samples"] + 1)
                            / (time.perf_counter() - started),
                            2,
                        ),
                    )
                    self.store.save_job(job)
            with self.lock:
                job["status"] = (
                    "stopped" if self.stops[job_id].is_set() else "completed"
                )
                if job["status"] == "completed":
                    job["progress"] = 100
        except Exception as exc:
            logger.exception("analysis_failed job_id=%s", job_id)
            with self.lock:
                job.update(status="failed", error=str(exc))
        finally:
            if cap is not None:
                cap.release()
            if pose is not None:
                pose.close()
            if job.get("camera"):
                job["stream"] = "offline"
            self.store.save_job(job)

    def shutdown(self):
        for event in self.stops.values():
            event.set()
        for thread in self.threads.values():
            thread.join(timeout=30)
