import os
from pathlib import Path


def _default_device():
    explicit = os.getenv("CROWDSHIELD_DEVICE")
    if explicit:
        return explicit
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class PersonDetector:
    def __init__(self, weights, confidence=0.25, device=None, imgsz=None):
        if not Path(weights).exists():
            raise FileNotFoundError(
                "YOLOv8 weights missing. Run: python scripts/setup_models.py"
            )
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.device = device or _default_device()
        self.imgsz = int(imgsz or os.getenv("CROWDSHIELD_YOLO_IMGSZ", "640"))

    def detect(self, frame, tracking=True):
        options = dict(
            classes=[0],
            conf=self.confidence,
            imgsz=self.imgsz,
            verbose=False,
            device=self.device,
        )
        # Ultralytics may increase PyTorch CPU threads on first predictor setup.
        # Keep the worker's thread budget for density and subsequent frames.
        import torch

        threads = torch.get_num_threads() if self.device == "cpu" else None
        try:
            if tracking:
                result = self.model.track(
                    frame, persist=True, tracker="bytetrack.yaml", **options
                )[0]
            else:
                result = self.model.predict(frame, **options)[0]
        finally:
            if threads is not None and torch.get_num_threads() != threads:
                torch.set_num_threads(threads)
        items = []
        if result.boxes is not None:
            boxes = result.boxes.xyxyn.cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            ids = (
                result.boxes.id.cpu().tolist()
                if result.boxes.id is not None
                else [None] * len(boxes)
            )
            for box, confidence, track_id in zip(boxes, confidences, ids):
                items.append(
                    {
                        "box": [round(float(v), 5) for v in box],
                        "confidence": round(float(confidence), 3),
                        "track_id": int(track_id) if track_id is not None else None,
                    }
                )
        return items


def detector_path(root):
    custom = root / "models/detector.pt"
    return custom if custom.is_file() else root / "models/yolov8n.pt"
