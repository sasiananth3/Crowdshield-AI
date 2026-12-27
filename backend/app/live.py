"""Only the server operator configures source addresses. Never persist credentials."""

import os
import re
import threading
import time
import cv2


def sources():
    return {
        k.removeprefix("CS_CAMERA_"): int(v) if v.isdecimal() else v
        for k, v in os.environ.items()
        if re.fullmatch(r"CS_CAMERA_[A-Z0-9_]{1,40}", k)
        and (v.isdecimal() or v.startswith(("rtsp://", "rtsps://")))
    }


def open_source(source):
    if isinstance(source, int):
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(
        source,
        cv2.CAP_FFMPEG,
        [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000],
    )


class Latest:
    """One replaceable frame per camera. The capture thread owns the handle."""

    def __init__(self, source, width, fps, stop, opener=open_source):
        self.source, self.width, self.period, self.stop = source, width, 1 / fps, stop
        self.opener = opener
        self.lock = threading.Condition()
        self.slot = None
        self.state = "connecting"
        self.dropped = self.generation = 0
        self.next = 0
        self.thread = threading.Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        delay = 0.5
        while not self.stop.is_set():
            cap = None
            try:
                cap = self.opener(self.source)
                self.generation += 1
                while not self.stop.is_set() and cap.isOpened():
                    ok, image = cap.read()
                    if not ok:
                        break
                    now = time.monotonic()
                    h, w = image.shape[:2]
                    if w > self.width:
                        image = cv2.resize(
                            image,
                            (self.width, max(1, round(h * self.width / w))),
                            interpolation=cv2.INTER_AREA,
                        )
                    with self.lock:
                        self.dropped += int(self.slot is not None)
                        self.slot = (now, image, self.generation)
                        self.state = "online"
                        delay = 0.5
                        self.lock.notify()
            except (cv2.error, OSError, ValueError):
                pass
            finally:
                if cap is not None:
                    cap.release()
                with self.lock:
                    self.slot = None
                    self.state = "reconnecting"
                    self.lock.notify()
            self.stop.wait(delay)
            delay = min(15, delay * 2)

    def take(self):
        with self.lock:
            self.lock.wait_for(lambda: self.slot is not None, timeout=0.25)
            if self.slot is None:
                return None
            pause = self.next - time.monotonic()
            if pause > 0:
                self.lock.wait(timeout=min(0.25, pause))
                return None
            item, self.slot = self.slot, None
            self.next = time.monotonic() + self.period
            return item

    def release(self):
        self.stop.set()
        self.thread.join(timeout=5)
