"""Face-swap detection on call frames.

Faces are found with OpenCV's bundled Haar cascade (no download, fast on CPU),
kept stable across frames by an IoU tracker, and scored by an ONNX face classifier
(DeepFake-Detect EfficientNet exported to ONNX). Faces scoring above
`heatmap_threshold` get an occlusion heatmap: grey out each grid cell and measure
how much the fake score drops. Works with any ONNX model (no gradients needed).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .onnx_util import make_session, to_prob

# A face model maps a list of RGB uint8 crops (each H, W, 3; sizes may differ) to P(fake) of shape (N,)
FaceModel = Callable[[np.ndarray], np.ndarray]


class HaarFaceDetector:
    def __init__(self, min_face: int = 48, max_side: int = 480):
        import cv2

        self.cv2 = cv2
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            raise RuntimeError(
                f"OpenCV {cv2.__version__} has no bundled face cascade (OpenCV 5 dropped it). "
                'Install 4.x: pip install "opencv-python-headless>=4.8,<5"')
        self.min_face, self.max_side = min_face, max_side

    def __call__(self, bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        cv2 = self.cv2
        h, w = bgr.shape[:2]
        s = min(1.0, self.max_side / max(h, w))
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if s < 1.0:
            gray = cv2.resize(gray, (int(w * s), int(h * s)))
        gray = cv2.equalizeHist(gray)
        m = max(16, int(self.min_face * s))
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(m, m))
        return [tuple(int(v / s) for v in b) for b in boxes]


class OnnxFaceModel:
    def __init__(self, path, input_size: int | None = None, normalize: str = "0_1",
                 fake_index: int = 1, activation: str = "auto"):
        import cv2

        self.cv2 = cv2
        self.sess = make_session(path)
        inp = self.sess.get_inputs()[0]
        self.input_name, shape = inp.name, inp.shape
        self.nchw = len(shape) == 4 and shape[1] == 3
        dims = [d for d in (shape[2:4] if self.nchw else shape[1:3]) if isinstance(d, int)]
        self.size = input_size or (dims[0] if dims else 128)
        self.normalize, self.fake_index, self.activation = normalize, fake_index, activation

    def __call__(self, crops: np.ndarray) -> np.ndarray:
        x = np.stack([self.cv2.resize(c, (self.size, self.size)) for c in crops]).astype(np.float32)
        if self.normalize == "0_1":
            x /= 255.0
        elif self.normalize == "imagenet":
            x = (x / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
        if self.nchw:
            x = x.transpose(0, 3, 1, 2)
        out = self.sess.run(None, {self.input_name: x.astype(np.float32)})[0]
        return to_prob(out, self.fake_index, self.activation)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


class IouTracker:
    """Gives each face a stable id and a smoothed score across frames."""

    def __init__(self, iou_thr: float = 0.3, max_misses: int = 5, alpha: float = 0.6):
        self.iou_thr, self.max_misses, self.alpha = iou_thr, max_misses, alpha
        self.tracks: dict[int, dict] = {}
        self._next = 0

    def update(self, boxes: list, scores: list[float]) -> list[dict]:
        unmatched = set(self.tracks)
        out = []
        for box, p in zip(boxes, scores):
            best, best_iou = None, self.iou_thr
            for tid in unmatched:
                v = _iou(box, self.tracks[tid]["box"])
                if v >= best_iou:
                    best, best_iou = tid, v
            if best is None:
                best = self._next
                self._next += 1
                self.tracks[best] = {"box": box, "p": p, "misses": 0}
            else:
                unmatched.discard(best)
                t = self.tracks[best]
                t["box"], t["misses"] = box, 0
                t["p"] = self.alpha * p + (1 - self.alpha) * t["p"]
            out.append({"id": best, "box": box, "p": self.tracks[best]["p"]})
        for tid in unmatched:
            self.tracks[tid]["misses"] += 1
            if self.tracks[tid]["misses"] > self.max_misses:
                del self.tracks[tid]
        return out

    def reset(self) -> None:
        self.tracks.clear()


def expand_box(box, margin: float, w: int, h: int):
    x, y, bw, bh = box
    dx, dy = int(bw * margin), int(bh * margin)
    x0, y0 = max(0, x - dx), max(0, y - dy)
    x1, y1 = min(w, x + bw + dx), min(h, y + bh + dy)
    return x0, y0, x1 - x0, y1 - y0


def occlusion_heatmap(model: FaceModel, crop: np.ndarray, grid: int = 4) -> list[list[float]]:
    """grid x grid map in [0, 1]: how much hiding each cell lowers P(fake)."""
    h, w = crop.shape[:2]
    fill = crop.reshape(-1, 3).mean(0).astype(crop.dtype)
    batch = [crop]
    for i in range(grid):
        for j in range(grid):
            c = crop.copy()
            c[i * h // grid:(i + 1) * h // grid, j * w // grid:(j + 1) * w // grid] = fill
            batch.append(c)
    p = np.asarray(model(np.stack(batch)), dtype=np.float64)
    drop = np.clip(p[0] - p[1:], 0, None).reshape(grid, grid)
    if drop.max() > 0:
        drop = drop / drop.max()
    return np.round(drop, 3).tolist()


class VideoDetector:
    def __init__(self, model: FaceModel | None, detector: Callable | None = None, margin: float = 0.2,
                 max_faces: int = 4, heatmap_threshold: float = 0.6, heatmap_grid: int = 4):
        self.model = model
        self.detector = detector
        self.margin, self.max_faces = margin, max_faces
        self.heatmap_threshold, self.heatmap_grid = heatmap_threshold, heatmap_grid

    @property
    def available(self) -> bool:
        return self.model is not None and self.detector is not None

    def process(self, bgr: np.ndarray, tracker: IouTracker, heatmaps: bool = True,
                keep_crops: bool = False) -> list[dict]:
        """Score faces in one frame. Boxes are returned normalised to [0, 1] of the frame.

        heatmaps=True computes them inline (fine offline; slow live). keep_crops=True attaches
        the face crop as "_crop" (RAM only, never serialised) so the caller can build the
        heatmap in the background instead."""
        if not self.available:
            return []
        h, w = bgr.shape[:2]
        boxes = sorted(self.detector(bgr), key=lambda b: -b[2] * b[3])[: self.max_faces]
        if not boxes:
            tracker.update([], [])
            return []
        crop_boxes = [expand_box(b, self.margin, w, h) for b in boxes]
        crops = [np.ascontiguousarray(bgr[y:y + ch, x:x + cw, ::-1]) for x, y, cw, ch in crop_boxes]
        # a list, not a stacked array: faces differ in size; the model resizes each crop
        scores = [float(s) for s in self.model([self._square(c) for c in crops])]
        faces = tracker.update(boxes, scores)
        for f, crop, cb in zip(faces, crops, crop_boxes):
            x, y, cw, ch = cb
            f["box"] = [round(x / w, 4), round(y / h, 4), round(cw / w, 4), round(ch / h, 4)]
            f["p"] = round(float(f["p"]), 4)
            f["heat"] = (occlusion_heatmap(self.model, self._square(crop), self.heatmap_grid)
                         if heatmaps and f["p"] >= self.heatmap_threshold else None)
            if keep_crops:
                f["_crop"] = self._square(crop)
        return faces

    def heatmap(self, square_crop: np.ndarray) -> list[list[float]]:
        return occlusion_heatmap(self.model, square_crop, self.heatmap_grid)

    @staticmethod
    def _square(crop: np.ndarray) -> np.ndarray:
        """Pad to square so stacking works and aspect ratio is kept."""
        h, w = crop.shape[:2]
        s = max(h, w)
        out = np.zeros((s, s, 3), dtype=crop.dtype)
        out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = crop
        return out
