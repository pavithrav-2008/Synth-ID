"""Tests for the live detector (detect/). Stub models, no downloads needed."""

import builtins
import io
import json
import os

import numpy as np
import pytest

from detect import Fuser, Session, load_config
from detect.audio import AudioDetector, speech_ratio
from detect.onnx_util import to_prob
from detect.stream import AudioRing, FrameQueue
from detect.video import IouTracker, VideoDetector, occlusion_heatmap

SR = 16000


def tone(seconds=1.0, amp=0.3):
    t = np.arange(int(SR * seconds)) / SR
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class Flag:
    """Mutable 'is the call fake right now' switch the stub models read."""

    fake = False


def stub_audio(flag):
    return lambda x: 0.9 if flag.fake else 0.1


def stub_face(flag):
    return lambda crops: np.full(len(crops), 0.92 if flag.fake else 0.08)


def stub_face_detector(frame):
    h, w = frame.shape[:2]
    return [(w // 4, h // 4, w // 3, h // 3)]


def make_session(flag, cfg=None):
    cfg = cfg or load_config()
    audio = AudioDetector(accurate=stub_audio(flag), sample_rate=SR)
    video = VideoDetector(stub_face(flag), stub_face_detector, heatmap_grid=2)
    clock = [0.0]
    s = Session(cfg, audio, video, clock=lambda: clock[0])
    return s, clock


def run_seconds(session, clock, n, start):
    events = []
    for i in range(n):
        session.push_audio(tone())
        session.push_frame(np.full((120, 160, 3), 128, np.uint8))
        clock[0] = start + i + 1
        events.append(session.tick())
    return events


# --- buffers ---------------------------------------------------------------

def test_audio_ring_keeps_last_window():
    r = AudioRing(SR, 2.0)
    r.push(np.ones(SR, np.float32))
    assert r.seconds == 1.0
    r.push(np.full(int(1.5 * SR), 2, np.float32))
    w = r.window()
    assert len(w) == 2 * SR and w[0] == 1 and w[-1] == 2
    r.push(np.full(5 * SR, 3, np.float32))
    assert (r.window() == 3).all()
    r.clear()
    assert r.filled == 0 and r.window().size == 0


def test_frame_queue_drops_old_and_drains():
    q = FrameQueue(maxlen=3)
    for i in range(5):
        q.push(i)
    assert q.drain() == [2, 3, 4] and len(q) == 0


# --- audio -----------------------------------------------------------------

def test_vad_skips_silence():
    assert speech_ratio(np.zeros(SR, np.float32), SR) == 0.0
    assert speech_ratio(tone(), SR) > 0.9
    det = AudioDetector(accurate=lambda x: 0.9, sample_rate=SR)
    assert det.score(np.zeros(SR, np.float32)) is None
    assert det.score(tone())["p"] == 0.9


def test_two_stage_gate_only_calls_accurate_when_suspicious():
    calls = []
    acc = lambda x: calls.append(1) or 0.95  # noqa: E731
    det = AudioDetector(fast=lambda x: 0.1, accurate=acc, sample_rate=SR, gate=0.4)
    assert det.score(tone()) == {"p": 0.1, "stage": "fast"} and not calls
    det.fast = lambda x: 0.6
    r = det.score(tone())
    assert r["stage"] == "accurate" and len(calls) == 1 and r["p"] == pytest.approx(0.3 * 0.6 + 0.7 * 0.95)


def test_to_prob_handles_logits_probs_and_single_output():
    assert to_prob(np.array([[0.0, 10.0]]), 1)[0] > 0.99
    assert to_prob(np.array([[0.2, 0.8]]), 1)[0] == pytest.approx(0.8)
    assert to_prob(np.array([[0.8, 0.2]]), 0)[0] == pytest.approx(0.8)
    assert to_prob(np.array([[0.7]]), 1)[0] == pytest.approx(0.7)
    assert to_prob(np.array([[0.7]]), 0)[0] == pytest.approx(0.3)
    assert to_prob(np.array([[5.0]]), 1)[0] > 0.99


# --- fusion ----------------------------------------------------------------

def test_single_spike_does_not_alert():
    f = Fuser()
    for p in (0.1, 0.1, 0.95, 0.1, 0.1):
        _, level = f.update(p, p)
    assert level == "green"


def test_sustained_fake_goes_red_then_recovers():
    f = Fuser()
    levels = [f.update(0.95, 0.95)[1] for _ in range(4)]
    assert levels[-1] == "red" and "red" in levels[:3]
    levels = [f.update(0.05, 0.05)[1] for _ in range(8)]
    assert levels[-1] == "green"


def test_one_strong_modality_still_raises_score():
    f = Fuser()
    assert f.combine(0.95, 0.05) > f.combine(0.5, 0.5) - 0.01
    assert f.combine(None, None) is None and f.combine(0.8, None) == pytest.approx(0.8)


# --- video -----------------------------------------------------------------

def test_tracker_keeps_ids_stable():
    tr = IouTracker()
    a = tr.update([(10, 10, 50, 50)], [0.2])
    b = tr.update([(12, 11, 50, 50)], [0.9])
    assert a[0]["id"] == b[0]["id"] and 0.2 < b[0]["p"] < 0.9
    c = tr.update([(300, 300, 50, 50)], [0.5])
    assert c[0]["id"] != a[0]["id"]


def test_occlusion_heatmap_finds_the_suspicious_region():
    # model "thinks" the face is fake because the top-left quadrant is bright
    model = lambda crops: np.array([c[:32, :32].mean() / 255 for c in crops])  # noqa: E731
    crop = np.zeros((64, 64, 3), np.uint8)
    crop[:32, :32] = 255
    heat = np.array(occlusion_heatmap(model, crop, grid=2))
    assert heat.shape == (2, 2) and heat[0, 0] == 1.0 and heat[1, 1] == 0.0


def test_video_detector_returns_normalised_boxes_and_heat_for_fakes():
    flag = Flag()
    flag.fake = True
    det = VideoDetector(stub_face(flag), stub_face_detector, heatmap_threshold=0.6, heatmap_grid=2)
    faces = det.process(np.full((120, 160, 3), 100, np.uint8), IouTracker())
    assert len(faces) == 1
    x, y, w, h = faces[0]["box"]
    assert 0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 and 0 < h <= 1
    assert faces[0]["heat"] is not None


def test_two_faces_of_different_sizes():
    detector = lambda f: [(10, 10, 40, 40), (80, 20, 70, 90)]  # noqa: E731
    model = lambda crops: np.array([0.2 if c.shape[0] < 60 else 0.9 for c in crops])  # noqa: E731
    faces = VideoDetector(model, detector, heatmap_grid=2).process(np.zeros((160, 200, 3), np.uint8), IouTracker())
    assert sorted(f["p"] for f in faces) == [0.2, 0.9]


# --- session end to end ----------------------------------------------------

def test_session_flags_a_mid_call_switch_within_three_seconds():
    flag = Flag()
    s, clock = make_session(flag)
    real = run_seconds(s, clock, 10, start=0)
    assert all(e["level"] == "green" for e in real)
    flag.fake = True
    fake = run_seconds(s, clock, 6, start=10)
    first_red = next(i for i, e in enumerate(fake) if e["level"] == "red")
    assert first_red <= 1  # red by the 2nd second after the switch
    seg = fake[-1]["segments"][-1]
    assert seg["level"] == "red" and seg["start"] >= 10
    ev = fake[-1]
    assert ev["faces"] and ev["models"] == {"audio": True, "video": True}
    json.dumps(ev)  # event must be JSON-serialisable


def test_session_holds_no_media_after_tick_and_close():
    flag = Flag()
    s, clock = make_session(flag)
    run_seconds(s, clock, 3, start=0)
    assert len(s.frames) == 0  # frames dropped after each tick
    for p in s.timeline:  # timeline is numbers only
        assert set(p) == {"t", "audio_p", "video_p", "fused", "level"}
    s.close()
    assert s.ring.filled == 0 and len(s.timeline) == 0 and not s.tracker.tracks


def test_session_writes_nothing_to_disk(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    real_open, real_os_open = builtins.open, os.open

    def guarded_open(file, mode="r", *a, **k):
        if any(c in mode for c in "wax+"):
            raise AssertionError(f"detector tried to write {file}")
        return real_open(file, mode, *a, **k)

    def guarded_os_open(path, flags, *a, **k):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            raise AssertionError(f"detector tried to write {path}")
        return real_os_open(path, flags, *a, **k)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(io, "open", guarded_open)
    monkeypatch.setattr(os, "open", guarded_os_open)
    flag = Flag()
    s, clock = make_session(flag)
    run_seconds(s, clock, 3, start=0)
    flag.fake = True
    run_seconds(s, clock, 3, start=3)
    s.close()
    assert list(tmp_path.iterdir()) == []


# --- real ONNX wrappers on tiny generated models ---------------------------

def _save(model, path):
    import onnx

    model.opset_import[0].version = 13
    model.ir_version = 8  # readable by every onnxruntime still in use
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def test_onnx_audio_model_runs(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper

    from detect.audio import OnnxAudioModel

    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["x"], ["m"], axes=[1], keepdims=1),
         helper.make_node("Neg", ["m"], ["n"]),
         helper.make_node("Concat", ["n", "m"], ["logits"], axis=1)],
        "audio", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, "T"])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 2])])
    _save(helper.make_model(g), tmp_path / "a.onnx")
    p = OnnxAudioModel(tmp_path / "a.onnx")(tone(2.0))
    assert p == pytest.approx(0.5, abs=1e-3)  # normalised input has zero mean -> equal logits


def test_onnx_face_model_runs_nhwc(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("cv2")
    from onnx import TensorProto, helper

    from detect.video import OnnxFaceModel

    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["x"], ["p"], axes=[1, 2, 3], keepdims=0)],
        "face", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 128, 128, 3])],
        [helper.make_tensor_value_info("p", TensorProto.FLOAT, ["N"])])
    _save(helper.make_model(g), tmp_path / "f.onnx")
    m = OnnxFaceModel(tmp_path / "f.onnx")
    assert m.size == 128 and not m.nchw
    crops = np.stack([np.full((90, 90, 3), 51, np.uint8), np.full((90, 90, 3), 204, np.uint8)])
    assert m(crops) == pytest.approx([0.2, 0.8], abs=1e-3)


# --- server ----------------------------------------------------------------

def test_websocket_round_trip():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    cv2 = pytest.importorskip("cv2")
    from fastapi.testclient import TestClient

    from detect.server import AUDIO, FRAME, create_app

    cfg = load_config()
    cfg["server"]["tick_seconds"] = 0.05
    flag = Flag()
    flag.fake = True
    detectors = (AudioDetector(accurate=stub_audio(flag), sample_rate=SR),
                 VideoDetector(stub_face(flag), stub_face_detector, heatmap_grid=2))
    client = TestClient(create_app(cfg, detectors))
    assert client.get("/health").json()["stores_media"] is False

    ok, jpg = cv2.imencode(".jpg", np.full((120, 160, 3), 128, np.uint8))
    with client.websocket_connect("/ws") as ws:
        ws.send_bytes(bytes([AUDIO]) + tone(1.5).astype("<f4").tobytes())
        ws.send_bytes(bytes([FRAME]) + jpg.tobytes())
        event = None
        for _ in range(20):
            event = json.loads(ws.receive_text())
            if event["audio_p"] is not None and event["faces"]:
                break
        ws.send_text(json.dumps({"type": "stop"}))
    assert event["type"] == "tick" and event["audio_p"] == pytest.approx(0.9)
    assert event["faces"][0]["p"] > 0.5
