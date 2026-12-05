"""Local WebSocket server the browser extension streams to.

Run:  python -m detect.server          (binds 127.0.0.1:8765 by default)

Protocol on ws://127.0.0.1:8765/ws
  client -> server, binary:  1 byte type + payload
      0x01  audio: float32 little-endian mono PCM at audio.sample_rate
      0x02  frame: JPEG bytes (decoded in memory)
  client -> server, text:    {"type": "stop"}
  server -> client, text:    one JSON event per tick (see Session.tick)

No request logging, no files: media is decoded in RAM and dropped after scoring.
"""

from __future__ import annotations

import asyncio
import json
import logging

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .config import load_config
from .engine import Session, build_detectors

AUDIO, FRAME = 1, 2


def decode_jpeg(buf: bytes):
    import cv2

    return cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)


def create_app(cfg: dict | None = None, detectors=None) -> FastAPI:
    cfg = cfg or load_config()
    app = FastAPI(title="Synth-ID live detector", docs_url=None, redoc_url=None)
    state: dict = {"detectors": detectors}

    def get_detectors():
        if state["detectors"] is None:
            state["detectors"] = build_detectors(cfg)
        return state["detectors"]

    @app.get("/health")
    def health():
        audio, video = get_detectors()
        return {"ok": True, "audio_model": audio.available, "video_model": video.available,
                "stores_media": False}

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        audio, video = get_detectors()
        session = Session(cfg, audio, video, background_heatmaps=True)
        loop = asyncio.get_running_loop()
        lock = asyncio.Lock()
        tick_s = float(cfg["server"]["tick_seconds"])
        stopped = asyncio.Event()

        async def ticker():
            while not stopped.is_set():
                await asyncio.sleep(tick_s)
                async with lock:
                    event = await loop.run_in_executor(None, session.tick)
                try:
                    await socket.send_text(json.dumps(event))
                except Exception:
                    stopped.set()

        task = asyncio.create_task(ticker())
        try:
            while not stopped.is_set():
                msg = await socket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                data = msg.get("bytes")
                if data:
                    kind, payload = data[0], data[1:]
                    if kind == AUDIO:
                        pcm = np.frombuffer(payload, dtype="<f4")
                        async with lock:
                            session.push_audio(pcm)
                    elif kind == FRAME:
                        frame = await loop.run_in_executor(None, decode_jpeg, payload)
                        if frame is not None:
                            async with lock:
                                session.push_frame(frame)
                elif msg.get("text"):
                    try:
                        if json.loads(msg["text"]).get("type") == "stop":
                            break
                    except ValueError:
                        pass
        except WebSocketDisconnect:
            pass
        finally:
            stopped.set()
            task.cancel()
            session.close()  # wipe buffers and timeline

    return app


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for name in ("uvicorn.access", "uvicorn.error"):
        logging.getLogger(name).setLevel(logging.WARNING)
    app = create_app(cfg)
    print(f"Synth-ID live detector on ws://{cfg['server']['host']}:{cfg['server']['port']}/ws "
          "(local only, nothing recorded)")
    uvicorn.run(app, host=cfg["server"]["host"], port=int(cfg["server"]["port"]),
                access_log=False, log_level="warning")


if __name__ == "__main__":
    main()
