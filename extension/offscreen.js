// Captures the tab, keeps it audible, and streams audio + downscaled JPEG frames
// to the local detector. Nothing is stored: chunks are sent and dropped.
const AUDIO = 1, FRAME = 2;
const MAX_BUFFERED = 2 * 1024 * 1024; // skip frames if the socket backs up

let ws = null, stream = null, captureCtx = null, playCtx = null, timer = null;
const video = document.getElementById("v");
const canvas = document.getElementById("c");
const g = canvas.getContext("2d");

function status(s) {
  chrome.runtime.sendMessage({ target: "background", type: "status", status: s }).catch(() => {});
}

function sendTyped(kind, arrayBuffer) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (kind === FRAME && ws.bufferedAmount > MAX_BUFFERED) return;
  const out = new Uint8Array(1 + arrayBuffer.byteLength);
  out[0] = kind;
  out.set(new Uint8Array(arrayBuffer), 1);
  ws.send(out.buffer);
}

function grabFrame() {
  if (!video.videoWidth) return;
  const w = Math.min(640, video.videoWidth);
  const h = Math.round((video.videoHeight * w) / video.videoWidth);
  canvas.width = w;
  canvas.height = h;
  g.drawImage(video, 0, 0, w, h);
  canvas.toBlob((b) => b && b.arrayBuffer().then((ab) => sendTyped(FRAME, ab)), "image/jpeg", 0.75);
}

async function start({ streamId, server, fps }) {
  await stop(false);
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } },
      video: {
        mandatory: {
          chromeMediaSource: "tab", chromeMediaSourceId: streamId,
          maxWidth: 1280, maxHeight: 720, maxFrameRate: Math.max(5, fps * 2),
        },
      },
    });
  } catch (e) {
    status("error");
    return;
  }

  // Tab capture mutes the tab; play it back at full quality so the call stays audible.
  playCtx = new AudioContext();
  playCtx.createMediaStreamSource(stream).connect(playCtx.destination);

  ws = new WebSocket(server);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => status("connected");
  ws.onerror = () => status("error");
  ws.onclose = () => status("closed");
  ws.onmessage = (e) => {
    try {
      chrome.runtime.sendMessage({ target: "background", type: "event", data: JSON.parse(e.data) });
    } catch (_) {}
  };

  // 16 kHz mono PCM for the voice model, via an AudioWorklet.
  captureCtx = new AudioContext({ sampleRate: 16000 });
  await captureCtx.audioWorklet.addModule("pcm-worklet.js");
  const src = captureCtx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(captureCtx, "pcm-capture");
  node.port.onmessage = (e) => sendTyped(AUDIO, e.data.buffer);
  const mute = captureCtx.createGain();
  mute.gain.value = 0; // keep the graph running without double playback
  src.connect(node).connect(mute).connect(captureCtx.destination);

  video.srcObject = new MediaStream(stream.getVideoTracks());
  await video.play().catch(() => {});
  timer = setInterval(grabFrame, 1000 / fps);
}

async function stop(notify = true) {
  if (timer) clearInterval(timer);
  timer = null;
  if (ws) {
    try { ws.send(JSON.stringify({ type: "stop" })); } catch (_) {}
    ws.onclose = null;
    ws.close();
  }
  ws = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
  for (const ctx of [captureCtx, playCtx]) if (ctx) await ctx.close().catch(() => {});
  captureCtx = playCtx = null;
  if (notify) status("stopped");
}

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.target !== "offscreen") return;
  if (msg.type === "start") start(msg);
  else if (msg.type === "stop") stop();
});
