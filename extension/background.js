// Toolbar click toggles live checking on the current tab.
// Capture runs in an offscreen document (MV3 service workers cannot hold media streams).
const SERVER = "ws://127.0.0.1:8765/ws";
const FPS = 3;

async function getActive() {
  const { activeTab } = await chrome.storage.session.get("activeTab");
  return activeTab ?? null;
}

async function ensureOffscreen() {
  const ctx = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
  if (ctx.length) return;
  await chrome.offscreen.createDocument({
    url: "offscreen.html",
    reasons: ["USER_MEDIA"],
    justification: "Analyse call audio and video locally for deepfakes; nothing is recorded.",
  });
}

async function closeOffscreen() {
  const ctx = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
  if (ctx.length) await chrome.offscreen.closeDocument();
}

async function start(tab) {
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: tab.id });
  await chrome.scripting.insertCSS({ target: { tabId: tab.id }, files: ["overlay.css"] });
  await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["overlay.js"] });
  await ensureOffscreen();
  await chrome.storage.session.set({ activeTab: tab.id });
  chrome.action.setBadgeText({ text: "ON", tabId: tab.id });
  chrome.action.setBadgeBackgroundColor({ color: "#16a34a", tabId: tab.id });
  chrome.tabs.sendMessage(tab.id, { type: "synthid-start" }).catch(() => {});
  chrome.runtime.sendMessage({ target: "offscreen", type: "start", streamId, server: SERVER, fps: FPS });
}

async function stop() {
  const tabId = await getActive();
  chrome.runtime.sendMessage({ target: "offscreen", type: "stop" }).catch(() => {});
  if (tabId !== null) {
    chrome.action.setBadgeText({ text: "", tabId }).catch(() => {});
    chrome.tabs.sendMessage(tabId, { type: "synthid-stop" }).catch(() => {});
  }
  await chrome.storage.session.remove("activeTab");
  setTimeout(closeOffscreen, 300);
}

async function toggle(tab) {
  if (!tab) return;
  const active = await getActive();
  if (active !== null) {
    await stop();
    if (active === tab.id) return;
  }
  try {
    await start(tab);
  } catch (e) {
    console.warn("Synth-ID: could not start", e);
    await stop();
  }
}

// Toolbar click, or the keyboard shortcut (Alt+Shift+S by default; change it in chrome://extensions/shortcuts).
chrome.action.onClicked.addListener(toggle);
chrome.commands.onCommand.addListener((command, tab) => {
  if (command === "toggle-check") toggle(tab);
});

chrome.runtime.onMessage.addListener((msg) => {
  if (msg.target !== "background") return;
  getActive().then((tabId) => {
    if (tabId === null) return;
    if (msg.type === "event") {
      chrome.tabs.sendMessage(tabId, { type: "synthid-event", data: msg.data }).catch(() => {});
      const colors = { green: "#16a34a", amber: "#d97706", red: "#dc2626" };
      chrome.action.setBadgeBackgroundColor({ color: colors[msg.data.level] || "#16a34a", tabId });
    } else if (msg.type === "status") {
      chrome.tabs.sendMessage(tabId, { type: "synthid-status", status: msg.status }).catch(() => {});
      if (msg.status === "closed" || msg.status === "error") stop();
    }
  });
});

chrome.tabs.onRemoved.addListener(async (tabId) => {
  if ((await getActive()) === tabId) stop();
});
