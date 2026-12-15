// Nexa UI: renders engine events from the local WebSocket and sends commands back.
"use strict";

const $ = (id) => document.getElementById(id);
const token = new URLSearchParams(location.search).get("token") || "";
const STATUS = {
  loading: "Starting…", listening: "Listening", hearing: "Hearing you…", thinking: "Thinking…",
  speaking: "Speaking", muted: "Microphone muted", offline: "Reconnecting…",
};

let ws = null;
let state = "loading";
let muted = false;
let micLevel = 0;
let settings = {};
let liveUser = null;   // pending user bubble (words while speaking)
let liveAgent = null;  // agent bubble being streamed
let turns = 0;
const CHECK_STEPS = ["phone", "earbuds", "voice", "myvoice"];  // app/startup_check.py

// ---------------------------------------------------------------- connection
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws?token=${encodeURIComponent(token)}`);
  ws.onmessage = (event) => handle(JSON.parse(event.data));
  ws.onclose = () => { setOrb("offline"); $("status").textContent = STATUS.offline; setTimeout(connect, 1000); };
}
function send(message) { if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(message)); }

// ---------------------------------------------------------------- messages
function handle(m) {
  switch (m.type) {
    case "snapshot": return applySnapshot(m);
    case "step": return renderStep(m.step, m);
    case "phase": return setPhase(m.phase, m.error);
    case "state": return setState(m.state);
    case "level": micLevel = m.mic; return renderLevel();
    case "devices": return renderDevices(m.mic, m.speaker);
    case "muted": muted = m.muted; return renderMuted();
    case "user_partial": return userPartial(m.text);
    case "user_final": return userFinal(m.text);
    case "heard": return heard(m.text, m.unsure || []);
    case "vocabulary": return applyVocabulary(m.terms || []);
    case "voice_id": return applyVoiceId(m);
    case "enroll": return renderEnroll(m);
    case "agent_start": return agentStart();
    case "agent_delta": return agentDelta(m.text);
    case "turn": return finishTurn(m);
    case "cleared": return clearHistory();
    case "settings": return applySettings(m.settings, m.voices || []);
    case "ignored": return toast(`Ignored "${m.text || "noise"}" (${m.reason})`);
    case "notice": return toast(m.text, m.text.includes("disconnected") ? "warn" : "");
  }
}

function applySnapshot(s) {
  $("steps").innerHTML = "";
  Object.entries(s.steps || {}).forEach(([step, info]) => renderStep(step, info));
  clearHistory(true);
  (s.history || []).forEach((turn) => finishTurn(turn, true));
  renderDevices(s.devices.mic, s.devices.speaker);
  muted = !!s.muted; renderMuted();
  if (s.settings && Object.keys(s.settings).length) applySettings(s.settings, s.settings.voices || []);
  applyVocabulary(s.vocabulary || []);
  if (s.voice_id) applyVoiceId(s.voice_id);
  if (s.enroll && s.enroll.status === "active") renderEnroll(s.enroll);
  setPhase(s.phase, s.error);
  setState(s.state);
}

// ---------------------------------------------------------------- loading screen
function renderStep(step, info) {
  let li = document.querySelector(`[data-step="${step}"]`);
  if (!li) {
    li = document.createElement("li");
    li.dataset.step = step;
    li.innerHTML = '<span class="step-icon"></span><span class="label"></span><span class="detail"></span>';
    $("steps").appendChild(li);
  }
  li.className = `step-${info.status}`;
  li.querySelector(".label").textContent = info.label;
  li.querySelector(".detail").textContent = info.detail || "";
  // Startup checks wait for you (phone, earbuds, a sentence): offer Skip while one is waiting.
  const waiting = CHECK_STEPS.some((s) => document.querySelector(`[data-step="${s}"].step-active`));
  $("skip-checks").classList.toggle("hidden", !waiting);
}

function setPhase(phase, error) {
  if (phase === "ready") {
    $("loading").classList.add("hidden");
    $("app").classList.remove("hidden");
  } else if (phase === "error") {
    $("load-error").classList.remove("hidden");
    $("load-error-text").textContent = error || "Unknown error";
  }
}

// ---------------------------------------------------------------- state + orb
function setState(next) {
  state = next;
  const shown = muted && next === "listening" ? "muted" : next;
  setOrb(shown);
  $("status").textContent = STATUS[shown] || shown;
  $("stop-btn").disabled = !(next === "thinking" || next === "speaking");
  if (next === "listening" && !liveUser) setCaption(muted ? "Unmute to talk." : "Just start talking.", false);
}
function setOrb(name) { $("orb").className = `orb state-${name}`; }

function renderLevel() {
  $("mic-meter").style.width = `${Math.round(micLevel * 100)}%`;
  const orb = $("orb");
  if (state === "listening" && !muted) {
    orb.style.setProperty("--level", micLevel.toFixed(2));
    const hearing = micLevel > 0.25;
    orb.classList.toggle("state-hearing", hearing);
    orb.classList.toggle("state-listening", !hearing);
  } else {
    orb.style.setProperty("--level", "0");
  }
}

function renderDevices(mic, speaker) {
  $("mic-name").textContent = mic || "No microphone";
  $("speaker-name").textContent = speaker || "No speaker";
  $("mic-chip").classList.toggle("missing", !mic);
  $("speaker-chip").classList.toggle("missing", !speaker);
  $("mic-chip").title = mic ? `Microphone: ${mic}` : "No microphone: connect one";
  $("speaker-chip").title = speaker ? `Speaker: ${speaker}` : "No speaker";
}

function renderMuted() {
  const btn = $("mute-btn");
  btn.classList.toggle("on", muted);
  btn.querySelector("span").textContent = muted ? "Unmute" : "Mute";
  setState(state);
}

// ---------------------------------------------------------------- conversation
function setCaption(text, live) {
  const caption = $("caption");
  caption.textContent = text;
  caption.classList.toggle("live", !!live);
  caption.classList.toggle("muted", !live);
}

function bubble(role, text, extraClass = "") {
  $("empty").classList.add("hidden");
  const msg = document.createElement("div");
  msg.className = `msg ${role} ${extraClass}`.trim();
  msg.innerHTML = '<div class="bubble"></div><div class="meta"></div>';
  msg.querySelector(".bubble").textContent = text;
  $("history").appendChild(msg);
  scrollDown();
  return msg;
}
function scrollDown() { const h = $("history"); h.scrollTop = h.scrollHeight; }
function timeNow(t) { return new Date((t || Date.now() / 1000) * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }); }

function userPartial(text) {
  setCaption(text, true);
}
function userFinal(text) {
  setCaption(text, true);
  liveUser = bubble("user", text);
  liveUser.querySelector(".meta").textContent = timeNow();
}
function heard(text, unsure) {
  // listen test: the user bubble shows what was heard; no answer follows
  const meta = liveUser ? liveUser.querySelector(".meta") : null;
  if (meta) meta.textContent = `${timeNow()} · heard` + (unsure.length ? ` · unsure: ${unsure.join(", ")}` : "");
  liveUser = null;
}
function applyVocabulary(terms) {
  const box = $("vocabulary");
  if (document.activeElement !== box) box.value = terms.join("\n");
}
function applyVoiceId(v) {
  $("voice-id-field").classList.toggle("hidden", !v.available);
  $("voice-id-status").textContent = v.enrolled
    ? `Nexa ignores other people talking near you. Your voice was recorded ${v.created} (${v.seconds} s, kept on this PC).`
    : "Record your voice once (about 30 seconds) so Nexa can ignore other people talking near you.";
  $("enroll-btn").textContent = v.enrolled ? "Record again" : "Record my voice";
  $("forget-voice").classList.toggle("hidden", !v.enrolled);
}
function renderEnroll(e) {
  const card = $("enroll");
  card.classList.remove("hidden");
  const active = e.status === "active";
  $("enroll-sentence").textContent = active ? `“${e.sentence}”` : e.status === "done" ? "Your voice is saved." : "Cancelled.";
  $("enroll-bar").style.width = `${Math.round((e.progress || 0) * 100)}%`;
  $("enroll-heard").textContent = active && e.heard ? `heard: “${e.heard}”` : "";
  $("enroll-note").textContent = e.note || "";
  $("enroll-cancel").classList.toggle("hidden", !active);
  $("enroll-close").classList.toggle("hidden", active);
  if (!active) setTimeout(() => card.classList.add("hidden"), e.status === "done" ? 2500 : 800);
}
function agentStart() {
  liveAgent = bubble("agent", "", "live");
}
function agentDelta(text) {
  if (!liveAgent) agentStart();
  const b = liveAgent.querySelector(".bubble");
  b.textContent += text;
  setCaption(b.textContent, true);
  scrollDown();
}

function finishTurn(turn, fromSnapshot = false) {
  let user = liveUser, agent = liveAgent;
  if (fromSnapshot || !user) { user = bubble("user", turn.user); user.querySelector(".meta").textContent = timeNow(turn.t); }
  if (fromSnapshot || !agent) agent = bubble("agent", "");
  agent.classList.remove("live");
  agent.querySelector(".bubble").textContent = turn.agent || (turn.error ? "(no answer)" : "");
  const meta = agent.querySelector(".meta");
  meta.innerHTML = "";
  const add = (text, cls = "") => { const s = document.createElement("span"); s.textContent = text; if (cls) s.className = `tag ${cls}`; meta.appendChild(s); };
  add(timeNow(turn.t));
  if (turn.latency && turn.latency.heard != null) add(`${(turn.latency.heard / 1000).toFixed(1)} s`);
  if (turn.interrupted) add("stopped", "warn");
  if (turn.error) add("error", "err");
  if (turn.error) agent.title = turn.error;
  liveUser = liveAgent = null;
  turns += 1;
  $("turn-count").textContent = `${turns} ${turns === 1 ? "turn" : "turns"}`;
  if (turn.latency && turn.latency.heard != null) {
    const l = turn.latency, chip = $("latency-chip");
    chip.textContent = `⚡ ${(l.heard / 1000).toFixed(2)} s`;
    chip.title = `Speech end → first audio ${l.heard} ms\nSpeech recognition ${l.stt ?? "–"} ms\nWait for end of turn ${l.wait ?? "–"} ms\nLanguage model ${l.llm ?? "–"} ms\nVoice ${l.tts ?? "–"} ms`;
    chip.classList.remove("hidden");
  }
  scrollDown();
}

function clearHistory(silent = false) {
  $("history").querySelectorAll(".msg").forEach((m) => m.remove());
  $("empty").classList.remove("hidden");
  liveUser = liveAgent = null;
  turns = 0;
  $("turn-count").textContent = "";
  if (!silent) toast("Started a new conversation");
}

// ---------------------------------------------------------------- toasts
function toast(text, kind = "") {
  const el = document.createElement("div");
  el.className = `toast ${kind}`.trim();
  el.textContent = text;
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), 3500);
}

// ---------------------------------------------------------------- settings
function applySettings(s, voices) {
  settings = s;
  const select = $("voice");
  const list = voices.length ? voices : [s.voice];
  select.innerHTML = "";
  list.forEach((v) => { const o = document.createElement("option"); o.value = v; o.textContent = voiceLabel(v); select.appendChild(o); });
  select.value = s.voice;
  $("speed").value = s.speed;
  $("speed-value").textContent = `${Number(s.speed).toFixed(2)}×`;
  $("silence").value = s.silence_ms;
  $("silence-value").textContent = `${(s.silence_ms / 1000).toFixed(2)} s`;
  $("save-utterances").checked = !!s.save_utterances;
  $("listen-test").checked = !!s.listen_test;
  $("voice-id").checked = s.voice_id !== false;
  const forced = location.hash.includes("light") ? "light" : location.hash.includes("dark") ? "dark" : "";
  setTheme(forced || s.theme || "dark");
}
function voiceLabel(v) {
  const names = { a: "American", b: "British" }, gender = { f: "female", m: "male" };
  const [code, name = v] = v.split("_");
  const who = name.charAt(0).toUpperCase() + name.slice(1);
  return names[code?.[0]] ? `${who} (${names[code[0]]} ${gender[code[1]] || ""})`.replace(" )", ")") : v;
}
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  document.querySelectorAll("[data-theme-choice]").forEach((b) => b.classList.toggle("active", b.dataset.themeChoice === theme));
  try { localStorage.setItem("nexa-theme", theme); } catch (e) { /* storage may be blocked */ }
}
function saveSettings(changes) { send({ cmd: "settings", settings: { ...settings, ...changes } }); }

function openSettings(open) {
  $("drawer").classList.toggle("open", open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").classList.toggle("hidden", !open);
}

// ---------------------------------------------------------------- wiring
$("mute-btn").onclick = () => send({ cmd: "mute", muted: !muted });
$("skip-checks").onclick = () => { send({ cmd: "skip_checks" }); $("skip-checks").classList.add("hidden"); };
$("stop-btn").onclick = () => send({ cmd: "interrupt" });
$("new-btn").onclick = () => send({ cmd: "new_chat" });
$("settings-btn").onclick = () => openSettings(true);
$("close-settings").onclick = () => openSettings(false);
$("scrim").onclick = () => openSettings(false);
$("voice").onchange = (e) => saveSettings({ voice: e.target.value });
$("save-utterances").onchange = (e) => saveSettings({ save_utterances: e.target.checked });
$("listen-test").onchange = (e) => saveSettings({ listen_test: e.target.checked });
$("voice-id").onchange = (e) => saveSettings({ voice_id: e.target.checked });
$("enroll-btn").onclick = () => { openSettings(false); send({ cmd: "enroll_voice" }); };
$("forget-voice").onclick = () => { if (confirm("Forget your recorded voice? Nexa will answer anyone until you record again.")) send({ cmd: "forget_voice" }); };
$("enroll-cancel").onclick = () => send({ cmd: "cancel_enroll" });
$("enroll-close").onclick = () => $("enroll").classList.add("hidden");
$("save-vocabulary").onclick = () => {
  send({ cmd: "vocabulary", terms: $("vocabulary").value.split("\n") });
  toast("Words saved");
};
$("speed").oninput = (e) => { $("speed-value").textContent = `${Number(e.target.value).toFixed(2)}×`; };
$("speed").onchange = (e) => saveSettings({ speed: Number(e.target.value) });
$("silence").oninput = (e) => { $("silence-value").textContent = `${(e.target.value / 1000).toFixed(2)} s`; };
$("silence").onchange = (e) => saveSettings({ silence_ms: Number(e.target.value) });
document.querySelectorAll("[data-theme-choice]").forEach((b) => {
  b.onclick = () => { setTheme(b.dataset.themeChoice); saveSettings({ theme: b.dataset.themeChoice }); };
});
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.key === "Escape") { if ($("drawer").classList.contains("open")) openSettings(false); else send({ cmd: "interrupt" }); }
  else if (e.key === "m" || e.key === "M") send({ cmd: "mute", muted: !muted });
  else if (e.ctrlKey && (e.key === "n" || e.key === "N")) { e.preventDefault(); send({ cmd: "new_chat" }); }
});

try { setTheme(localStorage.getItem("nexa-theme") || "dark"); } catch (e) { setTheme("dark"); }
// Deep links for docs/screenshots: #settings opens the panel, #light / #dark picks the theme.
if (location.hash.includes("light")) setTheme("light");
if (location.hash.includes("settings")) openSettings(true);
connect();
