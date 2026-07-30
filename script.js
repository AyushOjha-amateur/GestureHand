// ==========================================================================
// GESTURE // SPEAK — runs entirely in the browser. No backend.
// Uses MediaPipe's Tasks Vision JS/WASM build (HandLandmarker) via CDN.
// ==========================================================================

import {
  HandLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";

// ---------- Tunable thresholds ----------
const THRESH = {
  pinchOK: 0.55,          // thumb-index distance (x hand scale) for "OK" sign
  pinchAll: 0.8,          // max spread across all 5 fingertips for "Pinched Fingers"
  extendRatio: 1.25,      // fingertip-to-wrist vs knuckle-to-wrist ratio to count as "extended"
  thumbExtendRatio: 1.2,  // same idea, for the thumb (measured against the far-side palm reference) 
  thumbUpDown: 0.5,       // vertical thumb displacement (x hand scale) for I Agree / Nope
  fistTightRatio: 1.15,   // how close curled fingertips must be to the wrist to count as a real fist
  twoHandPinch: 0.8,      // thumb/index distance between two hands for "Heart Hands"
  twoHandPoint: 1.2,      // index-tip distance between two hands for "Shy"
  customMatch: 0.28,      // max average landmark distance to count as a custom-gesture match
};

const HOLD_FRAMES = 4; // consecutive frames a gesture must hold before it's spoken/logged

// ---------- DOM ----------
const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const viewfinder = document.getElementById("viewfinder");
const viewfinderMessage = document.getElementById("viewfinderMessage");
const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const gestureReadout = document.getElementById("gestureReadout");
const cornerReadout = document.getElementById("cornerReadout");
const voiceToggle = document.getElementById("voiceToggle");
const mirrorToggle = document.getElementById("mirrorToggle");
const cameraToggle = document.getElementById("cameraToggle");
const logList = document.getElementById("logList");
const customNameInput = document.getElementById("customNameInput");
const recordBtn = document.getElementById("recordBtn");
const recordStatus = document.getElementById("recordStatus");
const customList = document.getElementById("customList");
const exportBtn = document.getElementById("exportBtn");
const importInput = document.getElementById("importInput");
const themeToggle = document.getElementById("themeToggle");

// ---------- Theme Management ----------
const THEME_KEY = "gestureSpeak.theme";

function getSystemTheme() {
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function initTheme() {
  const stored = localStorage.getItem(THEME_KEY);
  const theme = stored || getSystemTheme();
  setTheme(theme);
}

function setTheme(theme) {
  const html = document.documentElement;
  html.setAttribute("data-theme", theme);
  localStorage.setItem(THEME_KEY, theme);
  updateThemeIcon(theme);
}

function updateThemeIcon(theme) {
  themeToggle.querySelector(".theme-icon").textContent = theme === "dark" ? "☀️" : "🌙";
}

function toggleTheme() {
  const current = document.documentElement.getAttribute("data-theme") || "dark";
  const next = current === "dark" ? "light" : "dark";
  setTheme(next);
}

themeToggle.addEventListener("click", toggleTheme);

// Listen for system theme changes
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
  setTheme(e.matches ? "dark" : "light");
});

// Initialize theme on page load
initTheme();

// ---------- Hand topology (for drawing) ----------
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [17, 18], [18, 19], [19, 20],
  [0, 17],
];

const TIP = { thumb: 4, index: 8, middle: 12, ring: 16, pinky: 20 };
const MCP = { index: 5, middle: 9, ring: 13, pinky: 17 };

// ---------- Geometry helpers ----------
function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// Stable per-hand scale reference: wrist (0) to middle-finger MCP (9).
function handScale(landmarks) {
  return dist(landmarks[0], landmarks[9]) || 1;
}

// ---------- Finger state (orientation-invariant) ----------
// Rather than comparing screen Y (which breaks the moment the hand tilts),
// this compares each fingertip's distance from the wrist against its own
// knuckle's distance from the wrist, as a ratio. A curled finger's tip sits
// close to (or closer than) its knuckle; an extended finger's tip sits well
// beyond it — true regardless of how the hand is rotated in frame.
function fingerStates(landmarks) {
  const wrist = landmarks[0];
  const s = {};
  for (const f of ["index", "middle", "ring", "pinky"]) {
    const tipDist = dist(landmarks[TIP[f]], wrist);
    const mcpDist = dist(landmarks[MCP[f]], wrist);
    s[f] = tipDist > mcpDist * THRESH.extendRatio;
  }
  // Thumb: same ratio idea, but measured against a fixed far-side palm
  // reference (pinky MCP) since the thumb doesn't share the other fingers'
  // knuckle-to-wrist geometry.
  const palmRef = landmarks[17];
  const thumbTipDist = dist(landmarks[4], palmRef);
  const thumbBaseDist = dist(landmarks[2], palmRef);
  s.thumb = thumbTipDist > thumbBaseDist * THRESH.thumbExtendRatio;
  return s;
}

// A real closed fist: all four fingertips collectively close to the wrist,
// not just "technically below the extend-ratio threshold."
function isTightFist(landmarks) {
  const wrist = landmarks[0];
  let tipSum = 0;
  let mcpSum = 0;
  for (const f of ["index", "middle", "ring", "pinky"]) {
    tipSum += dist(landmarks[TIP[f]], wrist);
    mcpSum += dist(landmarks[MCP[f]], wrist);
  }
  return tipSum < mcpSum * THRESH.fistTightRatio;
}

// ---------- Single-hand gesture classification ----------
function classifyGesture(landmarks) {
  const scale = handScale(landmarks);
  const f = fingerStates(landmarks);
  const { thumb, index, middle, ring, pinky } = f;

  const thumbTipY = landmarks[4].y;
  const thumbMcpY = landmarks[2].y;

  // OK: thumb + index pinched, other three extended
  if (dist(landmarks[4], landmarks[8]) < THRESH.pinchOK * scale && middle && ring && pinky) {
    return "OK 👌";
  }

  // Pinched Fingers: all 5 fingertips gathered together, hand pointing up
  const tips = ["thumb", "index", "middle", "ring", "pinky"].map((n) => landmarks[TIP[n]]);
  let maxSpread = 0;
  for (let i = 0; i < 5; i++) {
    for (let j = i + 1; j < 5; j++) {
      maxSpread = Math.max(maxSpread, dist(tips[i], tips[j]));
    }
  }
  const avgTipY = tips.reduce((sum, t) => sum + t.y, 0) / 5;
  if (maxSpread < THRESH.pinchAll * scale && avgTipY < landmarks[0].y) {
    return "Pinched Fingers 🤌🏻";
  }

  // Four fingers curled — but this alone isn't a fist. Check the thumb too.
  if (!index && !middle && !ring && !pinky) {
    if (!thumb) {
      // Thumb also curled: only call it a fist if it's genuinely tight.
      return isTightFist(landmarks) ? "Help ✊" : "Unknown";
    }
    // Thumb extended, four fingers curled: thumbs up / down.
    if (thumbTipY < thumbMcpY - THRESH.thumbUpDown * scale) return "I Agree 👍";
    if (thumbTipY > thumbMcpY + THRESH.thumbUpDown * scale) return "Nope 👎";
    return "Unknown"; // thumb out sideways — not a recognized gesture
  }

  // Call Me / Shaka
  if (thumb && pinky && !index && !middle && !ring) return "Call Me 🤙🏻";

  // Middle finger only (thumb must be closed, or it's an ambiguous shape)
  if (middle && !thumb && !index && !ring && !pinky) return "🖕";

  // Peace / Victory
  if (index && middle && !ring && !pinky && !thumb) return "Peace ✌️";

  // I Love You (ASL)
  if (thumb && index && pinky && !middle && !ring) return "I Love You 🤟";

  // Point (thumb must be closed, or it's a "gun" shape — left unclassified)
  if (index && !thumb && !middle && !ring && !pinky) return "Point ☝️";

  // Open palm
  if (thumb && index && middle && ring && pinky) return "Hello ✋";

  return "Unknown";
}

// ---------- Two-hand gesture classification ----------
function classifyTwoHandGesture(handsLandmarks) {
  if (handsLandmarks.length !== 2) return null;

  const [lm1, lm2] = handsLandmarks;
  const f1 = fingerStates(lm1);
  const f2 = fingerStates(lm2);
  const avgScale = (handScale(lm1) + handScale(lm2)) / 2;

  const thumbDist = dist(lm1[TIP.thumb], lm2[TIP.thumb]);
  const indexDist = dist(lm1[TIP.index], lm2[TIP.index]);

  if (
    thumbDist < THRESH.twoHandPinch * avgScale && indexDist < THRESH.twoHandPinch * avgScale &&
    !f1.middle && !f1.ring && !f1.pinky &&
    !f2.middle && !f2.ring && !f2.pinky
  ) {
    return "Heart Hands 🫶🏻";
  }

  const isPoint = (f) => f.index && !f.thumb && !f.middle && !f.ring && !f.pinky;
  if (isPoint(f1) && isPoint(f2) && indexDist < THRESH.twoHandPoint * avgScale) {
    return "Shy 👉🏻👈🏻";
  }

  return null;
}

// ---------- Custom gestures (recorded by the user, stored locally) ----------
const CUSTOM_KEY = "gestureSpeak.customGestures";

function loadCustomGestures() {
  try {
    return JSON.parse(localStorage.getItem(CUSTOM_KEY)) || [];
  } catch {
    return [];
  }
}

function saveCustomGestures() {
  localStorage.setItem(CUSTOM_KEY, JSON.stringify(customGestures));
}

let customGestures = loadCustomGestures();

function normalizeLandmarks(landmarks) {
  const wrist = landmarks[0];
  const scale = handScale(landmarks);
  return landmarks.map((lm) => ({
    x: (lm.x - wrist.x) / scale,
    y: (lm.y - wrist.y) / scale,
  }));
}

function vectorDistance(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    sum += Math.hypot(a[i].x - b[i].x, a[i].y - b[i].y);
  }
  return sum / a.length;
}

function matchCustomGesture(landmarks) {
  if (!customGestures.length) return null;
  const live = normalizeLandmarks(landmarks);
  let best = null;
  let bestDist = Infinity;
  for (const g of customGestures) {
    const d = vectorDistance(live, g.vector);
    if (d < bestDist) {
      bestDist = d;
      best = g;
    }
  }
  return bestDist < THRESH.customMatch ? best.label : null;
}

function renderCustomList() {
  customList.innerHTML = "";
  if (!customGestures.length) {
    const li = document.createElement("li");
    li.className = "empty-hint";
    li.textContent = "No custom gestures yet — hold a pose and name it above.";
    customList.appendChild(li);
    return;
  }
  customGestures.forEach((g, i) => {
    const li = document.createElement("li");
    const span = document.createElement("span");
    span.textContent = g.label;
    const del = document.createElement("button");
    del.className = "delete-btn";
    del.setAttribute("aria-label", `Remove ${g.label}`);
    del.textContent = "✕";
    del.addEventListener("click", () => {
      customGestures.splice(i, 1);
      saveCustomGestures();
      renderCustomList();
    });
    li.appendChild(span);
    li.appendChild(del);
    customList.appendChild(li);
  });
}

// ---------- Recording flow ----------
let recording = null; // { name, samples: [] } while active

function startRecording(name) {
  recording = { name, samples: [] };
  recordStatus.textContent = `Hold the pose still for "${name}"…`;
  recordBtn.disabled = true;
  customNameInput.disabled = true;
}

function captureRecordingFrame(landmarks) {
  if (!recording) return false;
  recording.samples.push(normalizeLandmarks(landmarks));
  recordStatus.textContent = `Capturing "${recording.name}"… ${recording.samples.length}/20`;
  if (recording.samples.length >= 20) {
    const avg = recording.samples[0].map((_, i) => {
      const xs = recording.samples.map((s) => s[i].x);
      const ys = recording.samples.map((s) => s[i].y);
      return {
        x: xs.reduce((a, b) => a + b, 0) / xs.length,
        y: ys.reduce((a, b) => a + b, 0) / ys.length,
      };
    });
    customGestures.push({ label: recording.name, vector: avg });
    saveCustomGestures();
    renderCustomList();
    recordStatus.textContent = `Saved "${recording.name}".`;
    recording = null;
    recordBtn.disabled = false;
    customNameInput.disabled = false;
    customNameInput.value = "";
    setTimeout(() => {
      if (!recording) recordStatus.textContent = "";
    }, 2500);
    return true;
  }
  return true;
}

// ---------- Drawing ----------
function drawLandmarks(handsLandmarks) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  for (const landmarks of handsLandmarks) {
    const pts = landmarks.map((lm) => [lm.x * canvas.width, lm.y * canvas.height]);

    ctx.strokeStyle = "rgba(47, 111, 94, 0.8)";
    ctx.lineWidth = 2;
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.beginPath();
      ctx.moveTo(pts[a][0], pts[a][1]);
      ctx.lineTo(pts[b][0], pts[b][1]);
      ctx.stroke();
    }

    ctx.fillStyle = "#C98A3D";
    for (const [x, y] of pts) {
      ctx.beginPath();
      ctx.arc(x, y, 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

// ---------- Speech ----------
let lastSpoken = null;
function speak(label) {
  if (!voiceToggle.checked) return;
  const spokenText = label.replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}\uFE0F\u{1F3FB}-\u{1F3FF}]/gu, "").trim();
  if (!spokenText) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(spokenText);
  utter.rate = 1.0;
  window.speechSynthesis.speak(utter);
}

// ---------- Log ----------
function logDetection(label) {
  const time = new Date().toLocaleTimeString([], { hour12: false });
  const li = document.createElement("li");
  const timeSpan = document.createElement("span");
  timeSpan.className = "t";
  timeSpan.textContent = time;
  li.appendChild(timeSpan);
  li.appendChild(document.createTextNode(label));
  logList.appendChild(li);
  while (logList.children.length > 12) {
    logList.removeChild(logList.firstChild);
  }
  logList.scrollTop = logList.scrollHeight;
}

// ---------- Stability smoothing ----------
let candidateLabel = null;
let candidateCount = 0;

function stableGesture(rawLabel) {
  if (rawLabel === candidateLabel) {
    candidateCount++;
  } else {
    candidateLabel = rawLabel;
    candidateCount = 1;
  }
  return candidateCount >= HOLD_FRAMES ? candidateLabel : null;
}

// ---------- Camera + model lifecycle ----------
let handLandmarker = null;
let running = false;
let currentFacingMode = "user";
let rafId = null;

async function initModel() {
  if (handLandmarker) return; // already loaded, don't reload on camera switch
  const filesetResolver = await FilesetResolver.forVisionTasks(WASM_URL);
  const commonOptions = {
    baseOptions: { modelAssetPath: MODEL_URL },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minTrackingConfidence: 0.6,
  };
  try {
    handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
      ...commonOptions,
      baseOptions: { ...commonOptions.baseOptions, delegate: "GPU" },
    });
  } catch (err) {
    // Some mobile browsers/GPUs don't handle the GPU delegate reliably —
    // fall back to CPU rather than silently detecting zero hands.
    console.warn("GPU delegate failed, falling back to CPU:", err);
    handLandmarker = await HandLandmarker.createFromOptions(filesetResolver, {
      ...commonOptions,
      baseOptions: { ...commonOptions.baseOptions, delegate: "CPU" },
    });
  }
}

async function startCamera(facingMode = currentFacingMode) {
  if (video.srcObject) {
    video.srcObject.getTracks().forEach((t) => t.stop());
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: 960, height: 720, facingMode: { ideal: facingMode } },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => (video.onloadedmetadata = resolve));
  video.play();
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  currentFacingMode = facingMode;
}

function stopCamera() {
  running = false;
  if (rafId) cancelAnimationFrame(rafId);
  if (video.srcObject) {
    video.srcObject.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
  }
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  window.speechSynthesis.cancel();
  lastSpoken = null;
  candidateLabel = null;
  candidateCount = 0;
  recording = null;
  recordStatus.textContent = "";
  recordBtn.disabled = true;
  customNameInput.disabled = true;
  setViewfinderState("idle");
  viewfinderMessage.classList.remove("hidden");
  viewfinderMessage.querySelector("p").textContent = "Camera is off";
  startBtn.disabled = false;
  startBtn.textContent = "Turn on camera";
  stopBtn.disabled = true;
  gestureReadout.textContent = "— · —";
  cornerReadout.textContent = "Hands: 0";
}

function setViewfinderState(state) {
  viewfinder.dataset.state = state;
}

function predictLoop() {
  if (!running) return;

  const now = performance.now();
  const result = handLandmarker.detectForVideo(video, now);

  let gestureText = "No hand detected";
  let handCount = 0;

  if (result.landmarks && result.landmarks.length > 0) {
    handCount = result.landmarks.length;
    drawLandmarks(result.landmarks);

    if (recording) {
      captureRecordingFrame(result.landmarks[0]);
    }

    const twoHandLabel = classifyTwoHandGesture(result.landmarks);

    if (twoHandLabel) {
      gestureText = twoHandLabel;
    } else if (handCount === 2) {
      const g1 = matchCustomGesture(result.landmarks[0]) || classifyGesture(result.landmarks[0]);
      const g2 = matchCustomGesture(result.landmarks[1]) || classifyGesture(result.landmarks[1]);
      gestureText = g1 === g2 ? g1 : `${g1} / ${g2}`;
    } else {
      gestureText = matchCustomGesture(result.landmarks[0]) || classifyGesture(result.landmarks[0]);
    }
  } else {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  cornerReadout.textContent = `Hands: ${handCount}`;

  if (recording) {
    rafId = requestAnimationFrame(predictLoop);
    return;
  }

  const stable = stableGesture(gestureText);

  if (stable) {
    gestureReadout.textContent = stable;
    if (stable !== "No hand detected" && stable !== "Unknown") {
      setViewfinderState("locked");
      if (stable !== lastSpoken) {
        speak(stable);
        logDetection(stable);
        lastSpoken = stable;
      }
    } else {
      setViewfinderState("scanning");
      lastSpoken = null;
    }
  }

  rafId = requestAnimationFrame(predictLoop);
}

// ---------- Boot ----------
startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  startBtn.textContent = "Starting…";
  let modelReady = false;
  let cameraReady = false;
  try {
    await initModel();
    modelReady = true;
    await startCamera(currentFacingMode);
    cameraReady = true;

    viewfinderMessage.classList.add("hidden");
    running = true;
    setViewfinderState("scanning");
    stopBtn.disabled = false;
    recordBtn.disabled = false;
    customNameInput.disabled = false;
    rafId = requestAnimationFrame(predictLoop);

    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = devices.filter((d) => d.kind === "videoinput");
      cameraToggle.disabled = videoInputs.length < 2;
    } catch {
      cameraToggle.disabled = true;
    }
  } catch (err) {
    console.error(err);
    if (cameraReady && video.srcObject) {
      video.srcObject.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
    }
    startBtn.disabled = false;
    startBtn.textContent = "Turn on camera";
    viewfinderMessage.querySelector("p").textContent =
      modelReady
        ? "Camera access denied or unavailable — check browser permissions"
        : "Could not load the hand-tracking model — check your connection";
  }
});

stopBtn.addEventListener("click", stopCamera);

mirrorToggle.addEventListener("change", () => {
  viewfinder.dataset.mirror = mirrorToggle.checked ? "true" : "false";
});
viewfinder.dataset.mirror = "true";

voiceToggle.addEventListener("change", () => {
  if (!voiceToggle.checked) window.speechSynthesis.cancel();
});

cameraToggle.addEventListener("change", async () => {
  if (!running) return;
  const nextMode = cameraToggle.checked ? "environment" : "user";
  cameraToggle.disabled = true;
  try {
    await startCamera(nextMode);
    mirrorToggle.checked = nextMode === "user";
    viewfinder.dataset.mirror = mirrorToggle.checked ? "true" : "false";
  } catch (err) {
    console.error(err);
    cameraToggle.checked = !cameraToggle.checked;
  } finally {
    cameraToggle.disabled = false;
  }
});

recordBtn.addEventListener("click", () => {
  const name = customNameInput.value.trim();
  if (!name) {
    recordStatus.textContent = "Give the gesture a name first.";
    return;
  }
  if (!running) {
    recordStatus.textContent = "Turn on the camera first.";
    return;
  }
  startRecording(name);
});

exportBtn.addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(customGestures, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "my-gestures.json";
  a.click();
  URL.revokeObjectURL(url);
});

importInput.addEventListener("change", () => {
  const file = importInput.files[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const imported = JSON.parse(reader.result);
      if (!Array.isArray(imported)) throw new Error("not an array");
      customGestures = customGestures.concat(imported);
      saveCustomGestures();
      renderCustomList();
      recordStatus.textContent = `Imported ${imported.length} gesture(s).`;
    } catch (err) {
      console.error(err);
      recordStatus.textContent = "That file doesn't look like a valid gesture export.";
    }
  };
  reader.readAsText(file);
  importInput.value = "";
});

// initial render
renderCustomList();
