import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/vision_bundle.mjs";

const WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm";
const MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

const THUMB_TIP = 4;
const INDEX_TIP = 8;
const MIDDLE_TIP = 12;

const FILTERS = [
  { id: "ghibli", label: "Ghibli" },
  { id: "anime_ink", label: "Anime Ink" },
  { id: "watercolor", label: "Watercolor" },
  { id: "pencil_sketch", label: "Sketch" },
  { id: "cyberpunk", label: "Cyberpunk" },
  { id: "retro_vhs", label: "Retro VHS" },
  { id: "thermal", label: "Thermal" },
  { id: "blur", label: "Blur" },
  { id: "pixelate", label: "Pixelate" },
  { id: "invert", label: "Invert" },
  { id: "edges", label: "Edges" },
  { id: "grayscale", label: "Mono" },
];

// DOM elements
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const startOverlay = document.getElementById("startOverlay");
const startBtn = document.getElementById("startBtn");
const loadHint = document.getElementById("loadHint");
const controls = document.getElementById("controls");
const filterStrip = document.getElementById("filterStrip");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const fpsBadge = document.getElementById("fpsBadge");
const filterCount = document.getElementById("filterCount");
const flipBtn = document.getElementById("flipBtn");
const bothHandsBtn = document.getElementById("bothHandsBtn");
const captureBtn = document.getElementById("captureBtn");

// Offscreen buffers for fast ROI filtering
const workCanvas = document.createElement("canvas");
const workCtx = workCanvas.getContext("2d", { willReadFrequently: true });

// State
let landmarker = null;
let stream = null;
let facingMode = "user";
let requireBothHands = false;
let activeIndex = 0;
let smoothedPoly = null;
let lastPinchMs = 0;
let lastVideoTime = -1;
let lastFrameMs = performance.now();
let fps = 0;

// Build filter pills
FILTERS.forEach((f, idx) => {
  const btn = document.createElement("button");
  btn.className = "filter-pill" + (idx === activeIndex ? " selected" : "");
  btn.textContent = f.label;
  btn.addEventListener("click", () => selectFilter(idx));
  filterStrip.appendChild(btn);
});

function selectFilter(idx) {
  activeIndex = (idx + FILTERS.length) % FILTERS.length;
  const pills = filterStrip.querySelectorAll(".filter-pill");
  pills.forEach((el, i) => el.classList.toggle("selected", i === activeIndex));
  pills[activeIndex]?.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
  filterCount.textContent = `${activeIndex + 1}/${FILTERS.length}`;
}

function setStatus(text, state = "") {
  statusText.textContent = text;
  statusDot.className = "dot" + (state ? " " + state : "");
}

function orderQuad(pts) {
  const cx = pts.reduce((s, p) => s + p.x, 0) / pts.length;
  const cy = pts.reduce((s, p) => s + p.y, 0) / pts.length;
  return [...pts].sort(
    (a, b) => Math.atan2(a.y - cy, a.x - cx) - Math.atan2(b.y - cy, b.x - cx)
  );
}

function smoothPoly(prev, curr, alpha = 0.38) {
  if (!prev || prev.length !== curr.length) return curr.map((p) => ({ ...p }));
  return curr.map((p, i) => ({
    x: prev[i].x * (1 - alpha) + p.x * alpha,
    y: prev[i].y * (1 - alpha) + p.y * alpha,
  }));
}

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function applyPixelFilter(imageData, mode, w, h) {
  const d = imageData.data;

  if (mode === "ghibli") {
    for (let i = 0; i < d.length; i += 4) {
      let r = d[i];
      let g = d[i + 1];
      let b = d[i + 2];
      // Soft cel quantization + warm golden-hour saturation lift
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      r = lum + (r - lum) * 1.38;
      g = lum + (g - lum) * 1.35;
      b = lum + (b - lum) * 1.25;
      r = Math.round((r * 1.07 + 8) / 14) * 14;
      g = Math.round((g * 1.04 + 6) / 14) * 14;
      b = Math.round((b * 0.94 + 4) / 14) * 14;
      d[i] = clamp(r, 0, 255);
      d[i + 1] = clamp(g, 0, 255);
      d[i + 2] = clamp(b, 0, 255);
    }
    return imageData;
  }

  if (mode === "anime_ink") {
    const src = new Uint8ClampedArray(d);
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const idx = (y * w + x) * 4;
        const r = Math.floor(src[idx] / 40) * 40 + 20;
        const g = Math.floor(src[idx + 1] / 40) * 40 + 20;
        const b = Math.floor(src[idx + 2] / 40) * 40 + 20;
        const lCenter = 0.299 * src[idx] + 0.587 * src[idx + 1] + 0.114 * src[idx + 2];
        const lRight = 0.299 * src[idx + 4] + 0.587 * src[idx + 5] + 0.114 * src[idx + 6];
        const lDown = 0.299 * src[idx + w * 4] + 0.587 * src[idx + w * 4 + 1] + 0.114 * src[idx + w * 4 + 2];
        const edge = Math.abs(lCenter - lRight) + Math.abs(lCenter - lDown);
        if (edge > 34) {
          d[idx] = 20; d[idx + 1] = 22; d[idx + 2] = 28;
        } else {
          d[idx] = clamp(r, 0, 255);
          d[idx + 1] = clamp(g, 0, 255);
          d[idx + 2] = clamp(b, 0, 255);
        }
      }
    }
    return imageData;
  }

  if (mode === "watercolor") {
    for (let i = 0; i < d.length; i += 4) {
      const r = d[i], g = d[i + 1], b = d[i + 2];
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      d[i] = clamp(Math.round((lum + (r - lum) * 1.25 + 14) / 22) * 22, 0, 255);
      d[i + 1] = clamp(Math.round((lum + (g - lum) * 1.22 + 12) / 22) * 22, 0, 255);
      d[i + 2] = clamp(Math.round((lum + (b - lum) * 1.18 + 16) / 22) * 22, 0, 255);
    }
    return imageData;
  }

  if (mode === "pencil_sketch") {
    const gray = new Uint8ClampedArray(w * h);
    for (let i = 0; i < w * h; i++) {
      gray[i] = Math.round(0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]);
    }
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const p = y * w + x;
        const gx = Math.abs(gray[p + 1] - gray[p - 1]);
        const gy = Math.abs(gray[p + w] - gray[p - w]);
        const v = clamp(255 - (gx + gy) * 3.1, 18, 255);
        const i = p * 4;
        d[i] = v; d[i + 1] = v; d[i + 2] = Math.max(0, v - 4);
      }
    }
    return imageData;
  }

  if (mode === "cyberpunk") {
    const src = new Uint8ClampedArray(d);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const lum = (0.299 * src[i] + 0.587 * src[i + 1] + 0.114 * src[i + 2]) / 255;
        d[i] = clamp((1 - Math.abs(lum - 0.58) * 1.7) * 255, 0, 255); // Magenta/Red
        d[i + 1] = clamp(Math.pow(lum, 1.25) * 245, 0, 255);            // Cyan mix
        d[i + 2] = clamp(lum * 255 * 1.2 + 55, 0, 255);                 // Electric Blue
      }
    }
    return imageData;
  }

  if (mode === "retro_vhs") {
    const src = new Uint8ClampedArray(d);
    const shift = 4;
    for (let y = 0; y < h; y++) {
      const scan = y % 3 === 0 ? 0.72 : 1.0;
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const ir = (y * w + Math.max(0, x - shift)) * 4;
        const ib = (y * w + Math.min(w - 1, x + shift)) * 4;
        d[i] = clamp((src[ir] * 0.94 + 14) * scan, 0, 255);
        d[i + 1] = clamp((src[i + 1] * 0.92 + 8) * scan, 0, 255);
        d[i + 2] = clamp((src[ib + 2] * 0.9 + 12) * scan, 0, 255);
      }
    }
    return imageData;
  }

  if (mode === "thermal") {
    for (let i = 0; i < d.length; i += 4) {
      const t = (0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) / 255;
      let r = 0, g = 0, b = 0;
      if (t < 0.25) {
        b = t * 4 * 170; r = t * 4 * 60;
      } else if (t < 0.55) {
        const k = (t - 0.25) / 0.3;
        r = 60 + k * 195; g = k * 60; b = 170 - k * 110;
      } else if (t < 0.82) {
        const k = (t - 0.55) / 0.27;
        r = 255; g = 60 + k * 165; b = 60 - k * 60;
      } else {
        const k = (t - 0.82) / 0.18;
        r = 255; g = 225 + k * 30; b = k * 210;
      }
      d[i] = clamp(r, 0, 255);
      d[i + 1] = clamp(g, 0, 255);
      d[i + 2] = clamp(b, 0, 255);
    }
    return imageData;
  }

  if (mode === "invert") {
    for (let i = 0; i < d.length; i += 4) {
      d[i] = 255 - d[i];
      d[i + 1] = 255 - d[i + 1];
      d[i + 2] = 255 - d[i + 2];
    }
    return imageData;
  }

  if (mode === "edges") {
    const gray = new Uint8ClampedArray(w * h);
    for (let i = 0; i < w * h; i++) {
      gray[i] = 0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2];
    }
    for (let y = 1; y < h - 1; y++) {
      for (let x = 1; x < w - 1; x++) {
        const p = y * w + x;
        const mag = Math.abs(gray[p + 1] - gray[p - 1]) + Math.abs(gray[p + w] - gray[p - w]);
        const i = p * 4;
        if (mag > 28) {
          d[i] = 0; d[i + 1] = 255; d[i + 2] = 180;
        } else {
          d[i] = 6; d[i + 1] = 10; d[i + 2] = 16;
        }
      }
    }
    return imageData;
  }

  if (mode === "grayscale") {
    for (let i = 0; i < d.length; i += 4) {
      const g = clamp((0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]) * 1.18 - 12, 0, 255);
      d[i] = g; d[i + 1] = g; d[i + 2] = g;
    }
    return imageData;
  }

  return imageData;
}

function drawPortal(poly, mode, w, h) {
  const bx = clamp(Math.floor(Math.min(...poly.map((p) => p.x))), 0, w - 1);
  const by = clamp(Math.floor(Math.min(...poly.map((p) => p.y))), 0, h - 1);
  const ex = clamp(Math.ceil(Math.max(...poly.map((p) => p.x))), 0, w);
  const ey = clamp(Math.ceil(Math.max(...poly.map((p) => p.y))), 0, h);
  const bw = ex - bx;
  const bh = ey - by;
  if (bw < 6 || bh < 6) return;

  ctx.save();
  ctx.beginPath();
  ctx.moveTo(poly[0].x, poly[0].y);
  for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i].x, poly[i].y);
  ctx.closePath();
  ctx.clip();

  if (mode === "blur") {
    ctx.filter = "blur(10px)";
    ctx.drawImage(canvas, 0, 0);
    ctx.filter = "none";
  } else if (mode === "pixelate") {
    const scale = 0.08;
    const sw = Math.max(1, Math.floor(bw * scale));
    const sh = Math.max(1, Math.floor(bh * scale));
    workCanvas.width = sw;
    workCanvas.height = sh;
    workCtx.drawImage(canvas, bx, by, bw, bh, 0, 0, sw, sh);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(workCanvas, 0, 0, sw, sh, bx, by, bw, bh);
    ctx.imageSmoothingEnabled = true;
  } else {
    // Fast ROI pixel filter (downscale slightly for silky phone FPS)
    const down = Math.max(1, Math.sqrt((bw * bh) / 110000));
    const sw = Math.max(1, Math.floor(bw / down));
    const sh = Math.max(1, Math.floor(bh / down));
    workCanvas.width = sw;
    workCanvas.height = sh;
    workCtx.drawImage(canvas, bx, by, bw, bh, 0, 0, sw, sh);
    const imgData = workCtx.getImageData(0, 0, sw, sh);
    applyPixelFilter(imgData, mode, sw, sh);
    workCtx.putImageData(imgData, 0, 0);
    ctx.drawImage(workCanvas, 0, 0, sw, sh, bx, by, bw, bh);
  }
  ctx.restore();
}

function drawFrameBorder(poly, handsCount) {
  const color = handsCount >= 2 ? "#00ffb4" : "#ffd166";
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(poly[0].x, poly[0].y);
  for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i].x, poly[i].y);
  ctx.closePath();
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.shadowColor = color;
  ctx.shadowBlur = 12;
  ctx.stroke();
  ctx.shadowBlur = 0;

  for (const p of poly) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, 6, 0, Math.PI * 2);
    ctx.fillStyle = "#fff";
    ctx.fill();
    ctx.beginPath();
    ctx.arc(p.x, p.y, 10, 0, Math.PI * 2);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.stroke();
  }
  ctx.restore();
}

function renderLoop() {
  if (!video.videoWidth || !landmarker) {
    requestAnimationFrame(renderLoop);
    return;
  }

  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.floor(window.innerWidth * dpr);
  const h = Math.floor(window.innerHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  // Cover-fit video onto canvas
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const scale = Math.max(w / vw, h / vh);
  const drawW = vw * scale;
  const drawH = vh * scale;
  const offX = (w - drawW) / 2;
  const offY = (h - drawH) / 2;
  const mirror = facingMode === "user";

  ctx.save();
  if (mirror) {
    ctx.translate(w, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, offX, offY, drawW, drawH);
  ctx.restore();

  const now = performance.now();
  let fingerPts = [];
  let handsCount = 0;

  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const res = landmarker.detectForVideo(video, now);
    window.__lastResults = res;
  }

  const res = window.__lastResults;
  if (res && res.landmarks && res.landmarks.length > 0) {
    handsCount = res.landmarks.length;
    for (const hand of res.landmarks) {
      // Map normalized landmark coords to mirrored cover-fit canvas coords
      const mapPt = (lm) => {
        const px = offX + lm.x * drawW;
        return { x: mirror ? w - px : px, y: offY + lm.y * drawH };
      };
      const thumb = mapPt(hand[THUMB_TIP]);
      const index = mapPt(hand[INDEX_TIP]);
      const middle = mapPt(hand[MIDDLE_TIP]);

      // Pinch thumb + middle to cycle filter hands-free
      const dist = Math.hypot(thumb.x - middle.x, thumb.y - middle.y);
      if (dist < 32 * dpr && now - lastPinchMs > 900) {
        selectFilter(activeIndex + 1);
        lastPinchMs = now;
      }

      fingerPts.push(thumb, index);
    }
  }

  let rawPoly = null;
  if (fingerPts.length === 4) {
    rawPoly = orderQuad(fingerPts);
  } else if (fingerPts.length === 2 && !requireBothHands) {
    const [a, b] = fingerPts;
    const minX = Math.min(a.x, b.x), maxX = Math.max(a.x, b.x);
    const minY = Math.min(a.y, b.y), maxY = Math.max(a.y, b.y);
    rawPoly = [
      { x: minX, y: minY },
      { x: maxX, y: minY },
      { x: maxX, y: maxY },
      { x: minX, y: maxY },
    ];
  }

  if (rawPoly) {
    smoothedPoly = smoothPoly(smoothedPoly, rawPoly);
    drawPortal(smoothedPoly, FILTERS[activeIndex].id, w, h);
    drawFrameBorder(smoothedPoly, handsCount);
  } else {
    smoothedPoly = null;
    ctx.fillStyle = "#ffd166";
    for (const p of fingerPts) {
      ctx.beginPath();
      ctx.arc(p.x, p.y, 7, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Status & FPS
  if (handsCount >= 2) {
    setStatus("2/2 Hands • Portal Locked", "active");
  } else if (handsCount === 1) {
    setStatus(
      requireBothHands ? "1/2 Hands • Show both" : "1/2 Hands • Rect mode",
      "warn"
    );
  } else {
    setStatus("Show thumbs + index fingers", "");
  }

  const dt = now - lastFrameMs;
  lastFrameMs = now;
  if (dt > 0) fps = fps * 0.9 + (1000 / dt) * 0.1;
  fpsBadge.textContent = `${Math.round(fps)} FPS`;

  requestAnimationFrame(renderLoop);
}

async function initCamera() {
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
  }
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode,
      width: { ideal: 640 },
      height: { ideal: 480 },
    },
  });
  video.srcObject = stream;
  await video.play();
}

async function initModel() {
  const vision = await FilesetResolver.forVisionTasks(WASM_URL);
  landmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.55,
    minHandPresenceConfidence: 0.55,
    minTrackingConfidence: 0.55,
  });
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  startBtn.textContent = "Loading…";
  try {
    loadHint.textContent = "Starting camera & loading hand model…";
    await Promise.all([initCamera(), initModel()]);
    startOverlay.hidden = true;
    controls.hidden = false;
    selectFilter(0);
    renderLoop();
  } catch (err) {
    console.error(err);
    startBtn.disabled = false;
    startBtn.textContent = "Retry";
    loadHint.textContent =
      "Camera or model failed to load. Use HTTPS (or localhost) and allow camera access.";
  }
});

flipBtn.addEventListener("click", async () => {
  facingMode = facingMode === "user" ? "environment" : "user";
  smoothedPoly = null;
  await initCamera();
});

bothHandsBtn.addEventListener("click", () => {
  requireBothHands = !requireBothHands;
  bothHandsBtn.classList.toggle("on", requireBothHands);
  bothHandsBtn.textContent = requireBothHands ? "2H!" : "2H";
});

captureBtn.addEventListener("click", () => {
  const a = document.createElement("a");
  a.download = `hand-portal-${FILTERS[activeIndex].id}.png`;
  a.href = canvas.toDataURL("image/png");
  a.click();
});

// Register Service Worker for offline caching
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./sw.js").catch(() => {});
  });
}
