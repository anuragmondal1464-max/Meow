# Hand Filter Portal — Mobile Web App (PWA)

A mobile-first **Progressive Web App (PWA)** that tracks **both hands' thumb and index finger tips** directly in your phone's browser and applies **12 live filters** (including **Ghibli**, **Anime Ink**, **Watercolor**, **Sketch**, **Cyberpunk**, and **Retro VHS**) inside the framed portal.

Runs **100% on-device** with zero backend server. After the first load caches the MediaPipe hand model, the Service Worker lets it run **offline**.

## Features
- **Works on Android, iPhone & Desktop** browsers
- **Two-hand 4-corner portal** (with 1-hand rectangle fallback, toggleable with `2H`)
- **Hands-free filter switching:** touch thumb + middle finger on either hand
- **12 live filters:** Ghibli, Anime Ink, Watercolor, Sketch, Cyberpunk, Retro VHS, Thermal, Blur, Pixelate, Invert, Edges, Mono
- **Front / Back camera flip** (`⇄`)
- **Capture Photo button** (downloads PNG straight to your phone)

## Run Locally on Your Laptop (Fedora / Linux / macOS / Windows)

Browsers require `localhost` or **HTTPS** for webcam access (don't double-click `index.html`).

```bash
cd hand-filter-portal-web
python3 -m http.server 8000
```

Open **`http://localhost:8000`** in Chrome / Firefox / Edge.

## Run on Your Phone (Free HTTPS via GitHub Pages)

Mobile browsers block camera access on plain `http://` LAN IPs—hosting free on **GitHub Pages** gives you instant HTTPS:

```bash
cd hand-filter-portal-web
git init
git add .
git commit -m "Hand Filter Portal Mobile Web App"
git branch -M main
git remote add origin https://github.com/<your-username>/hand-filter-portal-web.git
git push -u origin main
```

1. On GitHub, go to **Settings → Pages**.
2. Under **Source**, choose **Deploy from a branch** → `main` / `/ (root)` → **Save**.
3. Open `https://<your-username>.github.io/hand-filter-portal-web/` on your phone.
4. Tap **Add to Home Screen** to install it like a native app (and use it offline after the first load).

## Files
- `index.html` — Mobile-first camera UI & controls
- `styles.css` — Glassmorphic responsive styling with notch safe-area support
- `app.js` — MediaPipe Tasks Vision Web (`HandLandmarker`) + 12 Canvas ROI filters
- `manifest.json` — Installable PWA metadata
- `sw.js` — Service Worker for offline caching
