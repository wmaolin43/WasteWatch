from __future__ import annotations

import io as _io
from collections import deque
from datetime import datetime, timezone
from typing import Deque, Dict, Tuple

import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from PIL import Image

from wastewatch.infer import build_infer_transform


# ---------------------------------------------------------------------------
# English: Minimal, practical web UI + API in one FastAPI app.
# 日本語: 最小構成の「実用向け」Web UI と API を 1 つの FastAPI にまとめます。
# ---------------------------------------------------------------------------


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _infer_one(
    *,
    model: torch.nn.Module,
    tf,
    device: torch.device,
    class_names: Tuple[str, ...],
    img: Image.Image,
) -> Dict[str, object]:
    """Run single-image inference.

    English: Returns class id/name and confidence.
    日本語: 1 枚推論の結果（ID / クラス名 / 信頼度）を返します。
    """
    x = tf(img).unsqueeze(0).to(device)

    with torch.inference_mode():
        out = model(x)
        # timm models often return logits in different formats; we standardize here.
        logits = out.logits if hasattr(out, "logits") else out
        probs = torch.softmax(logits, dim=-1).squeeze(0)
        conf, idx = torch.max(probs, dim=-1)

    idx_i = int(idx.item())
    return {
        "ts": _utc_iso(),
        "class_id": idx_i,
        "class_name": class_names[idx_i] if 0 <= idx_i < len(class_names) else str(idx_i),
        "confidence": float(conf.item()),
    }


def _index_html() -> str:
    """Return a self-contained HTML UI (no external assets).

    English: Keep deployment simple: `python scripts/serve_api.py ...` then open the browser.
    日本語: 依存を増やさず、起動→ブラウザで使えるようにします。
    """
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>WasteWatch UI</title>
  <style>
    :root { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }
    body { margin: 0; background: #0b0f17; color: #e6e9ef; }
    header { padding: 18px 22px; border-bottom: 1px solid #1b2333; background: #0b0f17; position: sticky; top: 0; }
    header h1 { margin: 0; font-size: 18px; letter-spacing: 0.2px; }
    main { padding: 18px 22px; display: grid; gap: 16px; grid-template-columns: 1fr; max-width: 1100px; margin: 0 auto; }
    .card { background: #0f1624; border: 1px solid #1b2333; border-radius: 14px; padding: 16px; box-shadow: 0 6px 24px rgba(0,0,0,.25); }
    .row { display: grid; gap: 12px; grid-template-columns: 1fr; }
    @media (min-width: 920px) { .row { grid-template-columns: 1fr 1fr; } }
    h2 { margin: 0 0 10px; font-size: 14px; color: #cfd6e6; font-weight: 650; }
    p { margin: 6px 0; color: #aeb7cc; font-size: 13px; line-height: 1.45; }
    button, input[type=file] { font-size: 13px; }
    button { background: #2b76ff; color: white; border: 0; padding: 9px 12px; border-radius: 10px; cursor: pointer; }
    button:disabled { opacity: .6; cursor: not-allowed; }
    .muted { color: #8e98af; font-size: 12px; }
    .ok { color: #7CFFB2; }
    .warn { color: #FFD16A; }
    .bad { color: #FF7C7C; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 12.5px; }
    th, td { border-bottom: 1px solid #1b2333; padding: 8px 6px; text-align: left; color: #d7dcea; }
    th { color: #aeb7cc; font-weight: 600; }
    .flex { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .pill { padding: 2px 8px; border-radius: 999px; border: 1px solid #1b2333; background: #0b0f17; color: #aeb7cc; font-size: 12px; }
    video { width: 100%; max-height: 360px; background: black; border-radius: 12px; border: 1px solid #1b2333; }
    .grid2 { display: grid; gap: 12px; grid-template-columns: 1fr; }
    @media (min-width: 920px) { .grid2 { grid-template-columns: 1.05fr 0.95fr; } }
    a { color: #8fb7ff; text-decoration: none; }
    a:hover { text-decoration: underline; }
  </style>
</head>
<body>
<header>
  <div class="flex">
    <h1>WasteWatch — Practical Web UI</h1>
    <span id="health" class="pill">checking…</span>
    <a class="pill" href="/docs" target="_blank" rel="noreferrer">API docs</a>
    <a class="pill" href="/history.csv">download history CSV</a>
  </div>
</header>

<main>
  <div class="row">
    <section class="card">
      <h2>1) Upload an image (画像アップロード)</h2>
      <p>Select a photo → run classification → see label & confidence.</p>
      <div class="flex">
        <input id="file" type="file" accept="image/*" />
        <button id="btnPredict">Predict</button>
        <span id="uploadResult" class="muted"></span>
      </div>
      <p class="muted">Tip: If you want real-time monitoring, use the camera panel on the right.</p>
    </section>

    <section class="card">
      <h2>2) Camera monitor (カメラ監視)</h2>
      <p>Start webcam → periodically send frames to the server for inference.</p>
      <div class="flex">
        <button id="btnStart">Start camera</button>
        <button id="btnStop" disabled>Stop</button>
        <span class="pill">~2 FPS</span>
        <span id="camResult" class="muted"></span>
      </div>
      <div style="margin-top:10px;">
        <video id="video" autoplay playsinline muted></video>
        <canvas id="canvas" style="display:none;"></canvas>
      </div>
      <p class="muted">Note: Some browsers require HTTPS or localhost permission for camera access.</p>
    </section>
  </div>

  <section class="card">
    <div class="flex" style="justify-content:space-between;">
      <div>
        <h2>Recent predictions (最新推論ログ)</h2>
        <p class="muted">Server keeps a short in-memory history for quick demo & debugging.</p>
      </div>
      <div class="flex">
        <button id="btnRefresh">Refresh</button>
        <span id="histMeta" class="muted"></span>
      </div>
    </div>

    <table>
      <thead>
        <tr>
          <th>Time (UTC)</th>
          <th>Source</th>
          <th>Class</th>
          <th>Confidence</th>
        </tr>
      </thead>
      <tbody id="histBody"></tbody>
    </table>
  </section>
</main>

<script>
const $ = (id) => document.getElementById(id);

function badgeForConfidence(c) {
  if (c >= 0.85) return "ok";
  if (c >= 0.60) return "warn";
  return "bad";
}

async function checkHealth() {
  try {
    const r = await fetch("/health");
    const j = await r.json();
    $("health").textContent = j.status === "ok" ? "API healthy" : "API unknown";
    $("health").className = "pill " + (j.status === "ok" ? "ok" : "warn");
  } catch (e) {
    $("health").textContent = "API offline";
    $("health").className = "pill bad";
  }
}

async function refreshHistory() {
  const r = await fetch("/history");
  const j = await r.json();
  const rows = j.items || [];
  $("histMeta").textContent = `items: ${rows.length}`;
  const body = $("histBody");
  body.innerHTML = "";
  for (const it of rows) {
    const tr = document.createElement("tr");
    const cls = badgeForConfidence(it.confidence || 0);
    tr.innerHTML = `
      <td>${it.ts || ""}</td>
      <td>${it.source || ""}</td>
      <td>${it.class_name || it.class_id}</td>
      <td class="${cls}">${(it.confidence ?? 0).toFixed(4)}</td>
    `;
    body.appendChild(tr);
  }
}

async function predictUpload() {
  const f = $("file").files?.[0];
  if (!f) { $("uploadResult").textContent = "Please choose an image first."; return; }
  $("uploadResult").textContent = "running…";
  const fd = new FormData();
  fd.append("file", f);
  const r = await fetch("/predict", { method: "POST", body: fd });
  const j = await r.json();
  $("uploadResult").textContent = `→ ${j.class_name} (${(j.confidence*100).toFixed(1)}%)`;
  await refreshHistory();
}

let stream = null;
let timer = null;

async function startCamera() {
  $("camResult").textContent = "starting…";
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    $("video").srcObject = stream;
    $("btnStart").disabled = true;
    $("btnStop").disabled = false;

    // Send one frame every ~500ms (≈ 2 FPS)
    timer = setInterval(async () => {
      const v = $("video");
      if (!v.videoWidth || !v.videoHeight) return;

      const canvas = $("canvas");
      canvas.width = v.videoWidth;
      canvas.height = v.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(v, 0, 0, canvas.width, canvas.height);

      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
      if (!blob) return;

      const fd = new FormData();
      fd.append("file", blob, "frame.jpg");
      const r = await fetch("/predict_frame", { method: "POST", body: fd });
      const j = await r.json();
      $("camResult").textContent = `→ ${j.class_name} (${(j.confidence*100).toFixed(1)}%)`;
    }, 500);

  } catch (e) {
    $("camResult").textContent = "camera permission denied / not available.";
  }
}

function stopCamera() {
  if (timer) { clearInterval(timer); timer = null; }
  if (stream) {
    for (const t of stream.getTracks()) t.stop();
    stream = null;
  }
  $("video").srcObject = null;
  $("btnStart").disabled = false;
  $("btnStop").disabled = true;
  $("camResult").textContent = "stopped.";
}

$("btnPredict").addEventListener("click", predictUpload);
$("btnRefresh").addEventListener("click", refreshHistory);
$("btnStart").addEventListener("click", startCamera);
$("btnStop").addEventListener("click", stopCamera);

checkHealth();
refreshHistory();
</script>
</body>
</html>
"""


def create_app(model: torch.nn.Module, class_names: Tuple[str, ...], image_size: int, device: torch.device) -> FastAPI:
    """Create a FastAPI app.

    English:
      - API: /health, /predict, /predict_frame
      - UI : / (web page), /history, /history.csv
    日本語:
      - API: /health, /predict, /predict_frame
      - UI : /（Web UI）, /history, /history.csv
    """

    app = FastAPI(title="WasteWatch API", version="0.2.0")
    tf = build_infer_transform(image_size)

    # English: Keep a small in-memory history for demos.
    # 日本語: デモ用にメモリ内で直近の推論履歴を保存します。
    history: Deque[Dict[str, object]] = deque(maxlen=200)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _index_html()

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/history")
    def get_history(limit: int = 50) -> dict:
        items = list(history)[-max(1, min(int(limit), 200)) :]
        return {"items": items}

    @app.get("/history.csv")
    def get_history_csv() -> StreamingResponse:
        # English: CSV download endpoint for quick reporting.
        # 日本語: 簡易レポート用の CSV ダウンロード。

        # We'll stream from a generator to avoid large memory usage.
        def _gen():
            import csv as _csv
            out = _io.StringIO()
            w = _csv.writer(out)
            w.writerow(["ts", "source", "class_id", "class_name", "confidence"])
            yield out.getvalue()
            out.seek(0); out.truncate(0)
            for it in list(history):
                w.writerow([it.get("ts",""), it.get("source",""), it.get("class_id",""), it.get("class_name",""), it.get("confidence","")])
                yield out.getvalue()
                out.seek(0); out.truncate(0)

        return StreamingResponse(_gen(), media_type="text/csv", headers={"Content-Disposition": "attachment; filename=history.csv"})

    async def _predict_common(file: UploadFile, source: str) -> Dict[str, object]:
        content = await file.read()
        img = Image.open(_io.BytesIO(content)).convert("RGB")

        result = _infer_one(model=model, tf=tf, device=device, class_names=class_names, img=img)
        result["source"] = source
        history.append(result)
        return result

    @app.post("/predict")
    async def predict(file: UploadFile = File(...)) -> dict:
        # English: image upload inference.
        # 日本語: 画像アップロード推論。
        return await _predict_common(file=file, source="upload")

    @app.post("/predict_frame")
    async def predict_frame(file: UploadFile = File(...)) -> dict:
        # English: webcam frame inference (same payload as /predict).
        # 日本語: Web カメラフレーム推論（/predict と同じペイロード）。
        return await _predict_common(file=file, source="camera")

    return app
