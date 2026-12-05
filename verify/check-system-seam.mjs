// System seam check: verifies frontend TypeScript state machine & tiling parity
// against Python backend preprocessing, config bounds, and live FastAPI 400/503 contracts.
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import {
  ALPHA_MAX,
  ALPHA_MIN,
  THRESHOLD_MAX,
  THRESHOLD_MIN,
  applySelectFile,
  applySubmitNotReady,
  applySubmitStart,
  applySubmitValidationError,
  computeTileOriginsJs,
  createInitialInspectionState,
} from '../app/frontend/src/state/inspectionState.ts';

const PYTHON_BIN = existsSync('.venv/bin/python') ? '.venv/bin/python' : 'python3';

const pyProbe = `
import json, sys
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

root = Path.cwd()
sys.path.insert(0, str(root / "src"))
sys.path.insert(0, str(root))

from doctamper.preprocessing import compute_tile_origins
from app.backend.main import ALPHA_MAX, ALPHA_MIN, THRESHOLD_MAX, THRESHOLD_MIN, create_app

lengths = [32, 256, 512, 513, 700, 900, 1024, 2048, 4096]
tiles = {str(L): compute_tile_origins(max(L, 512), 512, 384) for L in lengths}

tmp = Path("/tmp/doctamper_seam_empty")
tmp.mkdir(parents=True, exist_ok=True)
client = TestClient(create_app(checkpoints_dir=tmp / "none", upstream_dir=tmp / "none"))

status = client.get("/api/status").json()
bad = client.post("/api/inspect", files={"file": ("bad.pdf", b"%PDF", "application/pdf")}, data={"checkpoint_id": "dtd_vn_finetuned"})

buf = BytesIO()
Image.fromarray(np.full((64, 64, 3), 200, dtype=np.uint8), mode="RGB").save(buf, format="JPEG")
jpg = buf.getvalue()
unready = client.post("/api/inspect", files={"file": ("ok.jpg", jpg, "image/jpeg")}, data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.5", "overlay_alpha": "0.55"})
bad_thr_low = client.post("/api/inspect", files={"file": ("ok.jpg", jpg, "image/jpeg")}, data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.09", "overlay_alpha": "0.55"})
bad_thr_high = client.post("/api/inspect", files={"file": ("ok.jpg", jpg, "image/jpeg")}, data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.91", "overlay_alpha": "0.55"})
bad_alpha_low = client.post("/api/inspect", files={"file": ("ok.jpg", jpg, "image/jpeg")}, data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.19"})
bad_alpha_high = client.post("/api/inspect", files={"file": ("ok.jpg", jpg, "image/jpeg")}, data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.50", "overlay_alpha": "0.86"})
ok_bounds = client.post("/api/inspect", files={"file": ("ok.jpg", jpg, "image/jpeg")}, data={"checkpoint_id": "dtd_vn_finetuned", "threshold": "0.10", "overlay_alpha": "0.85"})

print(json.dumps({
    "tiles": tiles,
    "ready_checkpoints": status["ready_checkpoints"],
    "bounds": {
        "threshold_min": THRESHOLD_MIN,
        "threshold_max": THRESHOLD_MAX,
        "alpha_min": ALPHA_MIN,
        "alpha_max": ALPHA_MAX,
    },
    "bound_statuses": {
        "thr_low": bad_thr_low.status_code,
        "thr_high": bad_thr_high.status_code,
        "alpha_low": bad_alpha_low.status_code,
        "alpha_high": bad_alpha_high.status_code,
        "in_bounds": ok_bounds.status_code,
    },
    "bad_status": bad.status_code,
    "bad_detail": bad.json().get("detail", ""),
    "unready_status": unready.status_code,
    "unready_body": unready.json(),
}))
`;

const raw = execFileSync(PYTHON_BIN, ['-c', pyProbe], { encoding: 'utf8' });
const py = JSON.parse(raw);

// 1. Tile origin parity between frontend JS and backend Python across all tested lengths
for (const [lenStr, pyOrigins] of Object.entries(py.tiles)) {
  const eff = Math.max(Number(lenStr), 512);
  const jsOrigins = computeTileOriginsJs(eff, 512, 384);
  if (JSON.stringify(jsOrigins) !== JSON.stringify(pyOrigins)) {
    throw new Error(`Tile origin mismatch at length ${lenStr}: JS=${JSON.stringify(jsOrigins)} PY=${JSON.stringify(pyOrigins)}`);
  }
}

// 2. Slider contract bounds match backend FastAPI Form bounds [0.1, 0.9] and [0.2, 0.85]
if (
  THRESHOLD_MIN !== py.bounds.threshold_min
  || THRESHOLD_MAX !== py.bounds.threshold_max
  || ALPHA_MIN !== py.bounds.alpha_min
  || ALPHA_MAX !== py.bounds.alpha_max
) {
  throw new Error(`Frontend slider bounds drifted from backend constants: ${JSON.stringify(py.bounds)}`);
}
if (
  py.bound_statuses.thr_low !== 400
  || py.bound_statuses.thr_high !== 400
  || py.bound_statuses.alpha_low !== 400
  || py.bound_statuses.alpha_high !== 400
  || py.bound_statuses.in_bounds !== 503
) {
  throw new Error(`Backend slider bound enforcement failed: ${JSON.stringify(py.bound_statuses)}`);
}

// 3. End-to-end state machine transitions driven by real FastAPI HTTP 400 and HTTP 503 responses
let st = createInitialInspectionState('dtd_vn_finetuned', py.ready_checkpoints > 0);
st = applySelectFile(st, 'ok.jpg:1024:1');
st = applySubmitStart(st);

if (py.bad_status !== 400) throw new Error(`Expected 400 on bad upload, got ${py.bad_status}`);
const after400 = applySubmitValidationError(st, py.bad_detail || 'validation_error');
if (after400.submitting || after400.result !== null || !after400.errorMsg) {
  throw new Error('400 transition left invalid state');
}

if (py.unready_status !== 503 || py.unready_body.error !== 'model_not_ready') {
  throw new Error(`Expected honest 503 model_not_ready, got ${py.unready_status}`);
}
const after503 = applySubmitNotReady(st, py.unready_body.detail, py.unready_body.missing_requirements);
if (after503.submitting || after503.result !== null || !after503.missingReqs?.length) {
  throw new Error('503 transition fabricated a result or lost missing_requirements');
}

console.log(
  `PASS: system seam parity across ${Object.keys(py.tiles).length} tile lengths, slider bounds, and live FastAPI 400/503 -> TS state transitions.`
);
