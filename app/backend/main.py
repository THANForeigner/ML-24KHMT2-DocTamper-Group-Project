"""FastAPI backend for the DocTamper Vietnamese Document Forgery Detection web app."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import os
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from doctamper.config import (  # noqa: E402
    ALLOWED_EXTENSIONS,
    ALLOWED_MIME_TYPES,
    CHECKPOINTS,
    DEFAULT_CHECKPOINTS_DIR,
    DEFAULT_UPSTREAM_DIR,
    MAX_DIMENSION,
    MAX_FILE_SIZE_BYTES,
    MIN_DIMENSION,
    TILE_SIZE,
    TILE_STRIDE,
)
from doctamper.experiments import EXPERIMENTS_DATA  # noqa: E402
from doctamper.inference import inspect_document  # noqa: E402
from doctamper.model import (  # noqa: E402
    ModelNotReadyError,
    get_runtime_diagnostics,
    list_checkpoint_statuses,
)
from doctamper.preprocessing import InputValidationError  # noqa: E402

FRONTEND_DIST_DIR = REPO_ROOT / "app" / "frontend" / "dist"


def create_app(
    checkpoints_dir: Path | None = None,
    upstream_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI app with configurable paths for testing and deployment."""
    resolved_ckpt_dir = checkpoints_dir or DEFAULT_CHECKPOINTS_DIR
    resolved_upstream_dir = upstream_dir or DEFAULT_UPSTREAM_DIR
    recent_runs: deque[dict[str, Any]] = deque(maxlen=25)

    app = FastAPI(
        title="DTD / VN — Document Forgery Detection API",
        version="0.1.0",
        description=(
            "FastAPI service for DocTamper (CVPR 2023) Vietnamese document forgery inspection "
            "and verified experimental benchmark exploration."
        ),
    )

    cors_origins = os.environ.get(
        "DOCTAMPER_CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173",
    ).split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[origin.strip() for origin in cors_origins if origin.strip()],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/status")
    def status() -> dict[str, Any]:
        statuses = [
            item.to_dict()
            for item in list_checkpoint_statuses(
                checkpoints_dir=resolved_ckpt_dir,
                upstream_dir=resolved_upstream_dir,
            )
        ]
        ready_count = sum(1 for item in statuses if item["ready"])
        diagnostics = get_runtime_diagnostics(
            checkpoints_dir=resolved_ckpt_dir,
            upstream_dir=resolved_upstream_dir,
        )

        latencies = [run["total_ms"] for run in recent_runs]
        telemetry = {
            "runs_recorded": len(recent_runs),
            "avg_total_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "recent_runs": list(recent_runs),
        }

        return {
            "ready_checkpoints": ready_count,
            "total_checkpoints": len(statuses),
            "checkpoints": statuses,
            "runtime": diagnostics,
            "input_contract": {
                "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
                "allowed_mime_types": sorted(ALLOWED_MIME_TYPES),
                "max_file_size_bytes": MAX_FILE_SIZE_BYTES,
                "max_file_size_mb": round(MAX_FILE_SIZE_BYTES / (1024 * 1024), 1),
                "min_dimension": MIN_DIMENSION,
                "max_dimension": MAX_DIMENSION,
                "tile_size": TILE_SIZE,
                "tile_stride": TILE_STRIDE,
            },
            "telemetry": telemetry,
        }

    @app.get("/api/experiments")
    def experiments() -> dict[str, Any]:
        return EXPERIMENTS_DATA

    @app.post("/api/inspect")
    async def inspect(
        file: UploadFile = File(...),
        checkpoint_id: str = Form("dtd_vn_finetuned"),
        threshold: float = Form(0.5),
        overlay_alpha: float = Form(0.55),
    ) -> JSONResponse:
        if checkpoint_id not in CHECKPOINTS:
            raise HTTPException(
                status_code=400,
                detail=f"Checkpoint '{checkpoint_id}' không hợp lệ. Chọn một trong: {', '.join(CHECKPOINTS)}.",
            )
        if not 0.05 <= threshold <= 0.95:
            raise HTTPException(
                status_code=400,
                detail="Ngưỡng xác suất (threshold) phải nằm trong khoảng 0.05 đến 0.95.",
            )
        if not 0.1 <= overlay_alpha <= 0.9:
            raise HTTPException(
                status_code=400,
                detail="Độ mờ lớp phủ (overlay_alpha) phải nằm trong khoảng 0.10 đến 0.90.",
            )

        # Read at most MAX_FILE_SIZE_BYTES + 1 to fail fast without exhausting memory
        raw_bytes = await file.read(MAX_FILE_SIZE_BYTES + 1)

        try:
            result = inspect_document(
                raw_bytes=raw_bytes,
                checkpoint_id=checkpoint_id,
                filename=file.filename,
                content_type=file.content_type,
                threshold=threshold,
                overlay_alpha=overlay_alpha,
                checkpoints_dir=resolved_ckpt_dir,
                upstream_dir=resolved_upstream_dir,
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ModelNotReadyError as exc:
            return JSONResponse(
                status_code=503,
                content={
                    "error": "model_not_ready",
                    "detail": str(exc),
                    "checkpoint_id": checkpoint_id,
                    "missing_requirements": exc.missing_items,
                },
            )
        except Exception as exc:  # pragma: no cover - unexpected runtime safeguard
            raise HTTPException(
                status_code=500,
                detail=f"Lỗi khi chạy inference DTD: {exc}",
            ) from exc

        recent_runs.appendleft(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "checkpoint_id": result.checkpoint_id,
                "device": result.device,
                "resolution": f"{result.width}x{result.height}",
                "tiles": result.tiles_evaluated,
                "dct_source": result.dct_source,
                "total_ms": result.total_ms,
                "suspected_area_percent": result.suspected_area_percent,
            }
        )
        return JSONResponse(status_code=200, content=result.to_dict())

    if FRONTEND_DIST_DIR.is_dir():
        assets_dir = FRONTEND_DIST_DIR / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found.")
            candidate = FRONTEND_DIST_DIR / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(FRONTEND_DIST_DIR / "index.html")

    return app


app = create_app()
