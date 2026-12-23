"""
Sanjeevani AI - Modular FastAPI Backend Engine
Pure REST API + PWA Patient Portal (Gradio-free).
"""

import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

BASE_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_PROJECT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from backend.core.config import settings
from backend.core.logging import logger
from backend.routers import health, models, text, audio, rag, triage, evaluation


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.PROJECT_NAME} v{settings.VERSION} [{settings.ENVIRONMENT}]")
    if os.getenv("SANJEEVANI_LIGHTWEIGHT", "0") != "1":
        def _warm_rag_models() -> None:
            try:
                from backend.services.rag_service import rag_service
                ret = rag_service.rag_engine.retriever
                ret._ensure_encoder()
                ret._ensure_reranker()
                logger.info(
                    f"RAG models warmed up in background: embed={ret.encoder is not None}, reranker={ret.reranker is not None}"
                )
            except Exception as exc:
                logger.warning(f"RAG background warm-up skipped: {exc}")

        threading.Thread(target=_warm_rag_models, name="rag-warmup", daemon=True).start()
    yield
    logger.info("Shutting down Sanjeevani AI backend engine.")


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description=(
        "Multimodal Text + Audio Affective Computing & Clinical Triage REST API "
        "for Sanjeevani – Life Beyond Cancer."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Process-Time"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = req_id
    t_start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Process-Time"] = f"{duration_ms}ms"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    req_id = getattr(request.state, "request_id", "unknown")
    logger.error(f"Unhandled server error: {exc}", extra={"request_id": req_id})
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred while processing the affective evaluation.",
            "request_id": req_id,
        },
    )


app.include_router(health.router)
app.include_router(models.router)
app.include_router(text.router)
app.include_router(audio.router)
app.include_router(rag.router)
app.include_router(triage.router)
app.include_router(evaluation.router)

FRONTEND_DIR = os.path.join(BASE_PROJECT_DIR, "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

PORTAL_HTML_PATH = os.path.join(FRONTEND_DIR, "patient_portal.html")


@app.get("/", response_class=FileResponse, tags=["Patient Portal"])
@app.get("/portal", response_class=FileResponse, tags=["Patient Portal"])
def get_patient_portal_page():
    """Serves the Sanjeevani Patient & Counsellor Portal directly from FastAPI."""
    if os.path.exists(PORTAL_HTML_PATH):
        return FileResponse(PORTAL_HTML_PATH)
    return JSONResponse({"error": "Portal page not found on disk"}, status_code=404)


@app.get("/manifest.json", tags=["PWA"])
def get_pwa_manifest():
    manifest_file = os.path.join(FRONTEND_DIR, "manifest.json")
    if os.path.exists(manifest_file):
        return FileResponse(manifest_file, media_type="application/manifest+json")
    return JSONResponse({"error": "Manifest not found"}, status_code=404)


@app.get("/sw.js", tags=["PWA"])
def get_service_worker():
    sw_file = os.path.join(FRONTEND_DIR, "sw.js")
    if os.path.exists(sw_file):
        return FileResponse(sw_file, media_type="application/javascript")
    return JSONResponse({"error": "Service worker not found"}, status_code=404)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=settings.PORT, reload=False)
