"""Pure FastAPI/Uvicorn launcher (Gradio-free)."""

import os
import sys
import uvicorn

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT_DIR, os.path.join(ROOT_DIR, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from backend.core.config import settings


def main() -> None:
    print("========================================================================")
    print("  SANJEEVANI AI - TEXT + AUDIO MULTIMODAL AFFECTIVE API (GRADIO-FREE)")
    print("========================================================================")
    print(f"  Patient Portal : http://127.0.0.1:{settings.PORT}/portal")
    print(f"  REST API Docs  : http://127.0.0.1:{settings.PORT}/docs")
    print(f"  Health Probe   : http://127.0.0.1:{settings.PORT}/health")
    print("========================================================================")
    uvicorn.run("backend.main:app", host=settings.HOST, port=settings.PORT, reload=False)


if __name__ == "__main__":
    main()
