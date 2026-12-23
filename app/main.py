from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Tuple

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    DEFAULT_DETECTOR_CONF,
    DEFAULT_MATCH_THRESHOLD,
    DEFAULT_PDF_DPI,
    DEFAULT_REVIEW_THRESHOLD,
    DEMO_DIR,
    MAX_FILE_SIZE_MB,
    MAX_UPLOAD_FILES,
    STATIC_DIR,
    SUPPORTED_EXTENSIONS,
)
from app.services.pipeline import SignatureMatchingPipeline
from scripts.create_demo_docs import ensure_demo_docs, get_multi_sig_demo_path

pipeline = SignatureMatchingPipeline()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_demo_docs()
    yield


app = FastAPI(
    title="SigMatch AI — Standalone Signature Matching App",
    description=(
        "Multi-document signature extraction and pairwise verification using "
        "PyMuPDF, Apache-2.0 RT-DETR, OpenCV, and a PyTorch Siamese Neural Network without any signature database."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/styles.css", include_in_schema=False)
async def root_styles():
    return FileResponse(STATIC_DIR / "styles.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
async def root_app_js():
    return FileResponse(STATIC_DIR / "app.js", media_type="application/javascript")


@app.get("/api/health")
async def health():
    return JSONResponse(pipeline.status())


@app.get("/api/demo-docs")
async def list_demo_docs():
    paths = ensure_demo_docs()
    multi_path = get_multi_sig_demo_path()
    return {
        "documents": [
            {
                "name": p.name,
                "size_bytes": p.stat().st_size,
                "url": f"/api/demo-docs/{p.name}",
            }
            for p in paths
        ],
        "multi_sig_document": {
            "name": multi_path.name,
            "size_bytes": multi_path.stat().st_size,
            "url": f"/api/demo-docs/{multi_path.name}",
        },
    }


@app.get("/api/demo-docs/{filename}")
async def get_demo_doc(filename: str):
    safe_name = Path(filename).name
    target = DEMO_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Demo document not found.")
    return FileResponse(target, media_type="application/pdf", filename=safe_name)


@app.post("/api/analyze")
async def analyze_documents(
    files: List[UploadFile] = File(...),
    dpi: int = Form(DEFAULT_PDF_DPI),
    detector_conf: float | None = Form(None),
    yolo_conf: float | None = Form(None),
    match_threshold: float = Form(DEFAULT_MATCH_THRESHOLD),
    review_threshold: float = Form(DEFAULT_REVIEW_THRESHOLD),
    comparison_mode: str = Form("all_pairs"),
    allow_fallback: bool = Form(True),
):
    conf = detector_conf if detector_conf is not None else (yolo_conf if yolo_conf is not None else DEFAULT_DETECTOR_CONF)
    if len(files) < 1:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least 1 document containing multiple signatures, or 2+ documents.",
        )
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum {MAX_UPLOAD_FILES} documents allowed per analysis.",
        )
    if dpi < 72 or dpi > 400:
        raise HTTPException(status_code=400, detail="DPI must be between 72 and 400.")
    if not (0.05 <= conf <= 0.95):
        raise HTTPException(
            status_code=400, detail="Detector confidence must be between 0.05 and 0.95."
        )
    if comparison_mode not in {"all_pairs", "cross_doc_only", "reference_first"}:
        raise HTTPException(
            status_code=400,
            detail="comparison_mode must be 'all_pairs', 'cross_doc_only', or 'reference_first'.",
        )
    if comparison_mode == "cross_doc_only" and len(files) < 2:
        raise HTTPException(
            status_code=400,
            detail="Cross-document-only mode requires at least 2 documents.",
        )

    max_bytes = MAX_FILE_SIZE_MB * 1024 * 1024
    loaded_files: List[Tuple[str, bytes]] = []

    for upload in files:
        filename = upload.filename or "document.pdf"
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}' for '{filename}'. Supported: PDF, PNG, JPG, WEBP, TIF, BMP.",
            )
        content = await upload.read()
        if not content:
            raise HTTPException(
                status_code=400, detail=f"Uploaded file '{filename}' is empty."
            )
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=400,
                detail=f"File '{filename}' exceeds {MAX_FILE_SIZE_MB} MB limit.",
            )
        loaded_files.append((filename, content))

    try:
        result = pipeline.analyze_documents(
            files=loaded_files,
            dpi=dpi,
            detector_conf=conf,
            match_threshold=match_threshold,
            review_threshold=min(review_threshold, match_threshold - 1.0),
            comparison_mode=comparison_mode,
            allow_fallback=allow_fallback,
        )
        return JSONResponse(result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Processing failed: {exc}"
        ) from exc

