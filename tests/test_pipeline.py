from pathlib import Path
import sys

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.main import app
from app.services.pipeline import SignatureMatchingPipeline
from scripts.create_demo_docs import ensure_demo_docs, get_multi_sig_demo_path


def test_demo_docs_full_pipeline():
    demo_paths = ensure_demo_docs()
    assert len(demo_paths) == 3

    pipeline = SignatureMatchingPipeline()
    files = [(p.name, p.read_bytes()) for p in demo_paths]
    result = pipeline.analyze_documents(files=files, dpi=200, detector_conf=0.50)

    assert result["config"]["database_used"] is False
    assert result["summary"]["total_documents"] == 3
    assert result["summary"]["total_signatures_detected"] >= 3

    # Check RT-DETR detected signatures on all 3 demo PDFs
    rtdetr_sigs = [s for s in result["signatures"] if s["detection_method"] == "rtdetr"]
    assert len(rtdetr_sigs) == 3, f"Expected 3 RT-DETR detections on demo PDFs, got: {result['signatures']}"

    # Verify Alice vs Alice scores higher than Alice vs Bob
    alice_alice = [
        c
        for c in result["comparisons"]
        if "alice" in c["doc_a_name"] and "alice" in c["doc_b_name"]
    ]
    alice_bob = [
        c
        for c in result["comparisons"]
        if ("alice" in c["doc_a_name"] and "bob" in c["doc_b_name"])
        or ("bob" in c["doc_a_name"] and "alice" in c["doc_b_name"])
    ]
    assert alice_alice and alice_bob
    print("Alice vs Alice:", alice_alice[0]["match_score"], "verdict:", alice_alice[0]["verdict"])
    for ab in alice_bob:
        print("Alice vs Bob:", ab["match_score"], "verdict:", ab["verdict"])
    assert alice_alice[0]["verdict"] == "MATCH"
    assert alice_alice[0]["match_score"] > alice_bob[0]["match_score"] + 25.0, (
        f"Expected clear separation between genuine ({alice_alice[0]['match_score']}) "
        f"and impostor ({alice_bob[0]['match_score']})"
    )


def test_fastapi_endpoints():
    demo_paths = ensure_demo_docs()
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "SigMatch AI" in r_root.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health_data = r_health.json()
    assert health_data["database_required"] is False
    assert health_data["pymupdf_ready"] is True

    # Accept single document with multiple signatures (2 Alice + 1 Bob)
    multi_pdf = get_multi_sig_demo_path()
    r_single = client.post(
        "/api/analyze",
        files=[("files", (multi_pdf.name, multi_pdf.read_bytes(), "application/pdf"))],
        data={"dpi": "200", "detector_conf": "0.50", "match_threshold": "70", "comparison_mode": "all_pairs"},
    )
    assert r_single.status_code == 200
    s_body = r_single.json()
    assert s_body["summary"]["total_documents"] == 1
    assert s_body["summary"]["total_signatures_detected"] == 3
    assert s_body["summary"]["total_pairs_evaluated"] == 3
    assert s_body["summary"]["matches_found"] == 1
    assert s_body["summary"]["estimated_unique_signers"] == 2
    assert len(s_body["signer_groups"]) == 2

    # Accept multi-document upload
    r_ok = client.post(
        "/api/analyze",
        files=[
            ("files", (demo_paths[0].name, demo_paths[0].read_bytes(), "application/pdf")),
            ("files", (demo_paths[1].name, demo_paths[1].read_bytes(), "application/pdf")),
            ("files", (demo_paths[2].name, demo_paths[2].read_bytes(), "application/pdf")),
        ],
        data={"dpi": "200", "detector_conf": "0.50", "match_threshold": "70"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["summary"]["total_documents"] == 3
    assert len(body["comparisons"]) >= 3
    assert len(body["similarity_matrix"]["scores"]) == body["summary"]["total_signatures_detected"]


def test_logo_rejection_and_siamese_separation():
    import cv2
    import numpy as np
    from scripts.train_siamese import _render_non_signature_logo

    pipeline = SignatureMatchingPipeline()
    pipeline.warmup()

    # Direct Siamese check: logo vs signature must be MISMATCH
    rng = np.random.default_rng(7)
    logo_bgr = _render_non_signature_logo(rng)
    # Create a dummy signature image
    sig_bgr = np.full((150, 420, 3), 250, dtype=np.uint8)
    pts = np.array([[40, 110], [80, 30], [110, 105], [160, 50], [210, 95], [270, 45], [350, 85]], np.int32)
    cv2.polylines(sig_bgr, [pts], False, (20, 20, 30), 4, cv2.LINE_AA)

    pre_logo = pipeline.opencv_preprocessor.preprocess_crop(logo_bgr).siamese_canvas
    pre_sig = pipeline.opencv_preprocessor.preprocess_crop(sig_bgr).siamese_canvas
    res = pipeline.siamese_matcher.compare_canvases(pre_sig, pre_logo)
    assert res.verdict == "MISMATCH"
    assert res.match_score < 50.0

    # Also verify square dense logo icons are rejected by the ink+aspect filter
    page_bgr = np.full((1200, 1000, 3), 255, dtype=np.uint8)
    lh, lw = logo_bgr.shape[:2]
    page_bgr[300 : 300 + lh, 300 : 300 + lw] = logo_bgr
    dets, _ = pipeline.rtdetr_detector.detect(page_bgr, conf=0.50, allow_fallback=False)
    for d in dets:
        pre = pipeline.opencv_preprocessor.preprocess_from_page(page_bgr, d.bbox)
        ink_pct = float(pre.metrics.get("ink_density_pct", 0.0))
        aspect = float(pre.metrics.get("aspect_ratio", 1.0))
        assert not (0.85 <= aspect <= 1.18 and ink_pct > 20.0 and d.confidence < 0.75)


