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
    result = pipeline.analyze_documents(files=files, dpi=200, yolo_conf=0.20)

    assert result["config"]["database_used"] is False
    assert result["summary"]["total_documents"] == 3
    assert result["summary"]["total_signatures_detected"] >= 3

    # Check YOLO detected signatures on all 3 demo PDFs
    yolo_sigs = [s for s in result["signatures"] if s["detection_method"] == "yolo"]
    assert len(yolo_sigs) == 3, f"Expected 3 YOLO detections on demo PDFs, got: {result['signatures']}"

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
        data={"dpi": "200", "yolo_conf": "0.20", "match_threshold": "70", "comparison_mode": "all_pairs"},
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
        data={"dpi": "200", "yolo_conf": "0.20", "match_threshold": "70"},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["summary"]["total_documents"] == 3
    assert len(body["comparisons"]) >= 3
    assert len(body["similarity_matrix"]["scores"]) == body["summary"]["total_signatures_detected"]

