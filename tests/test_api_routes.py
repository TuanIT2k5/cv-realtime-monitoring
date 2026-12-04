"""Kiểm thử nghiệm thu T3.6: FastAPI REST API (/violations, /zones, /stats, /docs & Pydantic validation)."""

from pathlib import Path
import shutil
import sys
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.api.main import create_app  # noqa: E402
from backend.src.database.crud import create_violation  # noqa: E402


def _build_test_client(tmp_path: Path) -> TestClient:
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}"
    zones_copy = tmp_path / "camera_zones.yaml"
    shutil.copy2(PROJECT_ROOT / "backend" / "configs" / "camera_zones.yaml", zones_copy)
    app = create_app(
        database_url=db_url,
        zones_config_path=zones_copy,
        snapshots_dir=tmp_path / "snapshots",
    )
    return TestClient(app)


def test_t36_swagger_docs_and_health(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/docs").status_code == 200
        schema = client.get("/openapi.json").json()
        assert "/violations" in schema["paths"]
        assert "/zones" in schema["paths"]
        assert "/stats" in schema["paths"]


def test_t36_violations_list_filter_patch_and_stats(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        # Tạo dữ liệu mẫu trực tiếp vào DB test
        with client.app.state.session_factory() as db:
            v1 = create_violation(db, camera_id="cam_01", violation_type="PPE_NO_HELMET", tracker_id=10, confidence=0.92, label="Non-Helmet")
            v2 = create_violation(db, camera_id="cam_02", violation_type="OVERSPEED", tracker_id=22, confidence=0.87, label="Overspeed 75 km/h", speed_kmh=75.0)

        # GET /violations (phân trang + lọc)
        r_all = client.get("/violations?limit=10&offset=0")
        assert r_all.status_code == 200
        assert r_all.json()["total"] == 2

        r_cam1 = client.get("/violations?camera_id=cam_01&violation_type=PPE_NO_HELMET")
        assert r_cam1.status_code == 200
        assert r_cam1.json()["total"] == 1
        assert r_cam1.json()["items"][0]["tracker_id"] == 10

        # PATCH /violations/{id} (đánh dấu đã xử lý / báo nhầm + kiểm tra lỗi Pydantic 422 & 404)
        r_patch = client.patch(f"/violations/{v1.id}", json={"status": "RESOLVED"})
        assert r_patch.status_code == 200
        assert r_patch.json()["status"] == "RESOLVED"

        r_bad = client.patch(f"/violations/{v1.id}", json={"status": "INVALID_STATUS"})
        assert r_bad.status_code == 422

        r_404 = client.patch("/violations/999999", json={"status": "FALSE_ALARM"})
        assert r_404.status_code == 404

        # GET /stats
        r_stats = client.get("/stats")
        assert r_stats.status_code == 200
        stats = r_stats.json()
        assert stats["total"] == 2
        assert stats["today_count"] == 2
        assert stats["by_status"]["RESOLVED"] == 1
        assert stats["by_type"]["OVERSPEED"] == 1

        # GET /violations/export/csv
        r_csv = client.get("/violations/export/csv")
        assert r_csv.status_code == 200
        assert "PPE_NO_HELMET" in r_csv.text


def test_t36_zones_get_post_and_pydantic_validation(tmp_path: Path):
    with _build_test_client(tmp_path) as client:
        r_get = client.get("/zones")
        assert r_get.status_code == 200
        payload = r_get.json()

        # Cập nhật vùng cấm + line mới hợp lệ
        payload["mode"] = "ppe"
        payload["line_zone"] = {"start": [0.15, 0.55], "end": [0.85, 0.55]}
        payload["polygon_zone"] = {"enabled": True, "points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]}

        r_post = client.post("/zones", json=payload)
        assert r_post.status_code == 200
        assert client.get("/zones").json()["line_zone"]["start"] == [0.15, 0.55]
        assert client.get("/zones").json()["polygon_zone"]["enabled"] is True

        # Validate tọa độ ngoài [0.0, 1.0] phải bị Pydantic từ chối với 422
        payload["line_zone"]["start"] = [1.5, 0.5]
        assert client.post("/zones", json=payload).status_code == 422
