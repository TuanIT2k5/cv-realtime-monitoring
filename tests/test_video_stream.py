"""Kiểm thử nghiệm thu T3.3 & T3.4: Producer-Consumer Drop Frame (<200ms latency), Auto-Reconnect RTSP & Privacy Blur."""

from pathlib import Path
import sys
import time
import cv2
import numpy as np
import supervision as sv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.src.pipeline.video_stream import VideoStreamReader, apply_privacy_blur  # noqa: E402


def test_t33_drop_frame_keeps_latency_under_200ms():
    """Giả lập AI chậm (~12 FPS) đọc từ nguồn video 30 FPS: phải chủ động Drop Frame và giữ latency < 200ms."""
    video = PROJECT_ROOT / "data" / "raw_videos" / "traffic_angle_2.mp4"
    latencies = []

    with VideoStreamReader(
        source=str(video),
        queue_size=2,
        resize_width=640,
        loop_file=True,
        pace_file_fps=True,
    ) as stream:
        for _ in range(12):
            ok, frame = stream.read(timeout=2.0)
            assert ok and frame is not None
            latencies.append(stream.last_queue_latency_ms)
            # Giả lập AI chạy chậm hơn nguồn video (80ms/frame vs 33ms/frame của 30 FPS)
            time.sleep(0.08)

        stats = stream.get_stats()
        assert stats["status"] == "LIVE"
        assert stats["dropped_frames"] > 0, "Kỳ vọng Producer chủ động Drop Frame khi Consumer chậm hơn nguồn!"
        assert stats["queue_size"] <= 2

    # Độ trễ trung bình trong hàng đợi phải < 200ms (triệt tiêu độ trễ tích tụ)
    avg_lat = float(np.mean(latencies[1:]))
    assert avg_lat < 200.0, f"Độ trễ hàng đợi vượt 200ms: {avg_lat:.1f} ms"


class _FlakyCapture:
    """Giả lập luồng RTSP bị rớt mạng giữa chừng rồi có tín hiệu trở lại."""

    def __init__(self, fail_open_times: int = 0, fail_after_reads: int = 3) -> None:
        self._opened = fail_open_times == 0
        self._reads = 0
        self._fail_after = fail_after_reads

    def isOpened(self) -> bool:
        return self._opened

    def get(self, prop_id: int) -> float:
        if prop_id == cv2.CAP_PROP_FPS:
            return 25.0
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return 640.0
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return 480.0
        return 0.0

    def read(self):
        if not self._opened:
            return False, None
        self._reads += 1
        if self._fail_after is not None and self._reads > self._fail_after:
            return False, None  # Mô phỏng rớt tín hiệu mạng RTSP
        return True, np.full((480, 640, 3), 120, dtype=np.uint8)

    def release(self) -> None:
        self._opened = False


def test_t34_auto_reconnect_recovers_without_crash():
    """Giả lập đứt mạng RTSP: tiến trình không crash, chuyển RECONNECTING rồi tự hồi phục LIVE khi có mạng."""
    call_count = {"n": 0}

    def factory(_src):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return _FlakyCapture(fail_open_times=0, fail_after_reads=2)  # Đọc 2 frame rồi đứt mạng
        if call_count["n"] == 2:
            return _FlakyCapture(fail_open_times=1, fail_after_reads=0)  # Lần reconnect 1 vẫn mất mạng
        return _FlakyCapture(fail_open_times=0, fail_after_reads=100)    # Lần reconnect 2 hồi phục hoàn toàn

    with VideoStreamReader(
        source="rtsp://mock-camera/stream1",
        queue_size=2,
        resize_width=None,
        reconnect_interval=0.15,
        capture_factory=factory,
    ) as stream:
        received = 0
        deadline = time.monotonic() + 4.0
        while received < 5 and time.monotonic() < deadline:
            ok, frame = stream.read(timeout=0.5)
            if ok and frame is not None:
                received += 1

        stats = stream.get_stats()
        assert received >= 5, f"Không hồi phục được luồng sau reconnect (received={received})"
        assert stats["reconnect_attempts"] >= 2
        assert stats["status"] == "LIVE"


def test_t34_privacy_blur_blurs_head_roi_and_respects_toggle():
    """Privacy Blur làm mờ rõ rệt vùng đầu đối tượng và giữ nguyên ảnh gốc khi tắt."""
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 255, size=(400, 400, 3), dtype=np.uint8)
    det = sv.Detections(
        xyxy=np.array([[100, 100, 200, 300]], dtype=np.float32),
        confidence=np.array([0.95], dtype=np.float32),
        class_id=np.array([3], dtype=int),
    )
    names = {3: "Person"}

    # Tắt blur -> giữ nguyên 100%
    unchanged = apply_privacy_blur(frame, detections=det, class_names=names, enabled=False)
    assert np.array_equal(unchanged, frame)

    # Bật blur -> phương sai vùng đầu giảm mạnh, vùng nền ngoài giữ nguyên
    blurred = apply_privacy_blur(frame, detections=det, class_names=names, enabled=True, kernel_size=31)
    orig_head_var = float(np.var(frame[100:170, 100:200]))
    blur_head_var = float(np.var(blurred[100:170, 100:200]))
    assert blur_head_var < orig_head_var * 0.25, "Vùng đầu chưa được làm mờ đủ mạnh!"
    assert np.array_equal(blurred[0:50, 0:50], frame[0:50, 0:50])
