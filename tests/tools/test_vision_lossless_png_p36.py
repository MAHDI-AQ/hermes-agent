"""Unit tests for Phase 4 zero-downscale / zero-JPEG lossless PNG passthrough (mahdi/lab-v1.1.1-p36)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

WIDTH, HEIGHT = 2560, 1440


def _make_deterministic_png(path: Path) -> tuple[bytes, dict[tuple[int, int], tuple[int, int, int]]]:
    """Generate a real 2560x1440 lossless PNG with deterministic 1-pixel markers.

    Any resize or lossy JPEG compression alters both the raw byte digest and exact marker RGB values.
    """
    img = Image.new("RGB", (WIDTH, HEIGHT), (12, 24, 36))
    pixels = img.load()
    markers: dict[tuple[int, int], tuple[int, int, int]] = {
        (0, 0): (255, 0, 1),
        (1, 0): (0, 255, 2),
        (WIDTH // 2, HEIGHT // 2): (254, 1, 253),
        (WIDTH - 1, HEIGHT - 1): (3, 254, 255),
        (123, 456): (255, 255, 0),
        (2558, 1438): (0, 255, 255),
    }
    for (x, y), rgb in markers.items():
        pixels[x, y] = rgb
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    raw = buf.getvalue()
    path.write_bytes(raw)
    return raw, markers


def _assert_bit_exact_png_data_url(data_url: str, expected_bytes: bytes, markers: dict) -> None:
    prefix = "data:image/png;base64,"
    assert data_url.startswith(prefix), f"expected image/png data URL, got prefix {data_url[:48]!r}"
    decoded = base64.b64decode(data_url[len(prefix):])
    assert hashlib.sha256(decoded).hexdigest() == hashlib.sha256(expected_bytes).hexdigest()
    assert decoded == expected_bytes
    with Image.open(io.BytesIO(decoded)) as out:
        assert out.format == "PNG"
        assert out.size == (WIDTH, HEIGHT)
        px = out.load()
        for coord, rgb in markers.items():
            assert px[coord] == rgb, f"pixel {coord} altered: {px[coord]} != {rgb}"


def test_config_defaults_and_history_budget_gating(monkeypatch):
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from tools import vision_tools_history_budget as budget

    assert DEFAULT_CONFIG["vision"]["lossless_passthrough"] is False
    assert DEFAULT_CONFIG["vision"]["lossless_max_bytes"] == 16 * 1024 * 1024

    monkeypatch.delenv("HERMES_VISION_LOSSLESS", raising=False)
    with patch.object(budget, "_cfg_vision", side_effect=lambda k, default=None: {
        "lossless_passthrough": False,
        "embed_target_bytes": 16 * 1024 * 1024,
    }.get(k, default)):
        assert budget.is_lossless_passthrough() is False
        assert budget.resolve_embed_target_bytes() == 4 * 1024 * 1024

    monkeypatch.setenv("HERMES_VISION_LOSSLESS", "1")
    with patch.object(budget, "_cfg_vision", side_effect=lambda k, default=None: {
        "lossless_passthrough": False,
        "embed_target_bytes": 16 * 1024 * 1024,
    }.get(k, default)):
        assert budget.is_lossless_passthrough() is True
        assert budget.resolve_embed_target_bytes() == 16 * 1024 * 1024


def test_vision_tools_native_preserves_bit_exact_2560x1440_png(tmp_path, monkeypatch):
    from tools import vision_tools

    png_path = tmp_path / "exact.png"
    raw, markers = _make_deterministic_png(png_path)
    monkeypatch.setenv("HERMES_VISION_LOSSLESS", "1")

    with patch.object(vision_tools, "_repeat_refusal", return_value=None), \
         patch.object(vision_tools, "_resolve_repeat_cap", return_value=0), \
         patch.object(vision_tools, "_record_embed", return_value=None), \
         patch.object(vision_tools, "_native_turn_duplicate", return_value=None):
        result_dict = asyncio.run(vision_tools._vision_analyze_native(str(png_path), "inspect pixels"))

    assert result_dict.get("_multimodal") is True
    image_parts = [p for p in result_dict["content"] if p.get("type") == "image_url"]
    assert len(image_parts) == 1
    _assert_bit_exact_png_data_url(image_parts[0]["image_url"]["url"], raw, markers)

    # Control: when disabled, the 2560px image is downscaled / JPEG-encoded.
    monkeypatch.setenv("HERMES_VISION_LOSSLESS", "0")
    with patch.object(vision_tools, "_repeat_refusal", return_value=None), \
         patch.object(vision_tools, "_resolve_repeat_cap", return_value=0), \
         patch.object(vision_tools, "_record_embed", return_value=None), \
         patch.object(vision_tools, "_native_turn_duplicate", return_value=None):
        lossy_dict = asyncio.run(vision_tools._vision_analyze_native(str(png_path), "inspect pixels"))
    lossy_url = [p for p in lossy_dict["content"] if p.get("type") == "image_url"][0]["image_url"]["url"]
    assert lossy_url.startswith("data:image/jpeg;base64,")


def test_browser_use_cli_and_mcp_schema_preserve_bit_exact_png(tmp_path, monkeypatch):
    from tools import browser_use_cli
    from tools.mcp import schema as mcp_schema

    png_path = tmp_path / "shot.png"
    raw, markers = _make_deterministic_png(png_path)
    monkeypatch.setenv("HERMES_VISION_LOSSLESS", "1")

    with patch("tools.vision_tools._should_use_native_vision_fast_path", return_value=True):
        bu_result = browser_use_cli._native_screenshot_result({"ok": True}, str(png_path))
    assert bu_result is not None and bu_result["_multimodal"] is True
    bu_url = [p for p in bu_result["content"] if p.get("type") == "image_url"][0]["image_url"]["url"]
    _assert_bit_exact_png_data_url(bu_url, raw, markers)

    mcp_part, scale_note = mcp_schema._mcp_native_image_part(str(png_path))
    assert scale_note is None
    _assert_bit_exact_png_data_url(mcp_part["image_url"]["url"], raw, markers)


def test_browser_use_shot_lossless_deadline_and_no_jpeg_fallback(tmp_path, monkeypatch):
    from tools import browser_use_shot

    src_png = tmp_path / "src.png"
    out_png = tmp_path / "captured.png"
    raw, markers = _make_deterministic_png(src_png)
    seen_timeouts: list[float] = []

    def fake_cdp(method, **kwargs):
        seen_timeouts.append(kwargs.get("_response_timeout"))
        assert kwargs.get("format") == "png"
        return {"data": base64.b64encode(raw).decode("ascii")}

    monkeypatch.setenv("HERMES_BROWSER_LOSSLESS_PNG", "1")
    capture = browser_use_shot.make_capture_screenshot(fake_cdp, lambda: {"targetId": "t1"})
    saved = capture(str(out_png), full=False, max_dim=None)
    assert saved == str(out_png)
    assert seen_timeouts == [browser_use_shot.LOSSLESS_PNG_DEADLINE_S]
    assert browser_use_shot.LOSSLESS_PNG_DEADLINE_S == 30.0
    assert out_png.read_bytes() == raw
    with Image.open(out_png) as img:
        assert img.size == (WIDTH, HEIGHT)
        px = img.load()
        for coord, rgb in markers.items():
            assert px[coord] == rgb

    # On PNG TimeoutError under lossless mode, fail loudly instead of falling back to JPEG.
    called_formats: list[str] = []

    def timeout_cdp(method, **kwargs):
        called_formats.append(kwargs.get("format"))
        raise TimeoutError("timed out")

    capture_timeout = browser_use_shot.make_capture_screenshot(timeout_cdp, lambda: {"targetId": "t1"})
    with pytest.raises(RuntimeError, match="lossless PNG timed out"):
        capture_timeout(str(tmp_path / "timeout.png"))
    assert called_formats == ["png"]

    with pytest.raises(RuntimeError, match="refused lossy JPEG fallback"):
        browser_use_shot._write_shot(b"\xff\xd8\xff", str(tmp_path / "fake.png"), "jpeg")


def test_cua_backend_and_capture_preserve_bit_exact_png(tmp_path, monkeypatch):
    from tools.computer_use import cua_backend, cua_backend_capture

    png_path = tmp_path / "cua.png"
    raw, markers = _make_deterministic_png(png_path)
    monkeypatch.setenv("HERMES_VISION_LOSSLESS", "1")

    assert cua_backend._computer_use_max_image_dimension() is None

    captured_calls: list[tuple[str, dict]] = []

    class _FakeMixin(cua_backend_capture._CaptureMixin):
        def __init__(self):
            self._active_window_id = "w1"
            self._session_id = "s1"
            self._session = SimpleNamespace(
                capabilities_discovered=True,
                _has_tool=lambda name: name == "screenshot",
            )

        def _gws_args(self):
            return {"window_id": "w1", "session": "s1"}

        def _call_capture_tool(self, name, args):
            captured_calls.append((name, dict(args)))
            return {
                "images": [base64.b64encode(raw).decode("ascii")],
                "image_mime_types": ["image/png"],
            }

    b64, mime, elems, _title = _FakeMixin()._capture_vision()
    assert captured_calls == [("screenshot", {"window_id": "w1", "format": "png", "session": "s1"})]
    assert elems == []
    assert mime == "image/png"
    decoded = base64.b64decode(b64)
    assert decoded == raw
    with Image.open(io.BytesIO(decoded)) as out:
        assert out.format == "PNG"
        assert out.size == (WIDTH, HEIGHT)
        px = out.load()
        for coord, rgb in markers.items():
            assert px[coord] == rgb


def test_turn_overflow_413_prefers_png_on_first_pass_when_lossless(monkeypatch):
    from agent import turn_overflow
    from agent.turn_retry_state import TurnRetryState

    seen_force_jpeg: list[bool] = []

    def fake_shrink(agent, msgs, **kwargs):
        seen_force_jpeg.append(kwargs["force_jpeg"])
        return False

    st = SimpleNamespace(
        agent=SimpleNamespace(_buffer_diagnostic_status=lambda _m: None),
        api_messages=[{"role": "user", "content": "hi"}],
        stopped=lambda _r: "stopped",
        done=lambda _m: "done",
    )
    retry = TurnRetryState()
    monkeypatch.setenv("HERMES_VISION_LOSSLESS", "1")
    with patch.object(turn_overflow, "compute_payload_image_target_bytes", return_value=1024), \
         patch.object(turn_overflow, "shrink_and_cache_image_parts", side_effect=fake_shrink), \
         patch.object(turn_overflow, "is_interrupt_requested", return_value=False):
        turn_overflow._try_shrink_413_images(st, retry, "413")
        turn_overflow._try_shrink_413_images(st, retry, "413")
    assert seen_force_jpeg == [False, True]

    seen_force_jpeg.clear()
    retry2 = TurnRetryState()
    monkeypatch.setenv("HERMES_VISION_LOSSLESS", "0")
    with patch.object(turn_overflow, "compute_payload_image_target_bytes", return_value=1024), \
         patch.object(turn_overflow, "shrink_and_cache_image_parts", side_effect=fake_shrink), \
         patch.object(turn_overflow, "is_interrupt_requested", return_value=False):
        turn_overflow._try_shrink_413_images(st, retry2, "413")
    assert seen_force_jpeg == [True]


def test_read_pool_process_max_supports_48_concurrent_agents():
    from persistence.sqlite._state import readpool

    assert readpool._READ_POOL_PROCESS_MAX >= 48
