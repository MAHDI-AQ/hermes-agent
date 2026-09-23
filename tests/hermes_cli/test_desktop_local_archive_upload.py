"""Desktop uploads must reach an explicitly loopback STT endpoint intact."""

import asyncio
import base64
import hashlib
from pathlib import Path

import pytest
from fastapi import HTTPException
from hermes_cli.web_models import AudioTranscriptionRequest
from hermes_cli.web_routers import audio as audio_router
from hermes_cli.web_routers.audio import transcribe_audio_upload
from tools import transcription_tools as stt


def test_large_loopback_upload_reaches_provider_without_trimming(monkeypatch):
    # The old Desktop gateway rejected this before the local archive could save it.
    raw = b"voice" * ((26 * 1024 * 1024) // 5 + 1)
    expected = hashlib.sha256(raw).digest()
    seen = []
    config = {
        "provider": "openai", "cloud_trim_silence": True,
        "openai": {"base_url": "http://127.0.0.1:8001/v1", "model": "local-cpu-faster-whisper"},
    }
    monkeypatch.setattr(stt, "_load_stt_config", lambda: config)
    monkeypatch.setattr(stt, "_get_provider", lambda _config: "openai")

    def must_not_trim(*_args, **_kwargs):
        raise AssertionError("A loopback archive must receive the original raw recording")

    def dispatch(path, *_args, **_kwargs):
        data = Path(path).read_bytes()
        seen.append(hashlib.sha256(data).digest())
        return {"success": True, "transcript": "Original recording reached the archive", "provider": "openai"}

    monkeypatch.setattr(stt, "_trim_silence_for_cloud_stt", must_not_trim)
    monkeypatch.setattr(stt, "_dispatch_stt_provider", dispatch)
    payload = AudioTranscriptionRequest(
        data_url="data:audio/webm;base64," + base64.b64encode(raw).decode("ascii"),
        mime_type="audio/webm",
    )
    result = asyncio.run(transcribe_audio_upload(payload))
    assert result["ok"] and result["transcript"] == "Original recording reached the archive"
    assert seen == [expected]


def test_remote_openai_keeps_provider_size_guard(tmp_path, monkeypatch):
    recording = tmp_path / "recording.webm"
    recording.write_bytes(b"audio" * ((26 * 1024 * 1024) // 5 + 1))
    monkeypatch.setattr(stt, "_load_stt_config", lambda: {
        "provider": "openai", "openai": {"base_url": "https://api.openai.com/v1"},
    })
    monkeypatch.setattr(stt, "_get_provider", lambda _config: "openai")
    result = stt.transcribe_audio(str(recording))
    assert not result["success"]
    assert "File too large" in result["error"]


def test_encoded_size_is_rejected_before_decoding(monkeypatch):
    monkeypatch.setattr(audio_router, "_MAX_TRANSCRIPTION_UPLOAD_BYTES", 8)
    payload = AudioTranscriptionRequest(
        data_url="data:audio/webm;base64," + base64.b64encode(b"a" * 12).decode("ascii"),
        mime_type="audio/webm",
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(transcribe_audio_upload(payload))
    assert exc.value.status_code == 413
