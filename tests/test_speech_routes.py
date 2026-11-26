import httpx
import requests
from fastapi.testclient import TestClient


class _MockAudioSegment:
    @staticmethod
    def from_file(_path):
        class Segment:
            @staticmethod
            def export(path, format):
                assert format == "mp3"
                with open(path, "wb") as audio_file:
                    audio_file.write(b"mock mp3")

        return Segment()


def test_generate_speech_reports_provider_rate_limit(monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module.config.speech, "eleven_labs_api_key", "test-key")
    monkeypatch.setattr(
        app_module.requests,
        "post",
        lambda *_args, **_kwargs: type(
            "ProviderResponse", (), {"status_code": 429, "content": b"", "text": ""}
        )(),
    )

    with TestClient(app_module.app) as client:
        response = client.post("/generate-speech", json={"text": "Test voice response"})

    assert response.status_code == 429
    assert response.json()["error_type"] == "rate_quota"
    assert "quota or rate limit" in response.json()["error"]


def test_generate_speech_distinguishes_credential_voice_format_and_network(monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module.config.speech, "eleven_labs_api_key", "test-key")

    with TestClient(app_module.app) as client:
        # Credential / permission error
        monkeypatch.setattr(
            app_module.requests,
            "post",
            lambda *_args, **_kwargs: type(
                "ProviderResponse",
                (),
                {
                    "status_code": 401,
                    "content": b"",
                    "json": lambda self: {
                        "detail": {
                            "status": "missing_permissions",
                            "message": "Missing text_to_speech permission",
                        }
                    },
                },
            )(),
        )
        cred_resp = client.post("/generate-speech", json={"text": "Hello"})
        assert cred_resp.status_code == 502
        assert cred_resp.json()["error_type"] == "credential"
        assert "credentials or account permission" in cred_resp.json()["error"]

        # Voice / model error
        monkeypatch.setattr(
            app_module.requests,
            "post",
            lambda *_args, **_kwargs: type(
                "ProviderResponse",
                (),
                {
                    "status_code": 404,
                    "content": b"",
                    "json": lambda self: {
                        "detail": {"status": "voice_not_found", "message": "Voice ID not found"}
                    },
                },
            )(),
        )
        voice_resp = client.post("/generate-speech", json={"text": "Hello", "voice_id": "bad-voice"})
        assert voice_resp.status_code == 502
        assert voice_resp.json()["error_type"] == "voice_model"
        assert "voice or model" in voice_resp.json()["error"].lower()

        # Audio-format error from provider
        monkeypatch.setattr(
            app_module.requests,
            "post",
            lambda *_args, **_kwargs: type(
                "ProviderResponse",
                (),
                {
                    "status_code": 400,
                    "content": b"",
                    "json": lambda self: {
                        "detail": {"message": "Invalid output audio format requested"}
                    },
                },
            )(),
        )
        fmt_resp = client.post("/generate-speech", json={"text": "Hello"})
        assert fmt_resp.status_code == 415
        assert fmt_resp.json()["error_type"] == "audio_format"
        assert "audio format" in fmt_resp.json()["error"].lower()

        # Network timeout
        def raise_timeout(*_args, **_kwargs):
            raise requests.Timeout("timed out")

        monkeypatch.setattr(app_module.requests, "post", raise_timeout)
        timeout_resp = client.post("/generate-speech", json={"text": "Hello"})
        assert timeout_resp.status_code == 504
        assert timeout_resp.json()["error_type"] == "network"
        assert "timed out" in timeout_resp.json()["error"].lower()

        # Network connection failure
        def raise_connect(*_args, **_kwargs):
            raise requests.ConnectionError("dns failure")

        monkeypatch.setattr(app_module.requests, "post", raise_connect)
        net_resp = client.post("/generate-speech", json={"text": "Hello"})
        assert net_resp.status_code == 503
        assert net_resp.json()["error_type"] == "network"
        assert "network" in net_resp.json()["error"].lower()


def test_transcription_reports_missing_api_key(monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module.config.speech, "eleven_labs_api_key", None)
    with TestClient(app_module.app) as client:
        response = client.post(
            "/transcribe",
            files={"audio": ("recording.webm", b"mock audio", "audio/webm")},
        )

    assert response.status_code == 503
    assert response.json()["error_type"] == "credential"
    assert "not configured" in response.json()["error"]


def test_transcription_reports_provider_rate_limit_and_cleans_audio(tmp_path, monkeypatch):
    import app as app_module

    class RateLimitError(Exception):
        status_code = 429

    class MockSpeechClient:
        @property
        def speech_to_text(self):
            class SpeechToText:
                @staticmethod
                def convert(**_kwargs):
                    raise RateLimitError("provider rate limit")

            return SpeechToText()

    monkeypatch.setattr(app_module.config.speech, "eleven_labs_api_key", "test-key")
    monkeypatch.setattr(app_module, "SPEECH_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "AudioSegment", _MockAudioSegment)
    monkeypatch.setattr(app_module, "ElevenLabs", lambda **_kwargs: MockSpeechClient())

    with TestClient(app_module.app) as client:
        response = client.post(
            "/transcribe",
            files={"audio": ("recording.webm", b"mock webm", "audio/webm")},
        )

    assert response.status_code == 429
    assert response.json()["error_type"] == "rate_quota"
    assert "quota or rate limit" in response.json()["error"]
    assert list(tmp_path.iterdir()) == []


def test_transcription_distinguishes_credential_model_format_and_network(tmp_path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module.config.speech, "eleven_labs_api_key", "test-key")
    monkeypatch.setattr(app_module, "SPEECH_DIR", str(tmp_path))
    monkeypatch.setattr(app_module, "AudioSegment", _MockAudioSegment)

    def make_client(exc_factory):
        class MockSpeechClient:
            @property
            def speech_to_text(self):
                class SpeechToText:
                    @staticmethod
                    def convert(**_kwargs):
                        raise exc_factory()

                return SpeechToText()

        return lambda **_kwargs: MockSpeechClient()

    with TestClient(app_module.app) as client:
        # Unsupported file extension -> audio_format
        bad_ext = client.post(
            "/transcribe",
            files={"audio": ("recording.txt", b"not audio", "text/plain")},
        )
        assert bad_ext.status_code == 415
        assert bad_ext.json()["error_type"] == "audio_format"

        # Empty file -> audio_format
        empty_audio = client.post(
            "/transcribe",
            files={"audio": ("recording.wav", b"", "audio/wav")},
        )
        assert empty_audio.status_code == 400
        assert empty_audio.json()["error_type"] == "audio_format"

        # Credential error from provider
        class AuthError(Exception):
            status_code = 401
            body = {"detail": {"status": "missing_permissions", "message": "Missing speech_to_text"}}

        monkeypatch.setattr(app_module, "ElevenLabs", make_client(AuthError))
        cred_resp = client.post(
            "/transcribe",
            files={"audio": ("recording.wav", b"mock wav", "audio/wav")},
        )
        assert cred_resp.status_code == 502
        assert cred_resp.json()["error_type"] == "credential"

        # Model error from provider
        class ModelError(Exception):
            status_code = 422
            body = {"detail": {"status": "model_not_found", "message": "Unknown model_id"}}

        monkeypatch.setattr(app_module, "ElevenLabs", make_client(ModelError))
        model_resp = client.post(
            "/transcribe",
            files={"audio": ("recording.wav", b"mock wav", "audio/wav")},
        )
        assert model_resp.status_code == 502
        assert model_resp.json()["error_type"] == "voice_model"

        # Audio-format error from provider
        class FormatError(Exception):
            status_code = 400
            body = {"detail": {"status": "invalid_audio", "message": "Corrupt audio stream"}}

        monkeypatch.setattr(app_module, "ElevenLabs", make_client(FormatError))
        fmt_resp = client.post(
            "/transcribe",
            files={"audio": ("recording.wav", b"mock wav", "audio/wav")},
        )
        assert fmt_resp.status_code == 415
        assert fmt_resp.json()["error_type"] == "audio_format"

        # Network timeout from httpx
        monkeypatch.setattr(
            app_module,
            "ElevenLabs",
            make_client(lambda: httpx.ReadTimeout("read timed out")),
        )
        timeout_resp = client.post(
            "/transcribe",
            files={"audio": ("recording.wav", b"mock wav", "audio/wav")},
        )
        assert timeout_resp.status_code == 504
        assert timeout_resp.json()["error_type"] == "network"

        # Network connection error from httpx
        monkeypatch.setattr(
            app_module,
            "ElevenLabs",
            make_client(lambda: httpx.RemoteProtocolError("server disconnected")),
        )
        net_resp = client.post(
            "/transcribe",
            files={"audio": ("recording.wav", b"mock wav", "audio/wav")},
        )
        assert net_resp.status_code == 503
        assert net_resp.json()["error_type"] == "network"
        assert "credential" not in net_resp.json()["error"].lower()
        assert "quota" not in net_resp.json()["error"].lower()

    assert list(tmp_path.iterdir()) == []
