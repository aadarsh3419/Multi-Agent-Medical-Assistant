from fastapi.testclient import TestClient
from google.api_core import exceptions as google_exceptions
from PIL import UnidentifiedImageError


def test_upload_distinguishes_quota_credential_model_format_and_network(monkeypatch):
    import app as app_module

    with TestClient(app_module.app) as client:
        # Unsupported image extension
        bad_ext = client.post(
            "/upload",
            files={"image": ("report.txt", b"not an image", "text/plain")},
            data={"text": ""},
        )
        assert bad_ext.status_code == 400
        assert bad_ext.json()["error_type"] == "image_format"

        # Empty image file
        empty_img = client.post(
            "/upload",
            files={"image": ("scan.png", b"", "image/png")},
            data={"text": ""},
        )
        assert empty_img.status_code == 400
        assert empty_img.json()["error_type"] == "image_format"

        # Rate / quota error
        def raise_quota(_query):
            raise google_exceptions.ResourceExhausted("429 Quota exceeded")

        monkeypatch.setattr(app_module, "process_query", raise_quota)
        quota_resp = client.post(
            "/upload",
            files={"image": ("scan.png", b"png-bytes", "image/png")},
            data={"text": ""},
        )
        assert quota_resp.status_code == 429
        assert quota_resp.json()["error_type"] == "rate_quota"
        assert "quota or rate limit" in quota_resp.json()["response"].lower()

        # Credential error
        def raise_auth(_query):
            raise google_exceptions.PermissionDenied("API key not valid")

        monkeypatch.setattr(app_module, "process_query", raise_auth)
        cred_resp = client.post(
            "/upload",
            files={"image": ("scan.png", b"png-bytes", "image/png")},
            data={"text": ""},
        )
        assert cred_resp.status_code == 502
        assert cred_resp.json()["error_type"] == "credential"

        # Model error
        def raise_model(_query):
            raise google_exceptions.NotFound("models/gemini-bad is not found")

        monkeypatch.setattr(app_module, "process_query", raise_model)
        model_resp = client.post(
            "/upload",
            files={"image": ("scan.png", b"png-bytes", "image/png")},
            data={"text": ""},
        )
        assert model_resp.status_code == 502
        assert model_resp.json()["error_type"] == "model"

        # Corrupt / undecodable image format error
        def raise_bad_image(_query):
            raise UnidentifiedImageError("cannot identify image file")

        monkeypatch.setattr(app_module, "process_query", raise_bad_image)
        fmt_resp = client.post(
            "/upload",
            files={"image": ("scan.png", b"bad-bytes", "image/png")},
            data={"text": ""},
        )
        assert fmt_resp.status_code == 415
        assert fmt_resp.json()["error_type"] == "image_format"

        # Network timeout
        def raise_timeout(_query):
            raise google_exceptions.DeadlineExceeded("Deadline Exceeded")

        monkeypatch.setattr(app_module, "process_query", raise_timeout)
        timeout_resp = client.post(
            "/upload",
            files={"image": ("scan.png", b"png-bytes", "image/png")},
            data={"text": ""},
        )
        assert timeout_resp.status_code == 504
        assert timeout_resp.json()["error_type"] == "network"

        # Network service unavailable
        def raise_network(_query):
            raise google_exceptions.ServiceUnavailable("DNS connection failed")

        monkeypatch.setattr(app_module, "process_query", raise_network)
        net_resp = client.post(
            "/upload",
            files={"image": ("scan.png", b"png-bytes", "image/png")},
            data={"text": ""},
        )
        assert net_resp.status_code == 503
        assert net_resp.json()["error_type"] == "network"


def test_risk_upload_distinguishes_quota_credential_model_format_and_network(monkeypatch):
    import app as app_module

    def wrap_extractor_error(cause):
        def _fail(_path):
            try:
                raise cause
            except Exception as inner:
                raise RuntimeError(
                    f"Gemini image extraction failed or timed out: {type(inner).__name__}: {inner}"
                ) from inner

        return _fail

    with TestClient(app_module.app) as client:
        # Unsupported file extension
        bad_ext = client.post(
            "/api/risk/upload",
            files={"file": ("report.txt", b"not supported", "text/plain")},
        )
        assert bad_ext.status_code == 400
        assert bad_ext.json()["error_type"] == "file_format"

        # Empty file
        empty_file = client.post(
            "/api/risk/upload",
            files={"file": ("report.png", b"", "image/png")},
        )
        assert empty_file.status_code == 400
        assert empty_file.json()["error_type"] == "file_format"

        # Rate / quota error wrapped by extractor
        monkeypatch.setattr(
            "risk.file_processing.extract_from_upload",
            wrap_extractor_error(google_exceptions.ResourceExhausted("429 Resource exhausted")),
        )
        quota_resp = client.post(
            "/api/risk/upload",
            files={"file": ("report.png", b"png-bytes", "image/png")},
        )
        assert quota_resp.status_code == 429
        assert quota_resp.json()["error_type"] == "rate_quota"

        # Credential error wrapped by extractor
        monkeypatch.setattr(
            "risk.file_processing.extract_from_upload",
            wrap_extractor_error(google_exceptions.PermissionDenied("API key rejected")),
        )
        cred_resp = client.post(
            "/api/risk/upload",
            files={"file": ("report.png", b"png-bytes", "image/png")},
        )
        assert cred_resp.status_code == 502
        assert cred_resp.json()["error_type"] == "credential"

        # Model error wrapped by extractor (must NOT misclassify outer "timed out" wording)
        monkeypatch.setattr(
            "risk.file_processing.extract_from_upload",
            wrap_extractor_error(google_exceptions.NotFound("models/gemini-bad is not found")),
        )
        model_resp = client.post(
            "/api/risk/upload",
            files={"file": ("report.png", b"png-bytes", "image/png")},
        )
        assert model_resp.status_code == 502
        assert model_resp.json()["error_type"] == "model"

        # Provider image-format error wrapped by extractor
        monkeypatch.setattr(
            "risk.file_processing.extract_from_upload",
            wrap_extractor_error(google_exceptions.InvalidArgument("Unable to process input image format")),
        )
        fmt_resp = client.post(
            "/api/risk/upload",
            files={"file": ("report.png", b"bad-bytes", "image/png")},
        )
        assert fmt_resp.status_code == 415
        assert fmt_resp.json()["error_type"] == "image_format"

        # Network timeout wrapped by extractor
        monkeypatch.setattr(
            "risk.file_processing.extract_from_upload",
            wrap_extractor_error(google_exceptions.DeadlineExceeded("Deadline Exceeded")),
        )
        timeout_resp = client.post(
            "/api/risk/upload",
            files={"file": ("report.png", b"png-bytes", "image/png")},
        )
        assert timeout_resp.status_code == 504
        assert timeout_resp.json()["error_type"] == "network"

        # Network unavailability wrapped by extractor
        monkeypatch.setattr(
            "risk.file_processing.extract_from_upload",
            wrap_extractor_error(google_exceptions.ServiceUnavailable("Socket connection reset")),
        )
        net_resp = client.post(
            "/api/risk/upload",
            files={"file": ("report.png", b"png-bytes", "image/png")},
        )
        assert net_resp.status_code == 503
        assert net_resp.json()["error_type"] == "network"
