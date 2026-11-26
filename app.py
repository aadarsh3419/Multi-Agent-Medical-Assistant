import asyncio
import os
import shutil
import uuid
import tempfile
from pathlib import Path
from typing import Any, Dict, Union, Optional, List
import glob
import json
import logging
import threading
import time
import traceback
from io import BytesIO

import httpx
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends, Request, Response, Cookie
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from google.api_core import exceptions as google_exceptions
from PIL import UnidentifiedImageError
from pydantic import BaseModel

import uvicorn
import requests
from werkzeug.utils import secure_filename

if os.name == "nt" and not shutil.which("ffmpeg"):
    local_app_data = os.getenv("LOCALAPPDATA")
    if local_app_data:
        winget_packages = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
        ffmpeg_binaries = winget_packages.glob(
            "Gyan.FFmpeg_*/ffmpeg-*/bin/ffmpeg.exe"
        )
        ffmpeg_path = next((path for path in ffmpeg_binaries if path.is_file()), None)
        if ffmpeg_path:
            os.environ["PATH"] = (
                str(ffmpeg_path.parent) + os.pathsep + os.environ.get("PATH", "")
            )

from pydub import AudioSegment
from elevenlabs.client import ElevenLabs

from config import Config
from agents.agent_decision import process_query
from risk.registry import REGISTRY as RISK_MODEL_REGISTRY


LOGGER = logging.getLogger(__name__)
config = Config()


app = FastAPI(title="Multi-Agent Medical Chatbot", version="2.0")
app.state.risk_model_registry = RISK_MODEL_REGISTRY


UPLOAD_FOLDER = "uploads/backend"
FRONTEND_UPLOAD_FOLDER = "uploads/frontend"
SKIN_LESION_OUTPUT = "uploads/skin_lesion_output"
SPEECH_DIR = "uploads/speech"
pending_validations: dict[str, str] = {}


for directory in [UPLOAD_FOLDER, FRONTEND_UPLOAD_FOLDER, SKIN_LESION_OUTPUT, SPEECH_DIR]:
    os.makedirs(directory, exist_ok=True)


app.mount("/data", StaticFiles(directory="data"), name="data")
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")
app.mount("/assets", StaticFiles(directory="assets"), name="assets")


templates = Jinja2Templates(directory="templates")


ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    """Check if file has an allowed extension"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def cleanup_old_audio():
    """Deletes all .mp3 files in the uploads/speech folder every 5 minutes."""
    while True:
        try:
            files = glob.glob(f"{SPEECH_DIR}/*.mp3")
            for file in files:
                os.remove(file)
            print("Cleaned up old speech files.")
        except Exception as e:
            print(f"Error during cleanup: {e}")
        time.sleep(300)


cleanup_thread = threading.Thread(target=cleanup_old_audio, daemon=True)
cleanup_thread.start()

class QueryRequest(BaseModel):
    query: str
    conversation_history: List = []

class SpeechRequest(BaseModel):
    text: str
    voice_id: Optional[str] = None


class ProviderRequestError(Exception):
    """Structured upstream/processing failure for chat and image upload endpoints."""

    def __init__(self, status_code: int, error_type: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.message = message


def _extract_provider_detail(payload: Any) -> str:
    """Extract a concise human-readable error description from a provider payload."""
    if payload is None:
        return ""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", errors="replace")
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("{") or text.startswith("["):
            try:
                return _extract_provider_detail(json.loads(text))
            except ValueError:
                return text
        return text
    if isinstance(payload, dict):
        detail = payload.get("detail")
        if detail is not None:
            extracted = _extract_provider_detail(detail)
            status = payload.get("status")
            code = payload.get("code")
            parts = [str(p) for p in (status, code, extracted) if p]
            return " - ".join(dict.fromkeys(parts))
        parts = []
        for key in ("status", "code", "type", "message", "error"):
            value = payload.get(key)
            if isinstance(value, (dict, list)):
                nested = _extract_provider_detail(value)
                if nested:
                    parts.append(nested)
            elif value:
                parts.append(str(value))
        return " - ".join(dict.fromkeys(parts)) if parts else str(payload)
    if isinstance(payload, list):
        return "; ".join(filter(None, (_extract_provider_detail(item) for item in payload)))
    return str(payload)


def _format_detail_suffix(detail: str, max_len: int = 220) -> str:
    cleaned = " ".join(detail.split())
    if not cleaned:
        return ""
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return f" Details: {cleaned}"


def _speech_provider_failure(
    status_code: int,
    operation: str,
    detail: str = "",
) -> JSONResponse:
    """Map an ElevenLabs HTTP failure into a specific error category and response."""
    lower = detail.lower()
    suffix = _format_detail_suffix(detail)

    rate_keywords = (
        "quota",
        "rate_limit",
        "rate limit",
        "too many requests",
        "too_many_concurrent_requests",
        "credit",
        "character_limit",
        "billing",
        "insufficient_funds",
        "limit_reached",
    )
    credential_keywords = (
        "unauthorized",
        "unauthenticated",
        "authentication_error",
        "invalid_api_key",
        "api_key",
        "api key",
        "missing_permissions",
        "permission",
        "credential",
        "forbidden",
    )
    audio_keywords = (
        "audio",
        "format",
        "codec",
        "mime",
        "corrupt",
        "decode",
        "sample_rate",
        "bit_rate",
        "duration",
        "too_short",
        "invalid_file",
        "unsupported_media",
        "unable_to_decode",
    )
    voice_model_keywords = (
        "voice",
        "model",
        "speaker",
        "not_found",
        "not found",
    )

    if status_code in (402, 429) or any(word in lower for word in rate_keywords):
        error_type = "rate_quota"
        response_status = status_code if status_code in (402, 429) else 429
        message = (
            f"ElevenLabs quota or rate limit was reached (HTTP {status_code}). "
            f"Check account credits and rate limits.{suffix}"
        )
    elif status_code in (401, 403) or any(word in lower for word in credential_keywords):
        error_type = "credential"
        response_status = 502
        message = (
            f"ElevenLabs rejected the credentials or account permission (HTTP {status_code}). "
            f"Check ELEVEN_LABS_API_KEY and account access.{suffix}"
        )
    elif status_code == 415 or any(word in lower for word in audio_keywords):
        error_type = "audio_format"
        response_status = 415
        message = (
            f"ElevenLabs rejected the audio format or recording (HTTP {status_code}). "
            f"Use a valid WebM, MP4/M4A, OGG, WAV, or MP3 recording.{suffix}"
        )
    elif status_code == 404 or any(word in lower for word in voice_model_keywords):
        error_type = "voice_model"
        response_status = 502
        message = (
            f"ElevenLabs could not find or use the configured voice or model (HTTP {status_code}). "
            f"Check the voice ID and model configuration.{suffix}"
        )
    elif status_code in (400, 422):
        if operation == "voice generation":
            error_type = "voice_model"
            response_status = 422
            message = (
                f"ElevenLabs rejected the voice or model parameters for {operation} (HTTP {status_code}). "
                f"Check the voice ID and model configuration.{suffix}"
            )
        else:
            error_type = "audio_format"
            response_status = 422
            message = (
                f"ElevenLabs rejected the audio or transcription request (HTTP {status_code}). "
                f"Check the audio format and transcription model configuration.{suffix}"
            )
    elif status_code >= 500:
        error_type = "provider"
        response_status = 503
        message = f"ElevenLabs is temporarily unavailable (HTTP {status_code}). Try again later.{suffix}"
    else:
        error_type = "provider"
        response_status = 502
        message = f"ElevenLabs {operation} failed (HTTP {status_code}).{suffix}"

    return JSONResponse(
        status_code=response_status,
        content={"error_type": error_type, "error": message},
    )


def _exception_status_and_detail(exc: Exception) -> tuple[Optional[int], str]:
    candidates = (exc, getattr(exc, "response", None))
    status_code = None
    for candidate in candidates:
        value = getattr(candidate, "status_code", None)
        if value is None:
            value = getattr(candidate, "status", None)
        try:
            if value is not None:
                status_code = int(value)
                break
        except (TypeError, ValueError):
            continue

    detail = ""
    for candidate in candidates:
        if candidate is None:
            continue
        body = getattr(candidate, "body", None)
        if body is not None:
            detail = _extract_provider_detail(body)
            if detail:
                break
        json_fn = getattr(candidate, "json", None)
        if callable(json_fn):
            try:
                detail = _extract_provider_detail(json_fn())
                if detail:
                    break
            except Exception:
                pass
        text = getattr(candidate, "text", None)
        if text:
            detail = _extract_provider_detail(text)
            if detail:
                break

    return status_code, detail


def _iter_exception_chain(exc: BaseException):
    seen = set()
    stack: List[BaseException] = [exc]
    while stack:
        current = stack.pop(0)
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        for attr in ("__cause__", "__context__"):
            nxt = getattr(current, attr, None)
            if isinstance(nxt, BaseException):
                stack.append(nxt)
        last_attempt = getattr(current, "last_attempt", None)
        if last_attempt is not None:
            exc_fn = getattr(last_attempt, "exception", None)
            if callable(exc_fn):
                try:
                    inner = exc_fn()
                    if isinstance(inner, BaseException):
                        stack.append(inner)
                except Exception:
                    pass


def _classify_gemini_error(exc: Exception, context: str = "request") -> tuple[int, str, str]:
    """Classify Gemini/upload exceptions into rate/quota, credential, model, format, or network."""
    chain = list(_iter_exception_chain(exc))
    leaf = chain[-1]
    leaf_text = str(leaf)
    # Exclude the generic outer wrapper prefix ("... failed or timed out:") from timeout matching.
    detail_texts = [
        str(item).replace("failed or timed out:", "failed:")
        for item in chain
    ]
    lower = " ".join(text for text in detail_texts if text).lower()
    codes = {
        getattr(item, "code", None) or getattr(item, "status_code", None)
        for item in chain
    }

    if (
        any(isinstance(item, (google_exceptions.ResourceExhausted, google_exceptions.TooManyRequests)) for item in chain)
        or 429 in codes
        or any(tok in lower for tok in ("429", "resource_exhausted", "resource exhausted", "quota", "rate limit", "rate_limit", "too many requests"))
    ):
        return (
            429,
            "rate_quota",
            "Gemini quota or rate limit was reached. Check your Google AI quota and rate limits, then try again later.",
        )

    if (
        any(
            isinstance(
                item,
                (
                    google_exceptions.Unauthenticated,
                    google_exceptions.Unauthorized,
                    google_exceptions.PermissionDenied,
                    google_exceptions.Forbidden,
                ),
            )
            for item in chain
        )
        or 401 in codes
        or 403 in codes
        or any(
            tok in lower
            for tok in (
                "api_key_invalid",
                "api key not valid",
                "invalid api key",
                "unauthenticated",
                "permission_denied",
                "permission denied",
                "unauthorized",
                "forbidden",
                "status: 401",
                "status: 403",
                "http 401",
                "http 403",
            )
        )
    ):
        return (
            502,
            "credential",
            "Gemini rejected the credentials or account permission. Check GOOGLE_API_KEY and API access.",
        )

    if (
        any(isinstance(item, UnidentifiedImageError) for item in chain)
        or any(
            tok in lower
            for tok in (
                "unsupported risk image format",
                "could not decode skin lesion image",
                "cannot identify image file",
                "pdf text could not be extracted",
            )
        )
        or (
            any(isinstance(item, (google_exceptions.InvalidArgument, google_exceptions.BadRequest)) for item in chain)
            and any(tok in lower for tok in ("image", "mime", "format", "decode", "corrupt", "unable to process input", "unsupported"))
            and "model" not in lower
        )
    ):
        return (
            415,
            "image_format",
            "The uploaded image or document format could not be processed. Upload a valid PNG, JPG, JPEG, WebP, or PDF file.",
        )

    if (
        any(isinstance(item, google_exceptions.NotFound) for item in chain)
        or 404 in codes
        or any(tok in lower for tok in ("model_not_found", "not supported for generatecontent", "models/", "invalid model", "unsupported model"))
        or (
            any(isinstance(item, (google_exceptions.InvalidArgument, google_exceptions.BadRequest)) for item in chain)
            and "model" in lower
        )
    ):
        return (
            502,
            "model",
            "Gemini could not find or use the configured model. Check LLM_MODEL in config.py.",
        )

    if (
        any(
            isinstance(
                item,
                (
                    TimeoutError,
                    asyncio.TimeoutError,
                    google_exceptions.DeadlineExceeded,
                    google_exceptions.GatewayTimeout,
                    httpx.TimeoutException,
                    requests.Timeout,
                ),
            )
            for item in chain
        )
        or any(tok in lower for tok in ("deadline exceeded", "deadline_exceeded", "timed out", "timeout"))
    ):
        return (
            504,
            "network",
            f"Timed out while contacting Gemini for {context}. Check your network connection and try again.",
        )

    if (
        any(
            isinstance(
                item,
                (
                    google_exceptions.ServiceUnavailable,
                    ConnectionError,
                    httpx.RequestError,
                    requests.RequestException,
                ),
            )
            or (isinstance(item, OSError) and not isinstance(item, UnidentifiedImageError))
            for item in chain
        )
        or 503 in codes
        or any(
            tok in lower
            for tok in (
                "service unavailable",
                "service_unavailable",
                "connection",
                "connecterror",
                "name resolution",
                "dns",
                "socket",
                "network",
                "transport",
                "ssl",
                "reset by peer",
                "broken pipe",
                "status: 503",
                "http 503",
            )
        )
    ):
        return (
            503,
            "network",
            f"Network error while contacting Gemini for {context}. Check your network connection and try again.",
        )

    if "no health values could be read" in lower:
        return (422, "extraction", leaf_text or str(exc))

    return (
        502,
        "provider",
        f"The AI service could not complete this {context} ({type(leaf).__name__}).",
    )


class RiskRequest(BaseModel):
    text: str


async def run_agent_query(query: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(process_query, query),
            timeout=60,
        )
    except TimeoutError as exc:
        raise ProviderRequestError(
            504,
            "network",
            "Timed out while contacting the AI service. Check your network connection and try again.",
        ) from exc
    except Exception as exc:
        traceback.print_exc()
        status_code, error_type, message = _classify_gemini_error(exc, context="AI request")
        raise ProviderRequestError(status_code, error_type, message) from exc


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the main HTML page"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/health")
def health_check():
    """Health check endpoint for Docker health checks"""
    return {"status": "healthy"}


@app.post("/api/risk")
async def assess_risk(request: RiskRequest):
    """Extract health values from text and run the four risk models."""
    try:
        from risk.extractor import extract_features
        from risk.service import RiskService
        from risk.explain import what_if, build_explanation

        features = await asyncio.to_thread(extract_features, request.text)
        payload = RiskService().run(features)
        payload["what_if"] = what_if(features, payload["models_ran"])
        payload["explanation"] = await asyncio.to_thread(build_explanation, payload)
        return {"status": "success", "features": features.model_dump(exclude_none=True), "risk": payload}
    except RuntimeError as exc:
        return JSONResponse(
            status_code=502,
            content={"status": "error", "response": str(exc)},
        )
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"status": "error", "response": f"Risk assessment failed: {type(exc).__name__}: {exc}"},
        )


@app.post("/api/risk/upload")
async def assess_risk_upload(file: UploadFile = File(...)):
    """Extract health values from an uploaded PDF or lab-image file."""
    suffix = (Path(file.filename or "").suffix.lower())
    if suffix not in {".pdf", ".png", ".jpg", ".jpeg", ".webp"}:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error_type": "file_format", "response": "Supported types: PDF, PNG, JPG, JPEG, WebP"},
        )
    if file.size is not None and file.size > config.api.max_image_upload_size * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content={"status": "error", "error_type": "file_format", "response": "Uploaded file is too large"},
        )
    file_content = await file.read()
    if len(file_content) > config.api.max_image_upload_size * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content={"status": "error", "error_type": "file_format", "response": "Uploaded file is too large"},
        )
    if not file_content:
        return JSONResponse(
            status_code=400,
            content={"status": "error", "error_type": "file_format", "response": "Uploaded file is empty."},
        )
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(file_content)
            temp_path = temp_file.name
        from risk.file_processing import extract_from_upload
        from risk.service import RiskService
        from risk.explain import what_if, build_explanation, format_risk_response

        features = await asyncio.to_thread(extract_from_upload, temp_path)
        payload = RiskService().run(features)
        payload["what_if"] = what_if(features, payload["models_ran"])
        payload["explanation"] = await asyncio.to_thread(build_explanation, payload)
        return {
            "status": "success",
            "features": features.model_dump(exclude_none=True),
            "risk": payload,
            "response": format_risk_response(payload),
        }
    except Exception as exc:
        traceback.print_exc()
        status_code, error_type, message = _classify_gemini_error(exc, context="risk file upload")
        return JSONResponse(
            status_code=status_code,
            content={"status": "error", "error_type": error_type, "response": message},
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/chat")
async def chat(
    request: QueryRequest,
    response: Response,
    session_id: Optional[str] = Cookie(None)
):
    """Process user text query through the multi-agent system."""

    if not session_id:
        session_id = str(uuid.uuid4())

    try:
        response_data = await run_agent_query(request.query)
        response_text = response_data['messages'][-1].content
        if isinstance(response_text, list):
            from risk.explain import normalize_text_content

            response_text = normalize_text_content(response_text)


        response.set_cookie(key="session_id", value=session_id)


        result = {
            "status": "success",
            "response": response_text,
            "agent": response_data["agent_name"]
        }


        if response_data["agent_name"] == "SKIN_LESION_AGENT, HUMAN_VALIDATION":
            segmentation_path = os.path.join(SKIN_LESION_OUTPUT, "segmentation_plot.png")
            if os.path.exists(segmentation_path):
                result["result_image"] = f"/uploads/skin_lesion_output/segmentation_plot.png"
            else:
                print("Skin Lesion Output path does not exist.")

        return result
    except ProviderRequestError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/upload")
async def upload_image(
    response: Response,
    image: UploadFile = File(...),
    text: str = Form(""),
    session_id: Optional[str] = Cookie(None)
):
    """Process medical image uploads with optional text input."""

    if not allowed_file(image.filename):
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "agent": "System",
                "error_type": "image_format",
                "response": "Unsupported file type. Allowed formats: PNG, JPG, JPEG",
            }
        )


    file_content = await image.read()
    if len(file_content) > config.api.max_image_upload_size * 1024 * 1024:
        return JSONResponse(
            status_code=413,
            content={
                "status": "error",
                "agent": "System",
                "error_type": "image_format",
                "response": f"File too large. Maximum size allowed: {config.api.max_image_upload_size}MB",
            }
        )
    if not file_content:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "agent": "System",
                "error_type": "image_format",
                "response": "Uploaded image file is empty.",
                "detail": "Uploaded image file is empty.",
            }
        )


    if not session_id:
        session_id = str(uuid.uuid4())


    filename = secure_filename(f"{uuid.uuid4()}_{image.filename}")
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    with open(file_path, "wb") as f:
        f.write(file_content)

    try:
        query = {"text": text, "image": file_path}
        response_data = await run_agent_query(query)
        response_text = response_data['messages'][-1].content
        if isinstance(response_text, list):
            from risk.explain import normalize_text_content

            response_text = normalize_text_content(response_text)


        response.set_cookie(key="session_id", value=session_id)


        result = {
            "status": "success",
            "response": response_text,
            "agent": response_data["agent_name"]
        }
        if response_data["agent_name"].endswith(", HUMAN_VALIDATION"):
            pending_validations[session_id] = response_text


        if response_data["agent_name"] == "SKIN_LESION_AGENT, HUMAN_VALIDATION":
            segmentation_path = os.path.join(SKIN_LESION_OUTPUT, "segmentation_plot.png")
            if os.path.exists(segmentation_path):
                result["result_image"] = f"/uploads/skin_lesion_output/segmentation_plot.png"
            else:
                print("Skin Lesion Output path does not exist.")

        return result
    except ProviderRequestError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "status": "error",
                "agent": "System",
                "error_type": exc.error_type,
                "response": exc.message,
                "detail": exc.message,
            },
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(file_path):
            try:
                os.remove(file_path)
            except OSError as cleanup_error:
                print(f"Failed to remove temporary upload: {type(cleanup_error).__name__}")

@app.post("/validate")
def validate_medical_output(
    response: Response,
    validation_result: str = Form(...),
    comments: Optional[str] = Form(None),
    session_id: Optional[str] = Cookie(None)
):
    """Handle human validation for medical AI outputs."""

    if not session_id:
        session_id = str(uuid.uuid4())

    try:

        response.set_cookie(key="session_id", value=session_id)

        pending_response = pending_validations.pop(session_id, None)
        if pending_response is None:
            raise HTTPException(
                status_code=409,
                detail="There is no pending medical result to validate.",
            )

        if validation_result.lower() == 'yes':
            return {
                "status": "validated",
                "message": "**Output confirmed by human validator:**",
                "response": pending_response
            }
        else:
            return {
                "status": "rejected",
                "comments": comments,
                "message": "**Output requires further review:**",
                "response": pending_response
            }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe")
async def transcribe_audio(audio: UploadFile = File(...)):
    """Endpoint to transcribe speech using ElevenLabs API"""
    if not config.speech.eleven_labs_api_key:
        return JSONResponse(
            status_code=503,
            content={
                "error_type": "credential",
                "error": "Speech recognition is not configured. Check the ElevenLabs API key.",
            }
        )
    suffix = Path(audio.filename or "").suffix.lower()
    if suffix not in {".webm", ".m4a", ".mp4", ".ogg", ".wav", ".mp3"}:
        return JSONResponse(
            status_code=415,
            content={
                "error_type": "audio_format",
                "error": "Unsupported recording format. Record audio as WebM, MP4/M4A, OGG, WAV, or MP3.",
            }
        )

    temp_paths = []
    try:
        os.makedirs(SPEECH_DIR, exist_ok=True)
        temp_audio = str(Path(SPEECH_DIR) / f"speech_{uuid.uuid4()}{suffix}")
        temp_paths.append(temp_audio)
        audio_content = await audio.read()
        with open(temp_audio, "wb") as f:
            f.write(audio_content)
        file_size = os.path.getsize(temp_audio)
        if file_size == 0:
            return JSONResponse(
                status_code=400,
                content={"error_type": "audio_format", "error": "Received empty audio file"}
            )

        mp3_path = str(Path(SPEECH_DIR) / f"speech_{uuid.uuid4()}.mp3")
        temp_paths.append(mp3_path)
        try:
            audio_segment = AudioSegment.from_file(temp_audio)
            audio_segment.export(mp3_path, format="mp3")
        except Exception:
            LOGGER.exception("Could not decode or convert uploaded speech audio")
            return JSONResponse(
                status_code=415,
                content={
                    "error_type": "audio_format",
                    "error": (
                        "The recording could not be decoded as valid audio. Check the audio format "
                        "and FFmpeg installation, then try recording again."
                    )
                },
            )

        with open(mp3_path, "rb") as mp3_file:
            audio_data = mp3_file.read()

        speech_client = ElevenLabs(
            api_key=config.speech.eleven_labs_api_key,
            timeout=15,
        )
        transcription = speech_client.speech_to_text.convert(
            file=audio_data,
            model_id="scribe_v1",
            tag_audio_events=True,
            language_code="eng",
            diarize=True,
        )
        transcript = getattr(transcription, "text", None)
        if transcript:
            return {"transcript": transcript}
        return JSONResponse(
            status_code=502,
            content={
                "error_type": "provider",
                "error": "ElevenLabs returned an empty transcript. Try speaking more clearly.",
            }
        )
    except Exception as exc:
        status_code, detail = _exception_status_and_detail(exc)
        if status_code is not None:
            LOGGER.warning("ElevenLabs transcription failed with HTTP %s: %s", status_code, detail)
            return _speech_provider_failure(status_code, "transcription", detail=detail)
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, requests.Timeout)):
            LOGGER.exception("ElevenLabs transcription timed out")
            return JSONResponse(
                status_code=504,
                content={
                    "error_type": "network",
                    "error": "Speech transcription timed out while contacting ElevenLabs. Check your network connection and try again.",
                },
            )
        if isinstance(exc, (httpx.RequestError, requests.RequestException, ConnectionError, OSError)):
            LOGGER.exception("Network error contacting ElevenLabs for transcription (%s)", type(exc).__name__)
            return JSONResponse(
                status_code=503,
                content={
                    "error_type": "network",
                    "error": (
                        f"Network error while contacting ElevenLabs for transcription ({type(exc).__name__}). "
                        "Check your network connection and try again."
                    ),
                },
            )
        LOGGER.exception("Speech transcription failed (%s)", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error_type": "server",
                "error": f"Unexpected speech transcription failure ({type(exc).__name__}).",
            }
        )
    finally:
        for temp_path in temp_paths:
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            except OSError:
                LOGGER.warning("Could not remove temporary speech file: %s", temp_path)

@app.post("/generate-speech")
async def generate_speech(request: SpeechRequest):
    """Endpoint to generate speech using ElevenLabs API"""
    if not config.speech.eleven_labs_api_key:
        return JSONResponse(
            status_code=503,
            content={
                "error_type": "credential",
                "error": "Voice generation is not configured. Check the ElevenLabs API key.",
            }
        )
    try:
        text = request.text.strip()
        selected_voice_id = (request.voice_id or config.speech.eleven_labs_voice_id or "").strip()

        if not text:
            return JSONResponse(
                status_code=400,
                content={"error_type": "validation", "error": "Text is required"}
            )
        if not selected_voice_id:
            return JSONResponse(
                status_code=400,
                content={"error_type": "voice_model", "error": "ElevenLabs voice ID is not configured."}
            )


        elevenlabs_url = f"https://api.elevenlabs.io/v1/text-to-speech/{selected_voice_id}/stream"
        headers = {
            "Accept": "audio/mpeg",
            "Content-Type": "application/json",
            "xi-api-key": config.speech.eleven_labs_api_key
        }
        payload = {
            "text": text,
            "model_id": "eleven_monolingual_v1",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.5
            }
        }


        response = requests.post(
            elevenlabs_url,
            headers=headers,
            json=payload,
            timeout=(5, 15),
        )

        if response.status_code != 200:
            _, detail = _exception_status_and_detail(response)
            LOGGER.warning("ElevenLabs voice generation failed with HTTP %s: %s", response.status_code, detail)
            return _speech_provider_failure(response.status_code, "voice generation", detail=detail)
        if not response.content:
            LOGGER.warning("ElevenLabs returned an empty audio response")
            return JSONResponse(
                status_code=502,
                content={
                    "error_type": "provider",
                    "error": "ElevenLabs returned no audio. Check the voice configuration and try again.",
                }
            )


        os.makedirs(SPEECH_DIR, exist_ok=True)
        temp_audio_path = str(Path(SPEECH_DIR) / f"{uuid.uuid4()}.mp3")
        with open(temp_audio_path, "wb") as f:
            f.write(response.content)


        return FileResponse(
            path=temp_audio_path,
            media_type="audio/mpeg",
            filename="generated_speech.mp3"
        )

    except requests.Timeout:
        LOGGER.exception("ElevenLabs voice generation timed out")
        return JSONResponse(
            status_code=504,
            content={
                "error_type": "network",
                "error": "Voice generation timed out while contacting ElevenLabs. Check your network connection and try again.",
            }
        )
    except requests.RequestException as exc:
        LOGGER.exception("Could not connect to ElevenLabs for voice generation")
        return JSONResponse(
            status_code=503,
            content={
                "error_type": "network",
                "error": (
                    f"Could not connect to ElevenLabs for voice generation ({type(exc).__name__}). "
                    "Check your network connection and try again."
                ),
            }
        )
    except Exception as exc:
        LOGGER.exception("Unexpected voice generation failure (%s)", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Voice generation failed.") from exc


@app.exception_handler(413)
async def request_entity_too_large(request, exc):
    return JSONResponse(
        status_code=413,
        content={
            "status": "error",
            "agent": "System",
            "response": f"File too large. Maximum size allowed: {config.api.max_image_upload_size}MB"
        }
    )

if __name__ == "__main__":
    uvicorn.run(app, host=config.api.host, port=config.api.port)