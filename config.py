"""Application configuration and shared logging setup.

Secrets are read from the process environment or a local .env file. The
template contains no real credentials and should be copied to .env locally.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent
# Load project-local secrets while preserving values already supplied by the shell.
load_dotenv(PROJECT_ROOT / ".env")


def _configure_logging() -> None:
    """Configure one consistent application log format."""
    # Normalize the environment setting and fall back safely for unknown names.
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


_configure_logging()
logger = logging.getLogger("air_written_system")


@dataclass(frozen=True)
class Settings:
    """Typed runtime settings, including database and AI service options."""

    # MySQL connection details and the webcam device selected by the user.
    mysql_host: str
    mysql_port: int
    mysql_user: str
    mysql_password: str
    mysql_database: str
    camera_index: int
    # Cloud AI configuration; the key is read only from local environment settings.
    dashscope_api_key: str
    dashscope_base_url: str
    dashscope_model: str
    ai_mode: str
    # Bound external request duration and biometric distance tolerance.
    request_timeout_seconds: float
    face_match_threshold: float


def get_settings() -> Settings:
    """Load settings and validate values that affect runtime behavior."""
    # Accept only the three supported routing modes before building the settings object.
    mode = os.getenv("AI_MODE", "auto").strip().lower()
    if mode not in {"auto", "offline", "online"}:
        logger.warning("Unsupported AI_MODE %r; using auto mode.", mode)
        mode = "auto"

    # Convert numeric environment values once so malformed configuration fails early.
    try:
        mysql_port = int(os.getenv("MYSQL_PORT", "3306"))
        camera_index = int(os.getenv("CAMERA_INDEX", "0"))
        timeout = float(os.getenv("AI_REQUEST_TIMEOUT_SECONDS", "25"))
        face_threshold = float(os.getenv("FACE_MATCH_THRESHOLD", "0.55"))
    except ValueError as exc:
        raise ValueError("Port, camera index, timeout, and face threshold must be numeric.") from exc

    # Keep timeouts and biometric thresholds within practical, non-zero ranges.
    if not 0 < timeout <= 120:
        raise ValueError("AI_REQUEST_TIMEOUT_SECONDS must be between 0 and 120.")
    if not 0 < face_threshold <= 10:
        raise ValueError("FACE_MATCH_THRESHOLD must be between 0 and 10.")

    # Apply development-friendly defaults only when an environment value is absent.
    return Settings(
        mysql_host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        mysql_port=mysql_port,
        mysql_user=os.getenv("MYSQL_USER", "air_writer"),
        mysql_password=os.getenv("MYSQL_PASSWORD", ""),
        mysql_database=os.getenv("MYSQL_DATABASE", "air_written_learning"),
        camera_index=camera_index,
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        dashscope_base_url=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        ).rstrip("/"),
        dashscope_model=os.getenv("DASHSCOPE_MODEL", "qwen2.5-vl-7b-instruct"),
        ai_mode=mode,
        request_timeout_seconds=timeout,
        face_match_threshold=face_threshold,
    )
