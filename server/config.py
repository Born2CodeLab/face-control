import os
from pathlib import Path

from dotenv import load_dotenv

from server.enums import GuardProviders

# Load environment variables from .env (local dev friendly)
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

MODELS_CACHE_DIR = BASE_DIR / Path(os.getenv("MODELS_CACHE_DIR", "models"))

PRELOAD_GUARD_PROVIDER_ONBOOT = os.getenv("PRELOAD_GUARD_PROVIDER_ONBOOT", "true").lower() == "true"

# Minor guard core
MINOR_GUARD_PROVIDER = GuardProviders(
    os.getenv("MINOR_GUARD_PROVIDER", "aws").lower().strip()
)  # GuardProviders: aws | sightengine | hive | opencv | ml-safe-detector
MINOR_GUARD_FAIL_CLOSED = os.getenv("MINOR_GUARD_FAIL_CLOSED", "true").lower() == "true"
MINOR_GUARD_STRICT = os.getenv("MINOR_GUARD_STRICT", "true").lower() == "true"

# AWS Rekognition
AWS_REGION = os.getenv("AWS_REGION", "eu-central-1")

# Sightengine
SIGHTENGINE_API_USER = os.getenv("SIGHTENGINE_API_USER", "")
SIGHTENGINE_API_SECRET = os.getenv("SIGHTENGINE_API_SECRET", "")
SIGHTENGINE_MINOR_PROB_THRESHOLD = float(os.getenv("SIGHTENGINE_MINOR_PROB_THRESHOLD", "0.5"))

# Hive
HIVE_API_KEY = os.getenv("HIVE_API_KEY", "")
HIVE_API_URL = os.getenv("HIVE_API_URL", "https://api.thehive.ai/api/v2/task/sync")
HIVE_MINOR_SCORE_THRESHOLD = float(os.getenv("HIVE_MINOR_SCORE_THRESHOLD", "0.5"))

# Public base URL that BytePlus can reach to download your uploaded images.
# IMPORTANT: BytePlus cannot access your local "http://localhost:8000".
PUBLIC_BASE_URL = os.getenv("PUBLIC_BASE_URL", "http://localhost:8000")

# Ark SDK config (official parameters: timeout, max_retries)
ARK_TIMEOUT_S = float(os.getenv("ARK_TIMEOUT_S", "30"))
ARK_MAX_RETRIES = int(os.getenv("ARK_MAX_RETRIES", "2"))

# Extra backoff retries at app level (useful for polling bursts)
ARK_BACKOFF_MAX_ATTEMPTS = int(os.getenv("ARK_BACKOFF_MAX_ATTEMPTS", "6"))
ARK_BACKOFF_BASE_DELAY_S = float(os.getenv("ARK_BACKOFF_BASE_DELAY_S", "0.6"))
ARK_BACKOFF_MAX_DELAY_S = float(os.getenv("ARK_BACKOFF_MAX_DELAY_S", "8.0"))
ARK_BACKOFF_JITTER = float(os.getenv("ARK_BACKOFF_JITTER", "0.2"))

# Local upload storage
_default_upload_dir = Path(__file__).resolve().parents[1] / "storage" / "uploads"
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", str(_default_upload_dir)))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# --- OpenCV (local) minor-guard models ---
OPENCV_MODEL_DIR = Path(os.getenv("OPENCV_MODEL_DIR", "models/opencv")).resolve()
OPENCV_FACE_CONF_TH = float(os.getenv("OPENCV_FACE_CONF_TH", "0.5"))

# Which age buckets are considered "minor" (conservative default)
# Age model buckets: (0-2), (4-6), (8-12), (15-20), (25-32), (38-43), (48-53), (60-100)
OPENCV_BLOCK_BUCKETS = [
    s.strip() for s in os.getenv("OPENCV_BLOCK_BUCKETS", "(0-3),(4-7),(8-12)").split(",") if s.strip()
]

# Auto-download models on first run if missing
OPENCV_DOWNLOAD_MODELS = os.getenv("OPENCV_DOWNLOAD_MODELS", "true").lower() == "true"

ML_SAFE_DETECTOR_MAX_NUMBER_OF_FACES = int(os.getenv("ML_SAFE_DETECTOR_MAX_NUMBER_OF_FACES", "5"))
ML_SAFE_DETECTOR_MAX_FACES_PER_IMAGE = int(os.getenv("ML_SAFE_DETECTOR_MAX_FACES_PER_IMAGE", "8"))

ML_FORCE_LOAD_MODELS = os.getenv("ML_FORCE_LOAD_MODELS", None)
ML_MODEL_CACHE = MODELS_CACHE_DIR / os.getenv("ML_MODEL_CACHE", "ml_safe_detector")
ML_IMAGE_CAPTIONING_MODEL_ENABLED = os.getenv("ML_IMAGE_CAPTIONING_MODEL_ENABLED", "true").lower() == "true"
ML_IMAGE_CAPTIONING_MODEL_TYPE = os.getenv("ML_IMAGE_CAPTIONING_MODEL_TYPE", "base").lower()
ML_SAFE_DETECTOR_GPU_CONCURRENCY = int(os.getenv("ML_SAFE_DETECTOR_GPU_CONCURRENCY", "1"))


def fill_version(v):
    if not v:
        v = "0.0.1"
        try:
            pyproject_file = BASE_DIR / "pyproject.toml"
            if pyproject_file.exists():
                import tomllib

                with pyproject_file.open("rb") as f:
                    v = tomllib.load(f)["project"]["version"]
        except Exception as e:
            print(f"Error app_version: {e}")
    return v


APP_VERSION = fill_version(os.getenv("APP_VERSION"))


print(f"CONFIG: MINOR_GUARD_PROVIDER: {MINOR_GUARD_PROVIDER.name}. {APP_VERSION=}")
