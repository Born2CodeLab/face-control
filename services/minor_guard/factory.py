import asyncio
import logging
from functools import lru_cache

from server.config import MINOR_GUARD_FAIL_CLOSED, MINOR_GUARD_PROVIDER
from server.enums import GuardProviders
from .exceptions import (
    MinorDetectedError,
    MinorGuardProviderError,
    MinorCheckUnavailableError,
    FaceNotDetectedError,
)
from .log_utils import key_value_serializer, short_list

from .types import MinorCheckResult

logger = logging.getLogger(__name__)


match MINOR_GUARD_PROVIDER:
    case GuardProviders.AWS:
        try:
            from .providers.aws_rekognition import AwsRekognitionMinorGuard  # noqa
        except ImportError:
            logger.error(
                f"import missed package for this provider: {MINOR_GUARD_PROVIDER.name}, can use `uv sync --extra {MINOR_GUARD_PROVIDER.value}`"
            )
            raise
    case GuardProviders.SIGHTENGINE:
        try:
            from .providers.sightengine import SightengineMinorGuard  # noqa
        except ImportError:
            logger.error(
                f"import missed package for this provider: {MINOR_GUARD_PROVIDER.name}, can use `uv sync  --extra {MINOR_GUARD_PROVIDER.value}`"
            )
            raise
    case GuardProviders.HIVE:
        try:
            from .providers.hive import HiveDemographicMinorGuard  # noqa
        except ImportError:
            logger.error(
                f"import missed package for this provider: {MINOR_GUARD_PROVIDER.name}, can use `uv sync  --extra {MINOR_GUARD_PROVIDER.value}`"
            )
            raise
    case GuardProviders.OPENCV:
        try:
            from .providers.opencv_caffe import OpenCvCaffeMinorGuard  # noqa
        except ImportError:
            logger.error(
                f"import missed package for this provider: {MINOR_GUARD_PROVIDER.name}, can use `uv sync  --extra {MINOR_GUARD_PROVIDER.value}`"
            )
            raise
    case GuardProviders.ML_SAFE_DETECTOR:
        try:
            from .providers.ml_safe_detector import MLSafeDetectorMinorGuard  # noqa
        except ImportError:
            logger.error(
                f"import missed package for this provider: {MINOR_GUARD_PROVIDER.name}, can use `uv sync  --extra {MINOR_GUARD_PROVIDER.value}`"
            )
            raise
    case _:
        raise ImportError("MINOR_GUARD_PROVIDER")


def _is_no_face_result(result: MinorCheckResult) -> bool:
    """Heuristic: treat 'no face detected' as a domain error (cannot verify)."""
    reasons = result.reasons or []
    for r in reasons:
        if r == "no_faces_detected":
            return True
        if r.startswith("faces_detected="):
            try:
                if int(r.split("=", 1)[1]) == 0:
                    return True
            except ValueError:
                # Ignore parsing issues and continue
                pass
    return False


@lru_cache(maxsize=1)
def get_minor_guard():
    provider: GuardProviders = MINOR_GUARD_PROVIDER
    logger.info("minor_guard provider_selected " + key_value_serializer(provider=provider))

    match provider:
        case GuardProviders.AWS:
            return AwsRekognitionMinorGuard()
        case GuardProviders.SIGHTENGINE:
            return SightengineMinorGuard()
        case GuardProviders.HIVE:
            return HiveDemographicMinorGuard()
        case GuardProviders.OPENCV:
            return OpenCvCaffeMinorGuard()
        case GuardProviders.ML_SAFE_DETECTOR:
            return MLSafeDetectorMinorGuard()

        case _:
            raise ValueError(f"Unknown MINOR_GUARD_PROVIDER: {provider}")


async def assert_no_minors(
    guard, image_bytes: bytes, content_type: str | None = None, timeout: float = 15.0
) -> MinorCheckResult:
    """
    Run minor check and return the full result (provider, is_minor, reasons).

    Raises:
      - MinorDetectedError (403 scenario) if a minor is detected.
      - MinorCheckUnavailableError (503 scenario) if provider fails and fail-closed is enabled.
    """
    try:
        async with asyncio.timeout(timeout):
            result: MinorCheckResult = await guard.check(image_bytes=image_bytes, content_type=content_type)
    except asyncio.TimeoutError as e:
        return MinorCheckResult(
            is_minor=False,
            reasons=[f"provider_error_timeout: {timeout}s "],
            provider=MINOR_GUARD_PROVIDER,
        )
    except MinorGuardProviderError as e:
        logger.exception(
            "minor_guard provider_error "
            + key_value_serializer(fail_closed=MINOR_GUARD_FAIL_CLOSED, provider=MINOR_GUARD_PROVIDER)
        )

        if MINOR_GUARD_FAIL_CLOSED:
            # Attach provider/cause so the API layer can return structured error data.
            exc = MinorCheckUnavailableError("Upload blocked: age-check temporarily unavailable.")
            setattr(exc, "provider", MINOR_GUARD_PROVIDER)
            setattr(exc, "cause", type(e).__name__)
            raise exc from e

        # Fail-open: treat as "not minor" but keep diagnostic info in the result
        return MinorCheckResult(
            is_minor=False,
            reasons=[f"provider_error_fail_open:{type(e).__name__}"],
            provider=MINOR_GUARD_PROVIDER,
        )

    logger.info(
        "minor_guard decision "
        + key_value_serializer(
            provider=result.provider,
            is_minor=result.is_minor,
            reasons=short_list(result.reasons),
        )
    )

    if result.is_minor:
        # Attach the full provider result to the exception so the API layer can return it.
        exc = MinorDetectedError("Upload blocked: image likely contains a minor (<18).")
        setattr(exc, "result", result)
        raise exc

    # If we couldn't detect any face, we cannot reliably verify age.
    # Return a structured client error so the caller can retry with a clearer face photo.
    if _is_no_face_result(result):
        exc = FaceNotDetectedError("No face detected in the image. Please upload a clear face photo.", result=result)
        raise exc

    return result
