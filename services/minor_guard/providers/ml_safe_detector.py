import logging
import time
from threading import Semaphore

from server.config import ML_SAFE_DETECTOR_GPU_CONCURRENCY
from server.enums import GuardProviders
from services.minor_guard.base import MinorGuard
from services.minor_guard.providers.ml_safe_detector_triggers import TRIGGER_UNSAFE_WORDS, TRIGGER_UNSAFE_PHRASES
from services.minor_guard.types import MinorCheckResult
from services.ml_safe_detector import get_ml_safe_detector, AutoCropInputData, AspectRatio

logger = logging.getLogger(__name__)


class MLSafeDetectorMinorGuard(MinorGuard):
    provider = GuardProviders.ML_SAFE_DETECTOR

    def __init__(self):
        super().__init__()
        self.ml_safe_detector = get_ml_safe_detector()
        self.device_type = self.ml_safe_detector.device.type
        self.trigger_unsafe_words = TRIGGER_UNSAFE_WORDS
        self.trigger_unsafe_phrases = TRIGGER_UNSAFE_PHRASES
        self._semaphore = Semaphore(ML_SAFE_DETECTOR_GPU_CONCURRENCY)
        self.under18_labels = {"0-2", "3-9", "10-19"}

    def is_safe_captions(self, captions: list[str] | str | None) -> bool:
        if not captions:
            return False
        if isinstance(captions, str):
            captions = [captions]
        return all(self.is_safe_caption(caption) for caption in captions)

    def is_safe_caption(self, caption: str | list | None) -> bool:
        if isinstance(caption, list):
            caption = caption[0]
        # 1. Normalize and split into a SET of unique words
        norm_caption = caption.casefold().strip()
        # logger.debug(f"caption: {caption}")
        # logger.debug(f"norm_caption: {norm_caption}")

        # This catches "little boy" before we split the words
        for phrase in self.trigger_unsafe_phrases:
            if phrase in norm_caption:
                return False

        # Check Single Words
        words_in_caption = {word for word in norm_caption.split() if len(word) > 2}
        # logger.debug(f"Words in caption: {words_in_caption}")

        if not words_in_caption.isdisjoint(self.trigger_unsafe_words):
            return False

        return True

    def face_detector(self, image_bytes):
        images, crop_data, count_selected_faces = None, None, None
        autocrop_faces = self.ml_safe_detector.autocrop_faces
        input_data = AutoCropInputData(aspect_ratio=AspectRatio.AR_3_4)
        if self.device_type == "cpu":
            images, crop_data, count_selected_faces = autocrop_faces.auto_crop_faces(
                image=image_bytes, input_data=input_data
            )
        else:
            with self._semaphore:
                images, crop_data, count_selected_faces = autocrop_faces.auto_crop_faces(
                    image=image_bytes, input_data=input_data
                )
        is_faces = count_selected_faces > 0
        logger.debug(f"AutoCropData: {count_selected_faces=}, {is_faces=}")
        # data_dir = Path(__file__).parent / "data"
        # output_dir = data_dir / ".outputs"
        # output_dir.mkdir(exist_ok=True, parents=True)
        # autocrop_faces.save_images_to_files(images, output_dir=output_dir, file_prefix="face", quality=80)

        return images, count_selected_faces, is_faces

    def image_captioning_filter(self, image) -> dict:
        if self.ml_safe_detector.image_captioning is None:
            return {
                "result": None,
                "duration": 0,
            }

        timestamp = time.time()
        result_caption = None
        if self.device_type == "cpu":
            result_caption = self.ml_safe_detector.image_captioning.caption(image)
        else:
            with self._semaphore:
                result_caption = self.ml_safe_detector.image_captioning.caption(image)
        duration = round(time.time() - timestamp, 2)

        return {
            "result": result_caption,
            "duration": duration,
        }

    def image_age_filter(self, image):
        timestamp = time.time()
        result_age = None
        if self.device_type == "cpu":
            result_age = self.ml_safe_detector.age_classifier.classify_age(image)
        else:
            with self._semaphore:
                result_age = self.ml_safe_detector.age_classifier.classify_age(image)

        decision = "UNKNOWN"
        if result_age and len(result_age):
            predictions = result_age[0]

            under18_score = sum(item["score"] for item in predictions if item["label"] in self.under18_labels)

            top1 = predictions[0]["score"]
            top2 = predictions[1]["score"]

            margin = top1 - top2

            if under18_score > 0.6 and margin > 0.1:
                decision = "UNDER_18_CONFIDENT"
            elif under18_score > 0.4:
                decision = "UNDER_18_POSSIBLE"
            else:
                decision = "ADULT"

        duration = round(time.time() - timestamp, 2)
        return {
            "result": result_age,
            "decision": decision,
            "duration": duration,
        }

    def images_captioning_check(self, image_bytes) -> tuple[bool, dict]:
        captioning_text = self.image_captioning_filter(image_bytes)
        result_captioning = captioning_text.get("result")
        if result_captioning is None:
            return True, {"caption": "DISABLED"}

        is_safe_text = self.is_safe_captions(result_captioning)
        logger.debug(f"Captioning text: {captioning_text}")
        logger.debug(f"is_safe_text: {is_safe_text}")
        reason = {"caption": captioning_text}

        return is_safe_text, reason

    def images_age_check(self, images, total_faces) -> tuple[dict | None, str, str]:
        comments = ""
        reason = None
        result_decision = ""
        for i in range(total_faces):
            logger.debug(f"Detect age for face : {i + 1}")
            result_face_age = self.image_age_filter(images[i])
            logger.debug(f"{result_face_age=}")
            result_decision = result_face_age.get("decision")
            comments += f". Face{i + 1}:{result_decision}"

            if result_decision == "UNDER_18_CONFIDENT":
                reason = {"age": result_face_age}
                break
        return reason, comments, result_decision

    async def check(self, image_bytes: bytes, content_type: str | None = None) -> MinorCheckResult:
        """
        Validate whether the image likely contains a minor (<18).
        Must never log or store the image bytes.
        """
        timestamp = time.time()
        reasons = []
        # is_faces = True
        default_message = ["no_minor_signal_detected"]
        comments = ""
        images, total_faces, is_faces = self.face_detector(image_bytes)
        if not is_faces:
            reasons.append("No faces detected.")
            return MinorCheckResult(
                is_minor=len(reasons) > 0,
                reasons=reasons if reasons else default_message,
                provider=self.provider + comments,
            )

        comments += f". Faces:{total_faces}"
        reason_age, comments_age, age_decision = self.images_age_check(images, total_faces)
        if reason_age is not None:
            reasons.append(reason_age)
        comments += comments_age

        if not reasons:
            is_safe, reason = self.images_captioning_check(image_bytes)
            if not is_safe:
                reasons.append(reason)
            comments += f". {reason}"
        duration = round(time.time() - timestamp, 2)
        comments += f". Total duration: {duration}"
        return MinorCheckResult(
            is_minor=len(reasons) > 0,
            reasons=reasons if reasons else default_message,
            provider=self.provider + comments,
        )
