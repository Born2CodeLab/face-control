import logging
import time
from functools import lru_cache
from pathlib import Path

from server.config import (
    ML_SAFE_DETECTOR_MAX_NUMBER_OF_FACES,
    ML_SAFE_DETECTOR_MAX_FACES_PER_IMAGE,
    ML_FORCE_LOAD_MODELS,
    ML_MODEL_CACHE,
    ML_IMAGE_CAPTIONING_MODEL_TYPE,
    ML_IMAGE_CAPTIONING_MODEL_ENABLED,
)

logger = logging.getLogger(__name__)


class MLSafeDetector:
    def __init__(self, max_number_of_faces=None, max_faces_per_image=None):
        from services.ml_safe_detector.libs.AutoCropFaces.main import get_autocrop_faces
        from services.ml_safe_detector.libs.LexTools.image_age_classifier import get_age_classifier

        if ML_IMAGE_CAPTIONING_MODEL_ENABLED:
            from services.ml_safe_detector.libs.LexTools.image_captioning import get_image_captioning
        else:
            get_image_captioning = None

        self.device = None
        # autocrop_faces
        max_number_of_faces = max_number_of_faces or ML_SAFE_DETECTOR_MAX_NUMBER_OF_FACES
        max_faces_per_image = max_faces_per_image or ML_SAFE_DETECTOR_MAX_FACES_PER_IMAGE
        self.autocrop_faces = get_autocrop_faces()
        self.autocrop_faces.load_model(max_number_of_faces=max_number_of_faces, max_faces_per_image=max_faces_per_image)

        cache_dir = ML_MODEL_CACHE
        cache_dir.mkdir(parents=True, exist_ok=True)
        force_load = ML_FORCE_LOAD_MODELS if ML_FORCE_LOAD_MODELS is None else ML_FORCE_LOAD_MODELS.lower() == "true"

        # image age classification
        self.age_classifier = get_age_classifier()
        self.age_classifier.load_model(cache_dir=cache_dir, force_load=force_load)
        if self.device is None:
            self.device = self.age_classifier.device

        self.image_captioning = None
        if get_image_captioning is not None:
            # image_captioning
            self.image_captioning = get_image_captioning()
            self.type_model = ML_IMAGE_CAPTIONING_MODEL_TYPE
            self.image_captioning.load_model(cache_dir=cache_dir, type_model=self.type_model, force_load=force_load)
            if self.device is None:
                self.device = self.image_captioning.device
            # self.image_captioning.warmup()

        logger.debug("Created instance of MLSafeDetector")


@lru_cache(maxsize=None)
def get_ml_safe_detector(max_number_of_faces: int = None, max_faces_per_image: int = None):
    return MLSafeDetector(max_number_of_faces=max_number_of_faces, max_faces_per_image=max_faces_per_image)


if __name__ == "__main__":
    import dotenv
    from services.ml_safe_detector import AutoCropInputData

    print(dotenv.load_dotenv())

    logging.basicConfig(level=logging.DEBUG)
    system_packages = ("tensorflow", "httpcore", "PIL.Image", "httpx")
    for pkg in system_packages:
        logging.getLogger(pkg).setLevel(logging.WARNING)

    data_dir = Path(__file__).parent / "data"
    output_dir = data_dir / ".outputs"
    image_path = data_dir / "images/test.jpg"

    ml_safe_detector = get_ml_safe_detector(max_number_of_faces=5)
    autocrop_faces = ml_safe_detector.autocrop_faces

    # autocrop_faces.test(image_path, output_dir)

    ext = ".jpg"
    file_prefix = "test_"
    quality = 80

    image_bytes = image_path.read_bytes()

    def test_autocrop_faces():
        input_data = AutoCropInputData()
        images, _ = autocrop_faces.auto_crop_faces(image=image_bytes, input_data=input_data)
        autocrop_faces.save_images_to_files(images, output_dir=output_dir, file_prefix=file_prefix, quality=quality)

    def test_image_captioning():
        timestamp = time.time()
        result_caption = ml_safe_detector.image_captioning.caption(image_bytes)
        print(result_caption, time.time() - timestamp)
        timestamp = time.time()
        result_caption = ml_safe_detector.image_captioning.caption(image_bytes)
        print(result_caption, time.time() - timestamp)
        timestamp = time.time()
        result_caption = ml_safe_detector.image_captioning.caption(image_bytes)
        print(result_caption, time.time() - timestamp)

    def test_image_classify_age():
        timestamp = time.time()
        result_caption = ml_safe_detector.age_classifier.classify_age(image_bytes)
        print(result_caption, time.time() - timestamp)

    # test_image_captioning()

    test_image_classify_age()
