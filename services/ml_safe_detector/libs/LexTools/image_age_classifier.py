import logging
import sys
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .ml_base import MLBase

logger = logging.getLogger(__name__)


class AgeClassifier(MLBase):
    def __init__(self):
        super().__init__()
        self.ViTForImageClassification = None
        self.AutoImageProcessor = None
        self.processor = None
        self.model = None
        logger.debug("Created instance of AgeClassifier")

    def imports(self):
        super().imports()
        try:
            from transformers import AutoImageProcessor, ViTForImageClassification

            self.AutoImageProcessor = AutoImageProcessor
            self.ViTForImageClassification = ViTForImageClassification
        except ImportError:
            logger.error("Error import try install packages with extra option of device")
            raise

    def load_model(
        self,
        cache_dir: Path = None,
        force_load: bool = None,
        device: str = "auto",
    ):
        init_time = time.time()
        logger.debug(f"{type(self).__name__}: Models loading...")
        self.imports()
        self.detect_device(device)

        mode_name = "nateraw/vit-age-classifier"
        local_files_only = self.is_model_loaded(mode_name, cache_dir, force_load)

        use_fast = True

        self.processor = self.AutoImageProcessor.from_pretrained(
            mode_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            use_fast=use_fast,
        )

        self.model = self.ViTForImageClassification.from_pretrained(
            mode_name, cache_dir=cache_dir, local_files_only=local_files_only
        )

        self.model = self.model.to(self.device).eval()

        if self.device.type == "cpu" and sys.platform != "win32":
            self.model = self.torch.compile(self.model)

        self.warmup()

        logger.debug(f"{type(self).__name__}: Models loaded successfully. (%s s)", round(time.time() - init_time, 2))

    def warmup(self):
        logger.debug("Model warmup...")
        img = Image.new("RGB", (512, 512))
        self._run_inference(img)

    def classify_age(self, image):
        if self.processor is None or self.model is None:
            raise Exception("Model not loaded yet. Please call load_model() first.")
        return self._run_inference(self.preprocessor(image))

    def _run_inference(self, img):
        inputs = self.processor(images=img, return_tensors="pt")

        with self.torch.inference_mode():
            outputs = self.model(**inputs)

        proba = outputs.logits.softmax(1)

        # Get the top 5 class probabilities and their indices
        top_5_probs, top_5_indices = self.torch.topk(proba, 5)

        # Convert the probabilities and indices to lists
        top_5_probs = top_5_probs.tolist()[0]
        top_5_indices = top_5_indices.tolist()[0]

        # Get the labels from the model's configuration
        labels = self.model.config.id2label

        # Create a list of dictionaries with the class labels and probabilities
        results = [{"score": prob, "label": labels[idx]} for prob, idx in zip(top_5_probs, top_5_indices)]

        # Convert the list of dictionaries to a string and return it
        # results_str = str(results)
        return [results]


@lru_cache(maxsize=None)
def get_age_classifier():
    return AgeClassifier()
