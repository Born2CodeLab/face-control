import logging
import time
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from .ml_base import MLBase

logger = logging.getLogger(__name__)


class ImageCaptioning(MLBase):
    def __init__(self):
        super().__init__()
        self.BlipProcessor = None
        self.BlipForConditionalGeneration = None
        self.processor = None
        self.model = None
        logger.debug("Created instance of ImageCaptioning")

    def imports(self):
        super().imports()
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration

            self.BlipProcessor = BlipProcessor
            self.BlipForConditionalGeneration = BlipForConditionalGeneration
        except ImportError:
            logger.error("Error import try install packages with extra option of device")
            raise

    def load_model(
        self,
        cache_dir: Path = None,
        force_load: bool = None,
        type_model: Literal["large", "base"] = "base",
        device: str = "auto",
    ):
        init_time = time.time()
        self.imports()
        self.detect_device(device)
        logger.debug(f"{type(self).__name__}: Models loading... {type_model=}")

        mode_name = f"Salesforce/blip-image-captioning-{type_model}"
        local_files_only = self.is_model_loaded(mode_name, cache_dir, force_load)

        use_fast = True
        self.processor = self.BlipProcessor.from_pretrained(
            mode_name,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            use_fast=use_fast,
        )

        self.model = self.BlipForConditionalGeneration.from_pretrained(
            mode_name, cache_dir=cache_dir, local_files_only=local_files_only
        )
        # self.model.config.tie_word_embeddings = False
        self.model = self.model.to(self.device).eval()

        if self.device.type == "cpu":
            self.model = self.torch.compile(self.model)

        logger.debug(f"{type(self).__name__}: Models loaded successfully. (%s s)", round(time.time() - init_time, 2))

    def caption(self, image) -> list[str]:
        if self.processor is None or self.model is None:
            raise Exception("Model not loaded yet. Please call load_model() first.")
        return self._run_inference(self.preprocessor(image))

    def _run_inference(self, img):
        inputs = self.processor(img, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs)
        captions = self.processor.decode(out, skip_special_tokens=True)
        return captions


@lru_cache(maxsize=None)
def get_image_captioning():
    return ImageCaptioning()
