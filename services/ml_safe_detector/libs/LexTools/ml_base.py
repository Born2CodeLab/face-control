import logging
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class MLBase:

    def __init__(self):
        self.torch = None
        self.device = None

    def imports(self):
        try:
            import torch

            self.torch = torch
        except ImportError:
            logger.error("Error import try install packages with extra option of device")
            raise

    def detect_device(self, device: str = "auto"):
        if device == "auto":
            # Automatically choose the device
            if self.torch.cuda.is_available():
                self.device = self.torch.device("cuda")
            elif self.torch.backends.mps.is_available():
                self.device = self.torch.device("mps")
            else:
                self.device = self.torch.device("cpu")
        else:
            # Use the specified device
            self.device = self.torch.device(device)

    @staticmethod
    def is_model_loaded(mode_name: str, cache_dir: Path, force_load: bool):
        locks_folder = f"models--{mode_name.replace('/', '--')}"
        local_files_only = (
            (cache_dir / ".locks" / locks_folder).is_dir() if (cache_dir and force_load is None) else not force_load
        )
        return local_files_only

    def is_model_local_loaded(self, mode_name: str, cache_dir: Path, force_load: bool):
        local_folder = self.get_local_folder_model(mode_name, cache_dir)
        local_files_only = (
            (local_folder / "config.json").exists() if (cache_dir and force_load is None) else not force_load
        )
        return local_files_only

    @staticmethod
    def get_local_folder_model(mode_name: str, cache_dir: Path) -> Path:
        return cache_dir / mode_name.replace("/", "--")

    def preprocessor(self, image):
        if isinstance(image, bytes):
            img = Image.open(BytesIO(image)).convert("RGB")
        elif isinstance(image, self.torch.Tensor):
            # swap channel info
            if image.dim() == 3:
                img = 255.0 * image.permute(2, 0, 1).cpu()
            else:
                img = 255.0 * image.permute(0, 3, 1, 2).cpu()
        else:
            i = 255.0 * image[0].cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
        return img

    def _run_inference(self, img):
        raise NotImplemented

    def warmup(self):
        logger.debug("Model warmup...")
        img = Image.new("RGB", (512, 512))
        self._run_inference(img)
