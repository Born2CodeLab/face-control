import logging
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .schema import AutoCropInputData

logger = logging.getLogger(__name__)


class AutoCropFaces:
    def __init__(self):
        self.torch = None
        self.Pytorch_RetinaFace = None
        self.rf = None
        self.max_number_of_faces = None
        self.max_faces_per_image = None
        logger.debug("Created instance of AutoCropFaces")

    def imports(self):
        try:
            import torch
            from .Pytorch_Retinaface.pytorch_retinaface import Pytorch_RetinaFace

            self.torch = torch
            self.Pytorch_RetinaFace = Pytorch_RetinaFace
        except ImportError:
            logger.error("Error import try install packages with extra option of device")
            raise

    def load_model(self, max_faces_per_image: int = 50, max_number_of_faces: int = 5):
        init_time = time.time()
        logger.debug(f"{type(self).__name__}: Models loading...")
        self.imports()

        self.max_number_of_faces = max_number_of_faces
        self.max_faces_per_image = max_faces_per_image

        self.rf = self.Pytorch_RetinaFace(top_k=max_faces_per_image, keep_top_k=max_number_of_faces, device="auto")
        logger.debug(f"{type(self).__name__}: Models loaded successfully. (%s s)", round(time.time() - init_time, 2))

    def aspect_ratio_string_to_float(self, str_aspect_ratio="1:1"):
        a, b = map(float, str_aspect_ratio.split(":"))
        return a / b

    def auto_crop_faces_in_image(self, image, scale_factor, shift_factor, aspect_ratio):
        if self.rf is None:
            raise Exception("Model not loaded yet. Please call load_model() first.")

        image_255 = image * 255
        dets = self.rf.detect_faces(image_255)
        cropped_faces, bbox_info = self.rf.center_and_crop_rescale(
            image, dets, scale_factor=scale_factor, shift_factor=shift_factor, aspect_ratio=aspect_ratio
        )

        # Add a batch dimension to each cropped face
        cropped_faces_with_batch = [face.unsqueeze(0) for face in cropped_faces]
        return cropped_faces_with_batch, bbox_info

    def auto_crop_faces(self, image, input_data: AutoCropInputData = AutoCropInputData()) -> tuple:
        """
        "image" - Input can be one image or a batch of images with shape (batch, width, height, channel count) or bytes
        AutoCropInputData:
            "start_index" - The starting index of which face you select out of the set of detected faces.
            "scale_factor" - How much crop factor or padding do you want around each detected face.
            "shift_factor" - Pan up or down relative to the face, 0.5 should be right in the center.
            "aspect_ratio" - When we crop, you can have it crop down at a particular aspect ratio.
            "method" - Scaling pixel sampling interpolation method.
        :return  tuple of: images (tensor object), cropped areas of list tuples (point, box), total faces detected
        """
        if self.rf is None:
            raise Exception("Model not loaded yet. Please call load_model() first.")

        start_index = input_data.start_index
        scale_factor = input_data.scale_factor
        shift_factor = input_data.shift_factor
        aspect_ratio = input_data.aspect_ratio
        method = input_data.method

        if isinstance(image, bytes):
            image = self.decode_image(image)

        image = np.expand_dims(image, axis=0)
        image = self.torch.from_numpy(image)
        image = image / 255.0

        max_faces_per_image = self.max_faces_per_image
        number_of_faces = self.max_number_of_faces

        # Turn aspect ratio to float value
        aspect_ratio = self.aspect_ratio_string_to_float(aspect_ratio)

        selected_faces, detected_cropped_faces = [], []
        selected_crop_data, detected_crop_data = [], []
        original_images = []

        # Loop through the input batches. Even if there is only one input image, it's still considered a batch.
        for i in range(image.shape[0]):
            original_images.append(
                image[i].unsqueeze(0)
            )  # Temporarily the image, but insure it still has the batch dimension.
            # Detect the faces in the image, this will return multiple images and crop data for it.
            cropped_images, infos = self.auto_crop_faces_in_image(image[i], scale_factor, shift_factor, aspect_ratio)

            detected_cropped_faces.extend(cropped_images)
            detected_crop_data.extend(infos)

        # If we haven't detected anything, just return the original images, and default crop data.
        if not detected_cropped_faces or len(detected_cropped_faces) == 0:
            selected_crop_data = [(0, 0, img.shape[3], img.shape[2]) for img in original_images]
            return (image, selected_crop_data, 0)

        # Circular index calculation
        start_index = start_index % len(detected_cropped_faces)

        if number_of_faces >= len(detected_cropped_faces):
            selected_faces = detected_cropped_faces[start_index:] + detected_cropped_faces[:start_index]
            selected_crop_data = detected_crop_data[start_index:] + detected_crop_data[:start_index]
        else:
            end_index = (start_index + number_of_faces) % len(detected_cropped_faces)
            if start_index < end_index:
                selected_faces = detected_cropped_faces[start_index:end_index]
                selected_crop_data = detected_crop_data[start_index:end_index]
            else:
                selected_faces = detected_cropped_faces[start_index:] + detected_cropped_faces[:end_index]
                selected_crop_data = detected_crop_data[start_index:] + detected_crop_data[:end_index]

        # If we haven't selected anything, then return original images.
        count_selected_faces = len(selected_faces)
        if count_selected_faces == 0:
            # selected_crop_data = [(0, 0, img.shape[3], img.shape[2]) for img in original_images]
            return (image, None, count_selected_faces)

        # If there is only one detected face in batch of images, just return that one.
        elif count_selected_faces <= 1:
            out = selected_faces[0]
            crop_data = selected_crop_data[0]  # to be compatible with WAS
            return (out, crop_data, count_selected_faces)

        # Determine the index of the face with the maximum width
        max_width_index = max(range(len(selected_faces)), key=lambda i: selected_faces[i].shape[1])

        # Determine the maximum width
        max_width = selected_faces[max_width_index].shape[1]
        max_height = selected_faces[max_width_index].shape[2]
        shape = (max_height, max_width)

        out = None
        # All images need to have the same width/height to fit into the tensor such that we can output as image batches.
        for face_image in selected_faces:
            if (
                shape != face_image.shape[1:3]
            ):  # Determine whether cropped face image size matches largest cropped face image.
                try:
                    from .comfy.utils import common_upscale
                except ImportError:
                    from comfy.utils import common_upscale

                face_image = common_upscale(  # This method expects (batch, channel, height, width)
                    face_image.movedim(-1, 1),  # Move channel dimension to width dimension
                    max_height,  # Height
                    max_width,  # Width
                    method,  # Pixel sampling method.
                    "",  # Only "center" is implemented right now, and we don't want to use that.
                ).movedim(1, -1)
            # Append the fitted image into the tensor.
            if out is None:
                out = face_image
            else:
                out = self.torch.cat((out, face_image), dim=0)

        # TODO: WAS doesn't not support multiple faces, so this won't work with WAS.
        return (out, selected_crop_data, count_selected_faces)

    @staticmethod
    def decode_image(image_bytes: bytes):
        np_buffer = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)

    @staticmethod
    def encode_image(image, ext: str = ".webp", quality: int = 90) -> bytes | None:
        ext = ext.lower()

        if ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]

        elif ext == ".webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, quality]

        elif ext == ".png":
            # Map 0–100 quality to 0–9 compression
            compression = max(0, min(9, 9 - round(quality / 100 * 9)))
            params = [cv2.IMWRITE_PNG_COMPRESSION, compression]

        else:
            raise ValueError(f"Unsupported format: {ext}")

        success, encoded = cv2.imencode(ext, image, params)
        if success:
            return encoded.tobytes()
        return None

    def read_image_bytes(self, image_path: Path):
        if not image_path.exists():
            raise FileNotFoundError(image_path)
        return image_path.read_bytes()

    def encode_images_bytes(self, images, ext: str = ".webp", quality: int = 90) -> list[bytes]:
        result = []
        for img in images:
            encoded = self.encode_image(self.prepare_for_encode(img), ext=ext, quality=quality)
            if encoded is not None:
                result.append(encoded)
        return result

    def save_images_to_files(
        self,
        images,
        ext: str = ".webp",
        quality: int = 90,
        output_dir: Path = None,
        file_prefix: str = "result_",
    ) -> list[Path]:

        if output_dir is None:
            raise ValueError("Output directory not specified")
        output_dir.mkdir(exist_ok=True, parents=True)
        result_files = []

        for index, result in enumerate(self.encode_images_bytes(images, ext=ext, quality=quality)):
            output_file = output_dir / f"{file_prefix}{index}{ext}"
            if result:
                output_file.write_bytes(result)
                result_files.append(output_file)
                logger.info(f"Result saved to {output_file}")
        return result_files

    def prepare_for_encode(self, image):
        if isinstance(image, self.torch.Tensor):
            image = image.detach().cpu()
            if image.ndim == 3 and image.shape[0] in (1, 3):
                image = image.permute(1, 2, 0)
            image = image.numpy()

        if image.ndim == 4:
            image = image[0]

        if image.dtype != np.uint8:
            image = (image * 255).clip(0, 255).astype(np.uint8)

        return image

    def simply(self, image_bytes: bytes) -> list:
        if self.rf is None:
            raise Exception("Model not loaded yet. Please call load_model() first.")

        img_raw = self.decode_image(image_bytes)

        if img_raw is None:
            raise ValueError("Image decoding failed")

        img = np.float32(img_raw)

        dets = self.rf.detect_faces(img)

        # Crop and save each detected face
        cropped_imgs = self.rf.center_and_crop_rescale(img_raw, dets)

        return cropped_imgs[0]

    def simply_images_bytes(self, image_bytes: bytes, ext: str = ".webp", quality: int = 90) -> list[bytes]:
        cropped_imgs = self.simply(image_bytes)
        result = []
        for cropped_img in cropped_imgs:
            encoded = self.encode_image(cropped_img, ext=ext, quality=quality)
            if encoded is not None:
                result.append(encoded)
        return result

    def simply_images(
        self,
        image_bytes: bytes,
        ext: str = ".webp",
        quality: int = 90,
        output_dir: Path = None,
        file_prefix: str = "result_",
    ) -> list[Path]:
        if output_dir is None:
            raise ValueError("Output directory not specified")
        output_dir.mkdir(exist_ok=True, parents=True)
        result_files = []
        for index, result in enumerate(self.simply_images_bytes(image_bytes, ext=ext, quality=quality)):
            output_file = output_dir / f"{file_prefix}{index}{ext}"
            if result:
                output_file.write_bytes(result)
                result_files.append(output_file)
                logger.info(f"Result saved to {output_file}")
        return result_files

    def test(self, image_path: Path, output_dir: Path):
        if self.rf is None:
            raise Exception("Model not loaded yet. Please call load_model() first.")

        if not image_path.exists():
            raise FileNotFoundError(image_path)

        # img_raw = cv2.imread(image_path, cv2.IMREAD_COLOR)
        img_raw = self.decode_image(image_path.read_bytes())

        if img_raw is None:
            raise ValueError("Image decoding failed")

        img = np.float32(img_raw)

        dets = self.rf.detect_faces(img)

        # Crop and save each detected face
        cropped_imgs = self.rf.center_and_crop_rescale(img_raw, dets)
        for index, cropped_img in enumerate(cropped_imgs[0]):
            # Save the final image
            output_dir.mkdir(exist_ok=True, parents=True)
            cv2.imwrite(output_dir / f"cropped_face_{index}.jpg", cropped_img)
            logger.debug(f"Saved: cropped_face_{index}.jpg")


@lru_cache(maxsize=None)
def get_autocrop_faces():
    return AutoCropFaces()


if __name__ == "__main__":
    autocrop_faces = get_autocrop_faces()
    autocrop_faces.load_model()
    autocrop_faces.test()
