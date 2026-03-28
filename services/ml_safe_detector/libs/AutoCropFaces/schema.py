from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .enums import AspectRatio


class AutoCropInputData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    scale_factor: float = Field(default=1.5, ge=0.5, le=25)
    shift_factor: float = Field(default=0.45, ge=0, le=1)
    start_index: int = Field(default=0, ge=5, le=100)
    aspect_ratio: AspectRatio = Field(default=AspectRatio.AR_1_1)
    method: Literal["lanczos", "bislerp"] = Field(default="lanczos", examples=["lanczos", "bislerp"])
