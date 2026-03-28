from enum import StrEnum


class GuardProviders(StrEnum):
    AWS = "aws"
    SIGHTENGINE = "sightengine"
    HIVE = "hive"
    OPENCV = "opencv"
    ML_SAFE_DETECTOR = "ml_safe_detector"
