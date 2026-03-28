CHANGELOGS
=========================

# [0.2.2] 2026-02-17
* Added env `ML_IMAGE_CAPTIONING_MODEL_ENABLED`
* Added class `AgeClassifier`
* Added validation content type `ALLOWED_CONTENT`
* Added detection `APP_VERSION`
* Changes response image captions to list and allow input tensor with batch and no
* Changed a version to v0.2.2

# [0.2.1] 2026-02-16
* Added for GPU usage `ML_SAFE_DETECTOR_GPU_CONCURRENCY=1`
* Added `is_safe_caption()` with set of `TRIGGER_UNSAFE_WORDS`, `TRIGGER_UNSAFE_PHRASES`
* Connected 'ImageCaptioning' class to provider chack
* Added class `ImageCaptioning` with model loading
* Added `WORKER_INSTANCES` env for docker run
* Added `ML_FORCE_LOAD_MODELS` to env for force reload models from cache
* Added selct weight of ImageCaptioning model `ML_IMAGE_CAPTIONING_MODEL_TYPE=base` can be 'base' or 'large'
* Added config and env of `MODELS_CACHE_DIR=models`
* Changed a version to v0.2.1

#### Note of ML_IMAGE_CAPTIONING_MODEL_TYPE:
Examples of result from the same test image (services/ml_safe_detector/data/images):
* large (~6 seconds):
  - "three people standing next to each other in a park"
  - "arafed fans in the stands cheer as a phillies player throws a baseball" 
* base (~3 seconds):
  - "three young people standing together in a park"
  - "phillies fans cheer during the game against the red sox at cibel field in philadelphia"


# [0.2.0] 2026-02-15
* Changed `Dockerfile` to install extra packages by use env `EXTRA`
* Added options in env `ML_SAFE_DETECTOR_MAX_NUMBER_OF_FACES=5`, `ML_SAFE_DETECTOR_MAX_FACES_PER_IMAGE=8`
* Added config `PRELOAD_GUARD_PROVIDER_ONBOOT` for load models of provider before load routes
* Added `CHANGELOGS.md`
* Spliitted installation of packaged dependes of name provider `MINOR_GUARD_PROVIDER` to prevent conflict of package versioning
* Changed `README.md` with examples of installation
* Isolated import on code only for packages of the selected provider to prevent conflict of package versioning
* Test of porting the service `ml-safe-detector`
* Change version to v0.2.0