#!/bin/bash

set -e

function preload_models_cache {
  MODEL_ROOT="/app/models/${ML_MODEL_CACHE:-ml_safe_detector}"
  echo "Preloading models cache..."
  mkdir -p "$MODEL_ROOT"

  HF_MODELS="nateraw/vit-age-classifier"

  if [ "${ML_IMAGE_CAPTIONING_MODEL_ENABLED:-true}" == "true" ]; then
    HF_MODELS="${HF_MODELS} Salesforce/blip-image-captioning-${ML_IMAGE_CAPTIONING_MODEL_TYPE:-base}"
  fi

  for MODEL in ${HF_MODELS}; do
      SAFE_NAME=$(echo "models/${MODEL}" | sed 's/\//--/g')
      TARGET_DIR="${MODEL_ROOT}/${SAFE_NAME}"
      # Check if cache exists
      echo TARGET_DIR: ${TARGET_DIR}
      if [ -d "${TARGET_DIR}/snapshots" ]; then
          echo "Model $MODEL already cached → ${TARGET_DIR}"
      else
          echo "Downloading ${MODEL} ..."
          hf download "${MODEL}"  --cache-dir "${MODEL_ROOT}"
      fi
  done

  echo "All models cache downloaded."
}

function preload_models {
  MODEL_ROOT="/app/models/${ML_MODEL_CACHE:-ml_safe_detector}"
  echo "Preloading models..."
  mkdir -p "$MODEL_ROOT"

  HF_MODELS="nateraw/vit-age-classifier"

  if [ "${ML_IMAGE_CAPTIONING_MODEL_ENABLED:-true}" == "true" ]; then
    HF_MODELS="${HF_MODELS} Salesforce/blip-image-captioning-${ML_IMAGE_CAPTIONING_MODEL_TYPE:-base}"
  fi

  for MODEL in ${HF_MODELS}; do
      SAFE_NAME=$(echo "${MODEL}" | sed 's/\//--/g')
      TARGET_DIR="${MODEL_ROOT}/${SAFE_NAME}"
      # Check if cache exists
      echo TARGET_DIR: ${TARGET_DIR}
      if [ -f "${TARGET_DIR}/config.json" ]; then
          echo "Model $MODEL already cached → ${TARGET_DIR}"
      else
          echo "Downloading ${MODEL} ..."
          hf download "${MODEL}"  --local-dir "${TARGET_DIR}" --token=${HF_TOKEN:-}
      fi
  done

  echo "All models downloaded."
}

if [ "${MINOR_GUARD_PROVIDER:-opencv}" == "ml_safe_detector" ]; then
  preload_models_cache
fi

WORKERS="--workers ${WORKER_INSTANCES:-1}"


echo "Starting Uvicorn... ${WORKERS}"
python -m uvicorn --app-dir /app/server/main.py --host 0.0.0.0  --port ${APP_PORT:-8003} server.main:app ${WORKERS}