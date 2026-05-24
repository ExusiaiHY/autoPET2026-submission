#!/usr/bin/env bash

set -euo pipefail

if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  SCRIPT_PATH="${BASH_SOURCE[0]}"
  if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    SOURCED=0
  else
    SOURCED=1
  fi
elif [[ -n "${ZSH_VERSION:-}" ]]; then
  SCRIPT_PATH="${(%):-%N}"
  case "${ZSH_EVAL_CONTEXT:-}" in
    *:file) SOURCED=1 ;;
    *) SOURCED=0 ;;
  esac
else
  SCRIPT_PATH="${0}"
  SOURCED=0
fi

if [[ "${SOURCED}" -ne 1 ]]; then
  echo "Run this script with: source scripts/nnunetv2_env.sh" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${SCRIPT_PATH}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

normalize_path() {
  local raw_path="$1"
  if [[ "${raw_path}" = /* ]]; then
    printf '%s\n' "${raw_path}"
  else
    printf '%s\n' "${PROJECT_ROOT}/${raw_path#./}"
  fi
}

if [[ ! -f "${PROJECT_ROOT}/.venv/bin/activate" ]]; then
  echo "Missing virtual environment at ${PROJECT_ROOT}/.venv" >&2
  return 1
fi

if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

export DATA_ROOT="$(normalize_path "${DATA_ROOT:-data}")"
export NNUNET_RAW="$(normalize_path "${NNUNET_RAW:-data/nnunet_raw}")"
export NNUNET_PREPROCESSED="$(normalize_path "${NNUNET_PREPROCESSED:-outputs/nnunet_preprocessed}")"
export NNUNET_RESULTS="$(normalize_path "${NNUNET_RESULTS:-outputs/nnunet_results}")"
export NNUNET_DATASET_ID="${NNUNET_DATASET_ID:-Dataset501_AutoPET2026}"
export NNUNET_CONFIGURATION="${NNUNET_CONFIGURATION:-3d_fullres}"
export NNUNET_TRAINER="${NNUNET_TRAINER:-nnUNetTrainer}"
export NNUNET_PLANS="${NNUNET_PLANS:-nnUNetPlans}"
export NNUNET_FOLD="${NNUNET_FOLD:-0}"

mkdir -p "${NNUNET_RAW}" "${NNUNET_PREPROCESSED}" "${NNUNET_RESULTS}"

# shellcheck disable=SC1091
source "${PROJECT_ROOT}/.venv/bin/activate"

export nnUNet_raw="${NNUNET_RAW}"
export nnUNet_preprocessed="${NNUNET_PREPROCESSED}"
export nnUNet_results="${NNUNET_RESULTS}"

echo "nnU-Net v2 environment ready"
echo "  VIRTUAL_ENV=${VIRTUAL_ENV}"
echo "  nnUNet_raw=${nnUNet_raw}"
echo "  nnUNet_preprocessed=${nnUNet_preprocessed}"
echo "  nnUNet_results=${nnUNet_results}"
echo "  NNUNET_DATASET_ID=${NNUNET_DATASET_ID}"
