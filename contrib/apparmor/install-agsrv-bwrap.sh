#!/usr/bin/env bash
# Install a dedicated, AppArmor-profiled copy of bubblewrap (bwrap) so that
# agsrv's fail-closed Claude Bash sandbox works on Ubuntu releases that ship
# the restrictive bwrap-userns-restrict AppArmor profile.
#
# Usage (run as root):
#   sudo ./contrib/apparmor/install-agsrv-bwrap.sh --user agsrv \
#     [--env-file /etc/agsrv.env] \
#     [--service agsrv.service] \
#     [--user-service] \
#     [--health-url http://127.0.0.1:8000/health]

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROFILE_SRC="${SCRIPT_DIR}/agsrv_bwrap"
BWRAP_SRC="/usr/bin/bwrap"
BWRAP_DST="/usr/local/libexec/agsrv-bwrap/bwrap"
PROFILE_DST="/etc/apparmor.d/agsrv_bwrap"

TARGET_USER=""
ENV_FILE=""
SERVICE_NAME=""
USER_SERVICE=0
HEALTH_URL=""

usage() {
  cat <<'EOF'
Usage: install-agsrv-bwrap.sh --user <user> [options]

Options:
  --user <user>        Non-root service user that runs agsrv (required)
  --env-file <path>    Prepend the dedicated bwrap dir to PATH in this env file
  --service <name>     Restart this systemd unit after installation
  --user-service       Restart --service under the target user's systemd instance
  --health-url <url>   Poll this health endpoint after restarting --service
  --bwrap-src <path>   Source bwrap binary (default: /usr/bin/bwrap)
  -h, --help           Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user)
      [[ $# -ge 2 ]] || { echo "ERROR: --user requires an argument" >&2; exit 2; }
      TARGET_USER="$2"
      shift 2
      ;;
    --env-file)
      [[ $# -ge 2 ]] || { echo "ERROR: --env-file requires an argument" >&2; exit 2; }
      ENV_FILE="$2"
      shift 2
      ;;
    --service)
      [[ $# -ge 2 ]] || { echo "ERROR: --service requires an argument" >&2; exit 2; }
      SERVICE_NAME="$2"
      shift 2
      ;;
    --user-service)
      USER_SERVICE=1
      shift
      ;;
    --health-url)
      [[ $# -ge 2 ]] || { echo "ERROR: --health-url requires an argument" >&2; exit 2; }
      HEALTH_URL="$2"
      shift 2
      ;;
    --bwrap-src)
      [[ $# -ge 2 ]] || { echo "ERROR: --bwrap-src requires an argument" >&2; exit 2; }
      BWRAP_SRC="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${EUID}" -ne 0 ]]; then
  echo "ERROR: must be run as root (use sudo)." >&2
  exit 1
fi

if [[ -z "${TARGET_USER}" ]]; then
  echo "ERROR: --user is required." >&2
  usage >&2
  exit 2
fi

if [[ "${TARGET_USER}" == "root" ]]; then
  echo "ERROR: --user must be an unprivileged service user, not root." >&2
  exit 1
fi

if ! id "${TARGET_USER}" >/dev/null 2>&1; then
  echo "ERROR: user '${TARGET_USER}' does not exist." >&2
  exit 1
fi

if [[ ! -f "${PROFILE_SRC}" ]]; then
  echo "ERROR: AppArmor profile not found at ${PROFILE_SRC}." >&2
  exit 1
fi

if [[ ! -x "${BWRAP_SRC}" ]]; then
  echo "ERROR: ${BWRAP_SRC} not found (install the bubblewrap package first)." >&2
  exit 1
fi

if ! command -v apparmor_parser >/dev/null 2>&1; then
  echo "ERROR: apparmor_parser not found." >&2
  exit 1
fi

BWRAP_DIR="$(dirname -- "${BWRAP_DST}")"
TARGET_GROUP="$(id -gn "${TARGET_USER}")"

echo "==> [1/4] Installing dedicated bwrap binary at ${BWRAP_DST}"
install -d -m 0750 -o root -g "${TARGET_GROUP}" "${BWRAP_DIR}"
install -m 0750 -o root -g "${TARGET_GROUP}" "${BWRAP_SRC}" "${BWRAP_DST}"
if [[ -L "${BWRAP_DST}" ]]; then
  echo "ERROR: ${BWRAP_DST} must be a regular file, not a symlink." >&2
  exit 1
fi

echo "==> [2/4] Installing and loading AppArmor profile ${PROFILE_DST}"
install -m 0644 -o root -g root "${PROFILE_SRC}" "${PROFILE_DST}"
apparmor_parser -r "${PROFILE_DST}"

echo "==> [3/4] Verifying user-namespace confinement as ${TARGET_USER}"
if ! ATTR_OUT="$(runuser -u "${TARGET_USER}" -- "${BWRAP_DST}" --unshare-user --ro-bind / / --proc /proc -- /bin/cat /proc/self/attr/current)"; then
  echo "ERROR: ${BWRAP_DST} --unshare-user failed as ${TARGET_USER}." >&2
  exit 1
fi
echo "    /proc/self/attr/current = ${ATTR_OUT}"
if [[ "${ATTR_OUT}" == *unpriv_bwrap* ]]; then
  echo "ERROR: bwrap is still confined by unpriv_bwrap; check ${PROFILE_DST}." >&2
  exit 1
fi

echo "==> [4/4] Updating service environment and restarting (if requested)"
if [[ -n "${ENV_FILE}" ]]; then
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "ERROR: env file not found: ${ENV_FILE}" >&2
    exit 1
  fi
  TS="$(date +%Y%m%d-%H%M%S)"
  cp -a "${ENV_FILE}" "${ENV_FILE}.bak.${TS}"

  if grep -qE '^PATH=' "${ENV_FILE}"; then
    CURRENT_PATH="$(grep -E '^PATH=' "${ENV_FILE}" | tail -n 1 | sed 's/^PATH=//')"
    case ":${CURRENT_PATH}:" in
      *":${BWRAP_DIR}:"*)
        echo "    ${ENV_FILE} already includes ${BWRAP_DIR} in PATH."
        ;;
      *)
        NEW_PATH="${BWRAP_DIR}:${CURRENT_PATH}"
        TMP_ENV="$(mktemp "${ENV_FILE}.tmp.XXXXXX")"
        awk -v new_path="PATH=${NEW_PATH}" '
          BEGIN { replaced = 0 }
          /^PATH=/ && !replaced { print new_path; replaced = 1; next }
          { print }
        ' "${ENV_FILE}" > "${TMP_ENV}"
        chown --reference="${ENV_FILE}" "${TMP_ENV}"
        chmod --reference="${ENV_FILE}" "${TMP_ENV}"
        mv "${TMP_ENV}" "${ENV_FILE}"
        echo "    Prepended ${BWRAP_DIR} to PATH in ${ENV_FILE}."
        ;;
    esac
  else
    printf '\nPATH=%s:/usr/local/bin:/usr/bin:/bin\n' "${BWRAP_DIR}" >> "${ENV_FILE}"
    echo "    Appended PATH with ${BWRAP_DIR} to ${ENV_FILE}."
  fi
fi

if [[ -n "${SERVICE_NAME}" ]]; then
  if [[ "${USER_SERVICE}" -eq 1 ]]; then
    TARGET_UID="$(id -u "${TARGET_USER}")"
    runuser -u "${TARGET_USER}" -- \
      env "XDG_RUNTIME_DIR=/run/user/${TARGET_UID}" \
      systemctl --user restart "${SERVICE_NAME}"
  else
    systemctl restart "${SERVICE_NAME}"
  fi
  echo "    Restarted ${SERVICE_NAME}."
fi

if [[ -n "${HEALTH_URL}" ]]; then
  HEALTH_OK=0
  for _ in $(seq 1 15); do
    if curl -fsS --max-time 2 "${HEALTH_URL}" >/dev/null 2>&1; then
      HEALTH_OK=1
      break
    fi
    sleep 1
  done
  if [[ "${HEALTH_OK}" -ne 1 ]]; then
    echo "ERROR: health check failed for ${HEALTH_URL}." >&2
    exit 1
  fi
  echo "    Health check passed: ${HEALTH_URL}"
fi

echo "==> Done. Ensure ${BWRAP_DIR} precedes /usr/bin in the agsrv service PATH."
