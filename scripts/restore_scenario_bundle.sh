#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/restore_scenario_bundle.sh --bundle artifacts/cuj-...tar.gz [--dest DIR] [--force]

Restores a packaged CUJBench scenarios archive into the target directory.

Defaults:
  --dest .      Extract into the current repository root.
  --force       Overwrite existing files. Without this flag, extraction uses
                tar --skip-old-files to preserve any existing scenario files.
EOF
}

BUNDLE=""
DEST="."
FORCE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bundle)
      BUNDLE="${2:-}"
      shift 2
      ;;
    --dest)
      DEST="${2:-}"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "$BUNDLE" ]]; then
  echo "--bundle is required" >&2
  usage >&2
  exit 1
fi

if [[ ! -f "$BUNDLE" ]]; then
  echo "Bundle not found: $BUNDLE" >&2
  exit 1
fi

mkdir -p "$DEST"

if [[ $FORCE -eq 1 ]]; then
  tar -xzf "$BUNDLE" -C "$DEST"
else
  if tar --help 2>/dev/null | grep -q -- "--skip-old-files"; then
    tar --skip-old-files -xzf "$BUNDLE" -C "$DEST"
  else
    tar -xzkf "$BUNDLE" -C "$DEST"
  fi
fi

echo "Restored bundle: $BUNDLE"
echo "Destination: $DEST"
if [[ $FORCE -eq 0 ]]; then
  echo "Existing files were preserved during extraction."
fi
