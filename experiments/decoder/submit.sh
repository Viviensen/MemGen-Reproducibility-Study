#!/bin/bash
# Submit this TIGER variant's runs (settings in config.sh); see ../common/submit_variant.sh.
# Usage: bash experiments/decoder/submit.sh [--dry-run] [--datasets=Beauty,Sports] [--seeds=2024]
here="$(dirname "${BASH_SOURCE[0]}")"
exec bash "$here/../common/submit_variant.sh" "$here/config.sh" "$@"
