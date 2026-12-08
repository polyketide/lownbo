#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
lownbo suggest examples/demo/round1_campaign.json --batch 4 --acq ei > examples/demo/round2_suggestions.json
