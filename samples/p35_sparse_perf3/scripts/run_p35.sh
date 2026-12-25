#!/bin/bash
# LABEL=... TMO=... REF_ROWS=... EXACT_SET_CHECK=... run_p35.sh <bin> [args...]
LABEL=${LABEL:?label}
cd /tmp/xuan-xpu-p35
EXACT_SET_CHECK=${EXACT_SET_CHECK:-0} OUTDIR=/tmp/xuan-xpu-p35/logs TMO=${TMO:-120} bash scripts/run_gated_p35.sh "$LABEL" "$@" 2>&1 | grep -E 'REF rows|RESULT|stats ok|stats2|stats3|stats_expect|GATE|finite=|exact_cnt|rc=|dmesg Engine|error|FATAL|budget|effective|warmup|TIMING|device|refuse|REFUSE'
