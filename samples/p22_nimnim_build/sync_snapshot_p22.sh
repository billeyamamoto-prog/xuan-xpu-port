#!/bin/bash
# Phase 22: push the xpu/phase22/snapshot to B70 at /tmp/xuan-xpu-p22.
# (Rebuildable from the snapshot + phase-22 patches; see xpu/phase22/patches/README.md.)
set -e
SNAP=$(cd "$(dirname "$0")/../../xpu/phase22/snapshot" && pwd)
tar cf /tmp/p22snap.tar -C "$SNAP" .
scp -q /tmp/p22snap.tar b70:/tmp/p22snap.tar
ssh b70 'rm -rf /tmp/xuan-xpu-p22 && mkdir -p /tmp/xuan-xpu-p22 && cd /tmp/xuan-xpu-p22 && tar xf /tmp/p22snap.tar'
