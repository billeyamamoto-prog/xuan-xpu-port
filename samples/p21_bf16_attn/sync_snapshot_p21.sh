#!/bin/bash
# Phase 21: sync the workspace snapshot to B70 /tmp/xuan-xpu-p21.
# Run from the workspace root (xuan-xpu-port).
set -eu
tar cf /tmp/p21snap.tar -C xpu/phase21/snapshot .
scp -q /tmp/p21snap.tar b70:/tmp/p21snap.tar
ssh b70 'rm -rf /tmp/xuan-xpu-p21 && mkdir -p /tmp/xuan-xpu-p21 && cd /tmp/xuan-xpu-p21 && tar xf /tmp/p21snap.tar'
echo "synced /tmp/xuan-xpu-p21 ($(ssh b70 'du -sh /tmp/xuan-xpu-p21'))"
