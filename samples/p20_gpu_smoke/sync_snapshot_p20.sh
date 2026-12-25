#!/bin/bash
# Phase 20: sync the workspace snapshot to B70 /tmp/xuan-xpu-p20 (no bot-2 touched).
# Run from the workspace root (xuan-xpu-port).
set -eu
tar cf /tmp/p20snap.tar -C xpu/phase20/snapshot .
scp -q /tmp/p20snap.tar b70:/tmp/p20snap.tar
ssh b70 'rm -rf /tmp/xuan-xpu-p20 && mkdir -p /tmp/xuan-xpu-p20 && cd /tmp/xuan-xpu-p20 && tar xf /tmp/p20snap.tar'
echo "synced /tmp/xuan-xpu-p20 ($(ssh b70 'du -sh /tmp/xuan-xpu-p20'))"
