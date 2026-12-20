#!/usr/bin/env bash
# Stop the warpgrid NemoChonk TP2 rank on this node (or: systemctl --user stop nemochonk-tp2.service)
pkill -f 'warpgrid.*--tp-size 2' && echo "[nemochonk] warpgrid stopped" || true
