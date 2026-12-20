#!/usr/bin/env bash
PORT="${PORT:-8020}"
curl -s -m 10 -o /dev/null -w 'health: %{http_code}\n' "http://127.0.0.1:${PORT}/health"
curl -s -m 10 "http://127.0.0.1:${PORT}/v1/models" | head -c 200; echo
