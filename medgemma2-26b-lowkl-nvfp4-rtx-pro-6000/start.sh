# MedGemma-2-26B-A4B-it low-KL NVFP4 — launch (WSL2 Docker Desktop)
# Verbatim launch command from README.md. Requires named volume medgemma2_nvfp4
# staged with the low-KL NVFP4 weights (see AGENT-BUILD-NOTES.md for the
# tar-over-stdin staging pattern).
sudo docker volume create medgemma2_nvfp4
sudo docker run -d --name medgemma2-26b-nvfp4 --gpus all --ipc host \
  -p 8890:8890 --restart unless-stopped \
  -v medgemma2_nvfp4:/data:ro \
  lmsysorg/sglang:qwen4 \
  python3 -m sglang.launch_server \
  --model-path /data \
  --served-model-name MedGemma-2-26B-NVFP4 \
  --host 0.0.0.0 --port 8890 \
  --context-length 131072 \
  --max-running-requests 4 \
  --mem-fraction-static 0.50 \
  --moe-runner-backend flashinfer_cutlass \
  --trust-remote-code
