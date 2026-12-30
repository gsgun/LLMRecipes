# Dual-Resident Orion — launch (WSL2 Docker Desktop)
# Superseded by sole-resident :8888 / :8894 split. Verbatim launch commands from README.md.
# Requires named volumes: tfdata, medgemma2_nvfp4.
# 1. Cyber-Frost-35B-FP8 (:8888, 384K x 6, TensorFold)
sudo docker run -d --name qwen4-35b-a3b-fp8 --gpus all --ipc host \
  -p 8888:8888 --restart unless-stopped \
  -v tfdata:/data:ro \
  --entrypoint /opt/tensorfold/native/bin/tensorfold-native tensorfold:source \
  serve /data/snapshots/dd99f578ab0e88d2e55eed13ee297dd5662b9953 \
  --name Cyber-Frost-35B-FP8 --host 0.0.0.0 --port 8888 \
  --context 393216 --kv-cache fp8 --parallel 6 --max-tokens 8192 \
  --temperature 0.6 --top-p 0.95 --top-k 20 --backend cuda --thinking

# 2. MedGemma-2-26B-A4B NVFP4 (:8890, 128K x 4, SGLang)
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
