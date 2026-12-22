# rtx (GSGun-RTX, RTX Spark N1X sm_121) overrides for Muse-Glimmer-1.5 recipe
# Blackfrost DERISKED-NVFP4 checkpoint + DFlash-2 drafter, native TensorFold build.
DERISKED=1
MODEL_DIR=/root/models/Muse-Glimmer-1.5-30B-DERISKED-NVFP4
DRAFTER_DIR=/root/models/Muse-Glimmer-1.5-30B-NVFP4-assistant
RUNTIME=native
NATIVE_BIN=/root/glimmer-build/TensorFold/zig-out/native/bin/tensorfold-native
SM=121
PORT=8007
SERVED_NAME=Muse-Glimmer-1.5-DERISKED
CONTEXT=262144
PARALLEL=4
MAX_TOKENS=65536
THINKING=1
DRAFTS=1
VISION=1
VISION_MAX_IMAGES=8
AUTO_DOWNLOAD=1
HOST=0.0.0.0
API_KEY=0