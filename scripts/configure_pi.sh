#!/usr/bin/env bash
# Register the local llama.cpp server as a "llama-cpp" provider for the pi
# coding agent, with the qwen model id. Idempotent; backs up models.json.
#
# pi stores provider config in ~/.pi/agent/models.json (NVIDIA pi /
# @earendil-works/pi-coding-agent). Custom OpenAI-compatible endpoints are
# declared there with baseUrl + api="openai-completions".
#
# Run once before scripts/run_pi.sh.
set -euo pipefail

PI_AGENT_DIR="${PI_CODING_AGENT_DIR:-$HOME/.pi/agent}"
MODELS_JSON="$PI_AGENT_DIR/models.json"
LLAMACPP_PORT="${LLAMACPP_PORT:-8080}"
MODEL_ID="${MODEL_ID:-ternary-bonsai-2-27b}"
# Preserve the existing Ornith entry users of the Cocore gist already have.
ORCHESTRATOR_MODEL_ID="${ORCHESTRATOR_MODEL_ID:-deepreinforce-ai/Ornith-1.0-9B-GGUF:Q4_K_M}"

mkdir -p "$PI_AGENT_DIR"

# Build the llama-cpp provider block; merge with any existing models.json.
python3 - "$MODELS_JSON" "$LLAMACPP_PORT" "$MODEL_ID" "$ORCHESTRATOR_MODEL_ID" <<'PY'
import json, os, sys

path, port, model_id, ornith = sys.argv[1:5]

def block():
    return {
        "llama-cpp": {
            "baseUrl": "http://localhost:%s/v1" % port,
            "api": "openai-completions",
            "apiKey": "none",
            "models": [
                {"id": ornith},
                {"id": model_id},
            ],
        }
    }

if os.path.exists(path):
    with open(path) as f:
        data = json.load(f)
else:
    data = {}
data.setdefault("providers", {})["llama-cpp"] = block()["llama-cpp"]
with open(path + ".bak", "w") as f:
    json.dump(data, f, indent=2)
with open(path, "w") as f:
    json.dump(data, f, indent=2)
print("wrote", path)
print(json.dumps(data["providers"]["llama-cpp"], indent=2))
PY
