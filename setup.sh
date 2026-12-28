#!/usr/bin/env bash
# Public, unauthenticated downloads only. No account or telephone configuration.
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p .tmp .cache models
export TMPDIR="$PWD/.tmp" UV_CACHE_DIR="$PWD/.cache/uv" XDG_CACHE_HOME="$PWD/.cache"
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1
if [ ! -x .venv/bin/python ]; then
    uv venv --python 3.12 --no-python-downloads .venv
fi
uv pip install --python .venv/bin/python -r requirements.txt

fetch_asset() {
    local src="$1" file="$2" digest="$3"
    if printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status 2>/dev/null; then
        return
    fi
    local tmp
    tmp="$(mktemp)"
    curl --fail --silent --show-error --location --retry 3 --proto '=https' "$src" -o "$tmp"
    printf '%s  %s\n' "$digest" "$tmp" | sha256sum --check
    mv "$tmp" "$file"
}
voice="en_US-ljspeech-medium.onnx"
base="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/medium"
fetch_asset "$base/$voice" "models/$voice" 6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22
fetch_asset "$base/$voice.json" "models/$voice.json" 141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860
fetch_asset https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip .tmp/vosk.zip 30f26242c4eb449f948e42cb302dd7a686cb29a3423a8367f99ff41780942498
.venv/bin/python -m zipfile -e .tmp/vosk.zip models
echo 'Ready. Start the local demo with ./run demo'
