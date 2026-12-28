# Third-party components

Keep models, environments, caches and generated output out of source packages. The setup script obtains weights separately and verifies SHA-256 digests.

| Component | License and provenance |
| --- | --- |
| [Vosk API](https://github.com/alphacep/vosk-api) and [vosk-model-small-en-us-0.15](https://alphacephei.com/vosk/models) | Apache-2.0 for API and this model. The wheel's short license field says UNKNOWN. Consult the upstream license. |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | GPL-3.0-or-later in installed piper-tts metadata. Includes [eSpeak NG](https://github.com/espeak-ng/espeak-ng) phonemization. The package includes an Apache-2.0 g2pW notice. |
| [en_US-ljspeech-medium](https://huggingface.co/rhasspy/piper-voices/blob/main/en/en_US/ljspeech/medium/MODEL_CARD) | The rhasspy/piper-voices repository is tagged MIT. The voice card identifies [LJ Speech](https://keithito.com/LJ-Speech-Dataset/) as public-domain training data. This is separate from the engine license. |
| [Twilio Python SDK](https://github.com/twilio/twilio-python) | MIT. Used for signature validation and TwiML generation. Service terms are separate. |
| [CPython 3.12](https://docs.python.org/3.12/license.html) | Python Software Foundation license and included notices. Includes audioop and sqlite3. |
| [uv](https://github.com/astral-sh/uv) | MIT or Apache-2.0. Installation tool only. |

## Pinned Python environment

These groups cover requirements.txt using installed metadata and the upstream Vosk license. Consult wheel license files for attribution and bundled native library notices, particularly NumPy and ONNX Runtime. Versions are pinned in requirements.txt.

| License | Distributions |
| --- | --- |
| Apache-2.0 | aiosignal, flatbuffers, frozenlist, multidict, propcache, requests, vosk, yarl |
| Apache-2.0 AND MIT | aiohttp |
| Apache-2.0 OR BSD-2-Clause | packaging |
| BSD-3-Clause | idna, protobuf, pycparser, websockets |
| BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | numpy |
| GPL-3.0-or-later | piper-tts |
| MIT | aiohttp-retry, attrs, charset-normalizer, onnxruntime, pathvalidate, pyjwt, srt, twilio, urllib3 |
| MIT-0 | cffi |
| MPL-2.0 | certifi |
| MPL-2.0 AND MIT | tqdm |
| PSF-2.0 | aiohappyeyeballs, typing-extensions |

The optional browser check uses [Playwright](https://github.com/microsoft/playwright-python) (Apache-2.0), greenlet (MIT and PSF notices) and a separately installed Chromium headless shell (BSD-style and third-party notices). These tools are outside the runtime environment.

## Scope

Cluebell imports Piper directly. [GPL-3.0-or-later](LICENSE) applies to the original Cluebell project. Dependencies, model weights and training data retain their respective terms. The source distribution includes no third-party packages, model files or recordings.
