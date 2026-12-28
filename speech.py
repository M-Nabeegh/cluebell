"""All audio crossing the call boundary is raw mono G.711 μ-law at 8000 Hz."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import audioop
import json
from functools import lru_cache
from pathlib import Path

import onnxruntime as ort
from piper_tts import PiperConfig, PiperVoice, SynthesisConfig
import vosk

MODELS = Path(__file__).resolve().parent / "models"
SILENCE = b"\xff" * 160
FRAME = len(SILENCE)  # 20 ms


class Speech:
    """One instance for a single demo worker. Serialize synthesis and ASR."""
    def __init__(self):
        voice = MODELS / "en_US-ljspeech-medium.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.voice = PiperVoice(
            session=ort.InferenceSession(str(voice), options, providers=["CPUExecutionProvider"]),
            config=PiperConfig.from_dict(json.loads(Path(str(voice) + ".json").read_text())),
        )
        vosk.SetLogLevel(-1)
        self.model = vosk.Model(str(MODELS / "vosk-model-small-en-us-0.15"))

    @lru_cache(maxsize=60)
    def say(self, text, caller=False):
        # Two speaking rates, same model. No cloud voice or caller recording.
        settings = SynthesisConfig(length_scale=1.10 if caller else 0.98,
                                   noise_scale=0.0 if caller else 0.33, noise_w_scale=0.0 if caller else 0.10, volume=0.75)
        parts = []
        for chunk in self.voice.synthesize(text, syn_config=settings):
            pcm = audioop.ratecv(chunk.audio_int16_bytes, 2, 1, chunk.sample_rate, 8000, None)[0]
            parts.append(audioop.lin2ulaw(pcm, 2))
        return (SILENCE * 7).join(parts)

    def hear(self, samples, grammar=None):
        rec = (vosk.KaldiRecognizer(self.model, 16000, json.dumps(grammar))
               if grammar else vosk.KaldiRecognizer(self.model, 16000))
        pcm = audioop.ulaw2lin(samples, 2)
        pcm = audioop.ratecv(pcm, 2, 1, 8000, 16000, None)[0]
        rec.AcceptWaveform(pcm)
        return json.loads(rec.FinalResult())["text"].strip()
