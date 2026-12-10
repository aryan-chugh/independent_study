"""Batch Indic Parler-TTS synthesis, run inside the separate TTS venv.

    <venv-tts>/bin/python experiments/ada/tts_parler.py jobs.json

``jobs.json`` is a list of ``{"text", "description", "out"}``. Parler-TTS pins an
old transformers release, so it lives in its own environment and the main
pipeline calls this script instead of importing it. Existing outputs are skipped.
"""
import json
import os
import sys

MODEL = "ai4bharat/indic-parler-tts"


def main() -> None:
    import soundfile as sf
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    jobs = [j for j in json.load(open(sys.argv[1], encoding="utf-8")) if not os.path.exists(j["out"])]
    if not jobs:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[parler] {len(jobs)} clips on {dev}", flush=True)
    if dev == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES", "") not in ("", "-1"):
        # Exclusive-process GPU already held by the parent (job 75900): about 40x slower than on the GPU.
        print("[parler] WARNING: a GPU is assigned but CUDA failed to start here; is the parent holding it?",
              flush=True)
    model =ParlerTTSForConditionalGeneration.from_pretrained(MODEL).to(dev)
    tok = AutoTokenizer.from_pretrained(MODEL)
    desc_tok = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    for k, j in enumerate(jobs):
        d = desc_tok(j["description"], return_tensors="pt").to(dev)
        p = tok(j["text"], return_tensors="pt").to(dev)
        with torch.no_grad():
            audio = model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                   prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        os.makedirs(os.path.dirname(j["out"]), exist_ok=True)
        sf.write(j["out"], audio.cpu().numpy().squeeze(), model.config.sampling_rate)
        print(f"[parler] {k + 1}/{len(jobs)} {j['out']}", flush=True)


if __name__ == "__main__":
    main()
