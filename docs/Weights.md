# Weights and licence

## What the engine loads

`$HARU_MODELS_DIR/higurashi-ai/Haru-4B/` (default `~/Library/Caches/models`), from
[`higurashi-ai/Haru-4B`](https://huggingface.co/higurashi-ai/Haru-4B) pinned at revision
`8d6e83bc` (`HaruWeights`, `Sources/HaruCore/Loading/HaruWeights.swift`):

| File | Size | Content |
|---|---:|---|
| `model.safetensors` | 10.54 GB | bf16, 1022 tensors: Qwen3.5-4B backbone, audio projectors, MeanFlow head, VibeVoice codec |
| `tokenizer.json` | 20 MB | text tokenizer |
| `config.json` | 2.7 kB | architecture |
| `tokenizer_config.json` | 0.5 kB | special tokens |

```bash
haru download            # resumable; sizes checked
haru download --verify   # SHA-256 of every local file (reads 10.5 GB)
haru info --plan         # checkpoint inventory and the conversion plan against the model's parameters
```

Sizes and SHA-256 of the four files are pinned in the code: `haru info` and `haru download` check the
sizes, `--verify` the hashes.

## Precision

`bf16` is the default, as published. `--precision int8` quantizes the backbone to 8 bits at load
(6.6 GB active in MLX instead of 10.5; the load peaks at 10.8 GB because bf16 is loaded first).
`fp32` is for parity measurements. No prequantized pack is published. Community reports say 4-bit
breaks this model, and the port does not offer it.

## Licences

- Weights `higurashi-ai/Haru-4B`: Apache-2.0, downloaded separately from Hugging Face and never
  distributed with this repository.
- Code: MIT (`LICENSE`); parts derived from higurashi-ai/Haru (architecture, session, Core Audio
  client, card templates in `Sources/HaruCore/Resources/Cards`) are Apache-2.0, see
  [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md).
- Voices: no voice clip ships with this repository. Voices made in Haru Studio with Voxtral TTS fall
  under Voxtral's CC BY-NC 4.0 and stay on the Mac that made them.
