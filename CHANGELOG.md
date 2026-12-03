# Changelog

From 2026-12-04, changes reach `main` as squashed commits merged through a pull request (`main` is
protected); a published version gets a tag and a GitHub release. No version has been published yet.

## Unreleased — 2026-11-17 → 2026-12-04

The port, Jalons 0 to 4, pushed directly to `main` before it was protected.

- **Weights**: `haru info`, `haru download` — the four Haru-4B files pinned to revision `8d6e83bc`
  with SHA-256, resumable; conversion plan checked on the real header (898 parameters, 0 mismatch).
- **Prompt and sampling**: character cards in nine languages, system-prompt token ids identical to
  haru_mlx (`haru card`); `NoiseSource`, same seed, same draws as haru_mlx.
- **Model**: VibeVoice codec in Swift (causal, streaming, bf16 bit-exact with haru_mlx); Qwen3.5
  backbone (Gated DeltaNet kernel, gated attention, KV cache), audio projectors, MeanFlow head (fp32
  parity ~1e-5).
- **Session**: `DuplexSession` (card, voice and room tone, DRY, fp32 PAD/EOP); `haru run` offline,
  `--seeds`; 410-frame forced replay against haru_mlx, same sampled token at every fp32 frame.
- **Live, in-process**: `MLXWorker` thread, `HaruEngine`, `LiveConversation` pump, `HaruAudio` (Core
  Audio, upstream's client); `haru talk`, `haru simulate`. Continuous polling in the pump: step
  44.3 / 44.9 ms (bf16, p50 / p99 over 5 min), reply latency 65 ms on a virtual device.
- **Audio**: echo cancellation (voice processing), device rate follow-up, hot-plug, adaptive speech
  threshold, `haru echo-test`.
- **Turns**: `TurnDetector`, `haru turns`; a Haru segment answers at most one utterance.
- **Prompter**: lines imposed on Haru's text stream (`textOverride`, `haru run --steer`,
  `--steer-plan`), mute restart, interruption, exclusive by default (25/25 lines said in English and
  in French); `Scripts/prompter/offline.py`.
- **Haru Studio**: card in nine languages, ten character profiles, reference voices (file, recording
  from a script, macOS synthesis, Voxtral TTS), devices, eagerness, temperature, live transcript and
  log, timeline of turns, live prompter (Apple speech recognition + local LLM server), system panel
  (CPU, GPU, Neural Engine, memory), WAV export; `Scripts/package-app.sh`.
- **Docs**: README, `docs/` guides (CLI, API, Studio, Benchmarks, Weights), knowledge base.
