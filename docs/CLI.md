# `haru` command line

Binary produced by `Scripts/check-build.sh` (xcodebuild Release, never `swift build` for a binary:
MLX's `default.metallib` would not be found): `.xcodebuild/Build/Products/Release/haru`.
`haru <command> --help` always prints the full option list.

## Commands

| Command | Role |
|---|---|
| `info` | checks the local checkpoint (`config.json`, safetensors header) and prints its inventory; `--plan` also checks the weight conversion plan |
| `download` | downloads the four pinned Haru-4B files (10.5 GB, resumable); `--verify` checks every SHA-256 instead of sizes only |
| `card` | renders a character card in one of the nine languages and prints its system-prompt tokens (`--ids` for the ids) |
| `run` | offline conversation: the user's recording in, the model's audio (24 kHz WAV) out |
| `talk` | live conversation on this Mac's microphone and speakers; Ctrl-C or `--seconds` ends it, then prints reply latency and step percentiles |
| `devices` | lists the audio devices (inputs, outputs, rate) |
| `simulate` | replays a recording into the live path on the wall clock (no audio devices): step times, frames late |
| `turns` | turns of a stereo conversation (user left, Haru right): segments and reply delays |
| `echo-test` | plays a clip through the speakers and measures how much returns into the microphone (sound plays) |

## Options shared by `run`, `talk` and `simulate`

| Option | Default | |
|---|---|---|
| `--model <dir>` | `$HARU_MODELS_DIR/higurashi-ai/Haru-4B` | checkpoint directory |
| `--precision bf16\|fp32\|int8` | `bf16` | `bf16` as published; `fp32` for parity; `int8` quantizes the backbone at load |
| `--language <code>` | `en` | card language: `ja`, `en`, `zh`, `ko`, `es`, `fr`, `de`, `pt`, `ru` |
| `--card-file <json>` | the language's example card | `persona`, `name`, `gender`, `backchannel`, `other_name`, `relationship`, `situation` |
| `--system-prompt <text>` | | raw system prompt instead of a card |
| `--voice <file>` | `$HARU_TEST_VOICE` | voice reference, 3 s to 3 min of one speaker, any format AVFoundation reads |

## `run`

```bash
haru run user.wav reply.wav --voice voice.wav --stereo --transcript reply.jsonl
haru run user.wav 'out/{seed}.wav' --seeds 10 --eop-bias 1     # ten seeds, one load
```

Sampling: `--guidance-scale` (audio guidance, 1-2, default 1.5), `--temperature` (0.7), `--top-k` (25),
`--seed`, `--eop-bias` (> 0: Haru takes the turn sooner). `--speak-first`: the model opens.
`--stereo`: user left, model right. `--transcript`: per-frame text and tokens as JSON lines.

**Prompter** (lines imposed on Haru's text stream, said in its own voice; see
[the investigation](knowledge/investigations/souffleur-forcage-texte.md), in French):

| Option | Default | |
|---|---|---|
| `--steer <line>` / `--steer-after <s>` | | one line, said no earlier than this time |
| `--steer-plan <jsonl>` | | several lines: `{"at": seconds, "text": line}` |
| `--steer-when now\|eop` | `now` | make Haru speak at the line's time, or wait for it to take the turn |
| `--steer-hold <s>` | 3.0 | forced text silence after a line |
| `--steer-retries <n>` | 1 | start-overs when the voice stays mute |
| `--steer-turn-wait <frames>` | 0 | frames to wait for Haru's own start-speaking token |
| `--steer-free` | off | let Haru speak on its own between lines (by default its text is held on PAD) |
| `--steer-chunked` | off | phrase by phrase with pauses (measured worse; experiments only) |

`Scripts/prompter/offline.py` closes the loop offline: transcription → local LLM → `--steer-plan`.

## `talk`

```bash
haru devices
haru talk --voice voice.wav --language fr --input "MacBook Pro Microphone" --echo-cancellation
```

`--input` / `--output`: device names (default: the system's). `--buffer-ms` (device buffer, 2),
`--margin-ms` (playback slack for a late step, 15). `--echo-cancellation`: Apple's voice-processing
unit, for speakers without headphones (without it Haru hears itself). `--guidance-scale`,
`--speak-first`, `--seconds`.

The end-of-session report gives the reply latency on the audio clock (ADC of the last user sample →
DAC of the first answering sample: median, p95, broken down into input, engine, output queue,
output), underruns, and step p50 / p99 / max.

## `simulate`, `turns`, `echo-test`

```bash
haru simulate user.wav conversation.wav --steps-json steps.json   # --block 128 samples at 48 kHz
haru turns conversation.wav --transcript reply.jsonl              # --threshold-db -40, --json
haru echo-test voice.wav --echo-cancellation --heard heard.wav    # --lead 3 s of noise floor
```

## Environment variables

| Variable | |
|---|---|
| `HARU_MODELS_DIR` | models directory (default `~/Library/Caches/models`); also enables the real-weight tests |
| `HARU_TEST_VOICE` | default voice reference (a local file, never in the repository) |
| `HARU_CACHE_LIMIT_MB` | MLX buffer cache limit (default 1024, as upstream) |
| `HARU_WARM_MS` | how long before a frame is due the live pump starts polling (default 140) |
| `HARU_SIM_DEBUG` | `simulate` prints every frame more than 80 ms late |
| `HARU_PARITY_DIR` | haru_mlx dumps for the parity tests |
| `HARU_TEST_TIMEOUT` | test watchdog in seconds (default 900) |
| `HARU_SIBLINGS_DIR` | where `Scripts/link-references.sh` finds the sibling repositories |
