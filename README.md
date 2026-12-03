# Haru MLX Swift

[![Model: Haru-4B](https://img.shields.io/badge/🤗_model-higurashi--ai%2FHaru--4B-yellow)](https://huggingface.co/higurashi-ai/Haru-4B) [![MLX Swift](https://img.shields.io/badge/MLX_Swift-0.31.6..<0.33-orange)](https://github.com/ml-explore/mlx-swift) [![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE) [![Buy Me a Coffee](https://img.shields.io/badge/Buy_me_a_coffee-fluxforgestudio-FFDD00?logo=buymeacoffee&logoColor=black)](https://www.buymeacoffee.com/fluxforgestudio)

Real-time, full-duplex spoken conversation with [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B)
(higurashi-ai, Apache-2.0) on Apple Silicon, **100 % Swift and in-process** with
[MLX Swift](https://github.com/ml-explore/mlx-swift).

Haru listens and speaks at the same time. Every 133 ms it takes one frame of your audio and
produces one frame of its own speech and text: your speech latent, its previous speech latent and
its previous text token are summed into one position of a Qwen3.5-4B backbone (24 Gated DeltaNet +
8 attention layers); a one-step MeanFlow head produces the next 64-dim audio latent, and a causal
VibeVoice codec turns it into 24 kHz audio.

Upstream ships a Python MLX package and a macOS app that runs it as a server. This port runs the
whole model inside the app, so it can be embedded in other apps and, later, studied on iPhone.

| Documentation | |
|---|---|
| [Command line](docs/CLI.md) | every `haru` command and option, environment variables |
| [Swift API](docs/API.md) | `HaruEngine`, `LiveConversation`, `DuplexSession`, `Prompter`, `HaruAudio` |
| [Haru Studio](docs/Studio.md) | the macOS test app: cards, voices, devices, prompter, system panel |
| [Benchmarks](docs/Benchmarks.md) | protocol and results: step time at live cadence, reply latency, parity |
| [Weights](docs/Weights.md) | download, pinned revision and SHA-256, licences |
| [Engineering knowledge base](docs/knowledge/index.md) | measurement log, decisions and verified pitfalls (OKF, in French, readable by humans and agents) |
| [Changelog](CHANGELOG.md) | what changed, version by version |

## Status

| Part | Status |
|---|---|
| Configuration, weights (`haru info`, `haru download`) | ✅ pinned revision, SHA-256 |
| VibeVoice codec (streaming) | ✅ bf16 bit-exact with haru_mlx |
| Qwen3.5 backbone, MeanFlow head | ✅ fp32 parity ~1e-5, same top-1 in bf16 |
| Session, offline wav → wav (`haru run`) | ✅ 410-frame forced replay: Swift samples the same token as haru_mlx at every fp32 frame |
| Live conversation (`haru talk`, Core Audio in-process) | ✅ step 44.3 ms (bf16, p99 44.9 over 5 min); reply latency 65 ms median on a virtual device (real mic/headphones add their own latency); echo cancellation for speakers |
| 8-bit (`--precision int8`) | ✅ step 32.9 ms; twice bf16's distance to fp32 over a 410-frame forced replay — an option, not the default |
| Turn timeline (`haru turns`, app) | ✅ reply delay per turn; turn timing matches haru_mlx over 10 seeds |
| Prompter (`haru run --steer`, app) | 🧪 lines imposed on Haru's text stream, said in its own voice: 25/25 in English and in French in exclusive mode |
| Test app (`Haru Studio`) | 🧪 character profiles, reference voices (file, recording, macOS or Voxtral synthesis), live prompter, system panel |
| Compiled per-layer steps, reference profiles, 60-min endurance | 🔜 Jalon 5 |

The porting plan is in [`PLAN.md`](PLAN.md) (French).

## Getting started

Requirements: macOS 15+, Xcode 27+ (Swift tools 6.4), Apple Silicon, about 11 GB of disk for the
weights. A live bf16 session uses about 11 GB of memory (8-bit: 6.6 GB active in MLX).

```bash
Scripts/check-build.sh                      # xcodebuild Release (not `swift build`: MLX's metallib)
H=.xcodebuild/Build/Products/Release/haru
$H download                                 # 10.5 GB, resumable, SHA-256 checked
$H run user.wav reply.wav --voice voice.wav --stereo      # offline
$H talk --voice voice.wav                   # live, wired headphones recommended
Scripts/package-app.sh && open ".build/Haru Studio.app"   # the app
```

Weights live in `$HARU_MODELS_DIR/higurashi-ai/Haru-4B` (default `~/Library/Caches/models`). The
voice reference is 3 s to 3 min of one speaker; `$HARU_TEST_VOICE` is the default.

From Swift:

```swift
let engine = try await HaruEngine.load(precision: .bf16)
let settings = ConversationSettings(systemPrompt: prompt, reference: voice24k)
try await engine.prepare(settings)
let conversation = try await engine.begin(settings) { frame in
    // MLX thread: hand frame.audio (24 kHz) and frame.text off, return at once
}
// audio thread: conversation.push48k(samples)
```

## Parity and tests

`Scripts/check-tests.sh [Suite]` (swift-testing, one test at a time: a known deadlock in
mlx-swift). Two tiers: weight-free (tiny fixtures under `parity/`, always green) and real weights
(`Real*` suites, gated on `HARU_MODELS_DIR`, parity suites also on `HARU_PARITY_DIR`, the dumps of
`Scripts/reference/dump_*.py` against [haru_mlx](https://github.com/higurashi-ai/Haru) @ `7fe6b76`
on the same machine).

## Repository layout

```
Sources/HaruCore/     Configuration, Loading, Models/{Backbone,Codec,Head}, Session, Sampling, Prompt, Runtime, Analysis
Sources/HaruAudio/    Core Audio duplex I/O, playback schedule, reply latency on the audio clock
Sources/HaruCLI/      haru: info, card, download, run, talk, devices, simulate, turns, echo-test
Sources/HaruStudio/   Haru Studio, the macOS test app
Tests/HaruTests/      swift-testing, two tiers
docs/                 guides (above) and the knowledge base
Scripts/              build, tests, app packaging, Python reference dumps, offline prompter loop
parity/               committed tiny fixtures
plan/, tasks/         the porting plan and the agent task cards (French)
```

## Notes

Haru-4B is a pretrained base model released for research: it holds a natural conversation but is
not a reliable source of facts. It can imitate the voice of a reference clip; only use voices you
have the right to use. No voice clip ships with this repository.

## Contributing

`main` is protected: changes land through a pull request, squash-merged.

## License

Code: MIT (`LICENSE`). Parts derived from higurashi-ai/Haru are Apache-2.0; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). Weights `higurashi-ai/Haru-4B`: Apache-2.0,
downloaded separately from Hugging Face and never distributed here.
