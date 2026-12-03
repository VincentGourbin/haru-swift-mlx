# Swift API

Two libraries: **`HaruCore`** (weights, model, session, live runtime; depends on MLX) and
**`HaruAudio`** (Core Audio duplex I/O; no MLX). The `haru` CLI and Haru Studio are built on them.

```swift
.package(url: "https://github.com/VincentGourbin/haru-swift-mlx", branch: "main"),
// .product(name: "HaruCore", package: "haru-swift-mlx"), .product(name: "HaruAudio", …)
```

Build host apps with `xcodebuild` (MLX's metallib), and pin mlx-swift inside `0.31.6..<0.33.0`.

## The one rule: one MLX thread

MLX keeps its GPU streams per thread, and lazy arrays built on one thread must not be evaluated on
another. Everything MLX runs on `HaruEngine.worker` (`MLXWorker`, a real `Thread` with a job queue,
not a `DispatchQueue`); only Swift values (`[Float]`, `Frame`) leave it. A `DuplexSession` must be
called from the thread that loaded its model.

## `HaruEngine` — in-process Haru

```swift
let engine = try await HaruEngine.load(precision: .bf16)       // .bf16 (default), .int8, .fp32
let card = try CardLibrary.bundled()
let prompt = try card.render(card.presets(language: "fr").values.first!, language: "fr")
let voice = AudioFile.prepareReference(try AudioFile.load(voiceURL))   // mono 24 kHz, ≤ 180 s

var config = DuplexConfig()            // guidanceScale 1.5, temperature 0.7, topK 25, eopBias 0, speakFirst…
let settings = ConversationSettings(systemPrompt: prompt, reference: voice, config: config)
try await engine.measureStep(settings: settings)   // step time at the live cadence → engine.stepSeconds
try await engine.prepare(settings)                 // runs the prompt in the background
```

`prepare` is optional: `begin` with the same prompt (system prompt, voice, `speakFirst`, seed) starts
at once; sampling settings changed since are applied by `DuplexSession.retune`.

## `LiveConversation` — microphone in, frames out

```swift
let conversation = try await engine.begin(settings, onUserLevel: { index, dB in … }) { frame in
    // MLX thread: keep it short, hand off and return
    playback.async { output.receive(index: frame.index, pcm: upsample2x(frame.audio), step: frame.seconds) }
}   // upsample2x: 24 → 48 kHz, see TalkCommand.swift
// audio thread, any block size at 48 kHz (UnsafeBufferPointer<Float>):
conversation.push48k(samples)
…
conversation.stopAndWait()
conversation.steps          // step time of every frame
conversation.droppedSamples
```

Model frame 0 is delivered at once, then frame k + 1 as soon as user frame k is complete. A
`Frame` holds `audio` (3200 samples at 24 kHz), `token`, `text` (new text, `""` if none), `index`,
`seconds` (compute time), `done`. `push48k` only copies into a preallocated buffer under a short lock
(no allocation, no MLX): safe on a Core Audio thread.

## `HaruAudio` — Core Audio duplex

`DuplexAudio(input:output:bufferMs:marginMs:frameSamples:stepMs:echoCancellation:onInput:)` opens the
microphone and the output at 48 kHz, schedules each model frame for playout (WSOLA catch-up after an
underrun) and measures the reply latency on the audio clock (`report()`: median, p95, parts,
underruns). `audioDevices()` lists devices. `haru talk` (`Sources/HaruCLI/TalkCommand.swift`) is the
complete wiring.

## `Prompter` — make Haru say a line

```swift
let prompter = engine.makePrompter()          // Prompter.Settings: exclusive, holdSeconds, retries…
let conversation = try await engine.begin(settings, prompter: prompter) { frame in … }
prompter.say("Bonjour, je suis Haru.", notBefore: 2)
```

Haru writes its text a little ahead of its voice; the prompter replaces the sampled text tokens, so
Haru says the line in its own voice 1-2 frames later. A line starts only once the user is silent,
restarts if the voice stays mute, and is dropped if the user starts talking. `exclusive` (default)
holds Haru's text on PAD between lines.

## Lower level

- `DuplexSession(model:systemPrompt:reference:config:)`: `start()` → frame 0, `feed(_:)` user audio as
  it arrives, `step(_:)` → next frame; `textOverride`, `guidanceOverride` hooks.
- `HaruModel`, `HaruWeights` (pinned files, `status(verify:)`, `download(into:)`), `HubDownloader`, `HaruTokenizer`,
  `CharacterCard` / `CardLibrary`, `NoiseSource` (seeded draws identical to haru_mlx),
  `TurnDetector` (`Analysis/TurnTimeline.swift`: segments, turns, reply delays).
