# Haru Studio

A macOS test app for talking with Haru: card and voice on the left, the live conversation on the
right. It runs the model in-process through `HaruEngine`, like `haru talk`.

```bash
Scripts/package-app.sh && open ".build/Haru Studio.app"   # xcodebuild Release, scheme haru-studio, ad hoc signature
```

The app reads the weights from `$HARU_MODELS_DIR` (default `~/Library/Caches/models`); download them
first with `haru download`.

## Card

- **Language**: one of the nine card languages (ja, en, zh, ko, es, fr, de, pt, ru).
- **Profile**: ten character profiles (French and English) filling the card's fields; every field
  stays editable. Card and language are kept across launches.
- **Gender**, **Backchannels**: the card's options, as upstream renders them.

## Reference voice

Haru imitates the voice of a reference clip (3 s to 3 min of one speaker). Only use voices you have
the right to use. Made voices are kept in Application Support on this Mac, never in the repository.

| Button | |
|---|---|
| Choose… | any audio file |
| Record… | reads a script with acting cues (French, English) aloud: a lively reference makes a lively Haru |
| Voxtral | a voice read by Voxtral TTS through convertvoxtral's `VoxtralCLI`, with the preset of the card's language and gender, or any of its 20 presets. Voxtral's weights are CC BY-NC 4.0: personal use. `VoxtralCLI` is looked up in the app's settings, then `$VOXTRAL_CLI`, then the `PATH`, else the app asks for it once |
| Synthetic | macOS speech synthesis in the card's language and gender |

## Conversation settings

| Control | |
|---|---|
| Microphone, Output | devices, re-read at every start; hot-plug followed |
| Guidance | audio guidance scale, 1-2 |
| Eagerness | start-speaking bias, 0-4 (> 0: Haru takes the turn sooner) |
| Temperature | text sampling, 0.3-1 |
| Margin | playback slack for a late step, 5-80 ms |
| Echo cancellation | Apple's voice processing, for speakers without headphones |
| Haru speaks first | the model opens the conversation |
| Keep what Haru heard | writes what the model received (troubleshooting, local file) |
| Precision | bf16 (default) or 8-bit |

## Prompter

With **Prompter** on, a local LLM chooses what Haru says: Apple's on-device speech recognition
transcribes each of your turns in the card's language, a local OpenAI-compatible server (default
`http://127.0.0.1:8089/v1/chat/completions`) answers in the card's character, in the first person,
and the `Prompter` makes Haru say that line in its own voice. Nothing leaves the Mac unless the
server you point it at does.

## During and after a conversation

- Live transcript, user and Haru levels, a timeline of turns with the reply delay of each.
- Live log: turns, levels, latency breakdown, memory.
- System panel: CPU, GPU, Neural Engine and memory sampled every second without administrator
  rights; mean and peak of each in the log at the end.
- **Save conversation…**: stereo WAV (you left, Haru right), readable by `haru turns`.
