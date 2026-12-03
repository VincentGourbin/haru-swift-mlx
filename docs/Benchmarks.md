# Benchmarks

Every number below comes from the measurement files of the knowledge base
([`docs/knowledge/benchmarks/`](knowledge/benchmarks/), in French), where the full tables, conditions
and raw-data locations are.

## Protocol

- **Live cadence, not back to back.** One step every 133 ms leaves the GPU idle ~70 % of the time and
  its clock drops: the same step costs +25 % (bf16) / +35 % (8-bit) more at the live cadence than
  back to back in haru_mlx itself. Upstream's published figures are back to back.
- **Judge p99 and underruns over a long session** (the KV cache grows on 8 layers), never the mean.
- **Reply latency on the audio clock**: ADC of the last sample of a user frame → DAC of the first
  sample of the model frame answering it, as upstream measures it.
- **Same machine as the reference**: haru_mlx @ `7fe6b76` (Python MLX) runs on the same Mac;
  `swift-mlx-profiler` first; A/B/B/A with a ±2 % spread; idle GPU, on power, high performance.

Machine: MacBook Pro M3 Max (14 CPU / 30 GPU, 96 GB), macOS 27, Xcode 27.2, November 2026.

## Step time

| | bf16 p50 / p99 | 8-bit p50 / p99 |
|---|---|---|
| haru_mlx, back to back | 44.5 / 45.7 ms | 30.6 / 31.2 ms |
| haru_mlx, live + warm-up + `--feed` (the gate) | 44.7 / 46.3 ms | 29.3 / 30.1 ms |
| Swift, live simulated (`haru simulate`) | 46.5 / 47.7 ms | 32.9 / 33.8 ms |
| Swift, `haru talk`, 5 min, continuous polling | **44.3 / 44.9 ms** (max 47.6) | |

The 5-minute session ran 2255 frames with an 11 GB footprint and one underrun (39 ms, at start).
Before the polling fix, 1 ms naps in the pump let the CPU clock drop after ~20 s: 56.0 / 64.9 ms and
20 underruns ([pitfall](knowledge/pitfalls/cpu-clock-drops-between-frames.md)).

## Reply latency

| Device | Median | |
|---|---:|---|
| Virtual device (silent input), 5 min | 65 ms | input 0.7 + engine 47.7 + output queue 14.3 + output 3.0 ms (20 s run) |
| Real microphone and speakers, Haru Studio | 117 ms | real hardware latency on top; to break down |
| MacBook speakers with echo cancellation | 114 ms | stable over the session |

## Memory

| | bf16 | 8-bit |
|---|---:|---:|
| haru_mlx MLX peak | 11.2 GB | 6.8 GB |
| Swift MLX active | 10.5 GB | 6.6 GB (load peak 10.8 GB) |

## Parity with haru_mlx

| | |
|---|---|
| VibeVoice codec | bf16 bit-exact |
| Backbone, head | fp32 ~1e-5; bf16 same top-1 |
| 410-frame forced replay | fp32 at 1e-6 without drift, Swift samples the same token at all 410 frames; bf16 audio bit-exact, 34 / 410 tokens differ (bf16 noise); 8-bit twice bf16's distance to fp32 |
| Turn timing, 10 seeds | same distribution as haru_mlx |
