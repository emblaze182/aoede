# aoede

An Opus codec written from scratch in Rust (RFC 6716, updated by RFC 8251), optimised for speech at 8 and 16 kHz. It has no dependencies and no `unsafe` code.

The name is that of the muse of voice and song.

> **Status: 0.2.0, an early version.** The decoder is the whole of Opus and passes all conformance tests; the encoder is for speech at 8 and 16 kHz. The interface may still change from one 0.x version to the next, and nothing here has run in production yet.

## Results

Version 0.2.0, measured with `./run opus-ref` on one core of an Apple M4 Max (arm64, Linux in Docker), against libopus 1.5.2 built with its defaults. aoede is there twice: the default build, which computes in floating point, and the build with the feature `fixed`, in whole numbers only (`FIXED=1 ./run opus-ref`; see [Without floating point](#without-floating-point)). Times are nanoseconds per packet; the figure in brackets is the time relative to libopus, so lower is better. `opus1` 0.3.0 was the fastest of the other Rust Opus codecs measured.

**Conformance.** Both builds of the decoder pass all 120 runs of the conformance test vectors of RFC 6716 and RFC 8251 (12 vectors, 5 output rates, mono and stereo), with every final range equal to the reference's.

**Decoding speech.** Streams made by libopus, 20 ms packets, each time the best of three runs of the rig. For every stream in this table the output is libopus's, sample for sample.

| Stream | libopus | aoede | aoede, `fixed` | opus1 |
|---|---|---|---|---|
| 8 kHz, 12 kbit/s | 3216 | 1614 (0.50) | 1629 (0.51) | 1655 (0.51) |
| 8 kHz, 20 kbit/s | 3928 | 1974 (0.50) | 1989 (0.51) | 2242 (0.57) |
| 16 kHz, 16 kbit/s | 5833 | 2932 (0.50) | 2916 (0.50) | 2667 (0.46) |
| 16 kHz, 24 kbit/s | 6569 | 3290 (0.50) | 3272 (0.50) | 3308 (0.50) |
| 48 kHz hybrid, 28 kbit/s, given out at 16 kHz | 11156 | 3159 (0.28) | 3179 (0.28) | 5829 (0.52) |

The last line is fast because the decoder skips the part of a hybrid frame that an output at 16 kHz cannot carry.

**Decoding everything.** Over all 12 conformance vectors at 48 kHz stereo, which are mostly music, aoede takes 14492 ns a packet (0.81 of libopus's 17976), and 16163 (0.90) with `fixed`. `opus1` is faster there, at 9629 (0.54). This codec is tuned for speech.

**Encoding speech.** 60 s of speech in 20 ms packets. libopus decodes every packet. Each time is the best of five runs of the rig.

| Input, bitrate asked | Encoder | ns per packet | kbit/s made | Signal to noise by frame, dB |
|---|---|---|---|---|
| 8 kHz, 12 kbit/s | libopus | 38786 | 10.5 | 8.8 |
| | aoede | 13276 (0.34) | 11.7 | 14.0 |
| | aoede, `fixed` | 11473 (0.30) | 11.7 | 14.0 |
| | opus1 | 24143 (0.62) | 10.5 | 8.8 |
| 8 kHz, 20 kbit/s | libopus | 40406 | 17.3 | 9.6 |
| | aoede | 13979 (0.35) | 19.5 | 20.8 |
| | aoede, `fixed` | 12035 (0.30) | 19.5 | 20.8 |
| | opus1 | 24732 (0.61) | 17.6 | 9.6 |
| 16 kHz, 16 kbit/s | libopus | 84482 | 14.4 | 9.1 |
| | aoede | 25677 (0.30) | 15.7 | 13.3 |
| | aoede, `fixed` | 24331 (0.29) | 15.7 | 13.3 |
| | opus1 | 46291 (0.55) | 14.4 | 9.1 |
| 16 kHz, 24 kbit/s | libopus | 85848 | 21.2 | 9.9 |
| | aoede | 26760 (0.31) | 23.8 | 17.5 |
| | aoede, `fixed` | 25010 (0.29) | 23.8 | 17.5 |
| | opus1 | 46574 (0.54) | 21.5 | 9.9 |

Read the last column with care. It measures how close the decoded waveform is to the source, which is what this encoder aims at; it is not a listening test. aoede also makes packets about a tenth larger for the same bitrate asked, which accounts for part of the gain. The spectral distance to the source is about the same for all of them.

## Without floating point

With the feature `fixed` the whole codec, decoder and encoder, works in whole numbers of 32 and 64 bits, for processors without a floating-point unit. It then needs nothing of the standard library but an allocator. The interface is the same, and the encoder's packets are the same on every machine.

```
aoede = { path = "...", features = ["fixed"] }
```

**On such a processor.** Instructions for a 20 ms frame on 32-bit ARM (`armv7-unknown-linux-musleabi`, no floating point, no NEON), counted by an emulated Cortex-A9 over 500 frames of speech:

| | 0.1.0, floating point in software | 0.2.0, `fixed` |
|---|---|---|
| Encoding, 8 kHz, 16 kbit/s: mean | 5,057,000 | 381,000 (0.08) |
| the slowest frame in a hundred | 6,275,000 | 433,000 (0.07) |
| Encoding, 16 kHz, 24 kbit/s: mean | 9,839,000 | 788,000 (0.08) |
| Decoding, 8 kHz | 59,000 | 59,000 |

These are instructions, not times: a program waits for its memory as well. `./run arm` checks that the build calls no floating-point routine (on Cortex-A9 and Cortex-M3), runs the tests on the emulated processor and counts again, with a sound of its own.

**Quality.** SILK decoding is exact either way. CELT differs from the build in floating point by at most one step of 16 bits on the conformance vectors, and passes all 120 runs. The encoder reaches the same signal to noise (within 0.05 dB) at the same bitrate.

**With a floating-point unit** `fixed` works too. On the M4 Max it encodes speech in less time than the build in floating point, about 14 % at 8 kHz and 5 to 7 % at 16 kHz, decodes speech in the same time, and takes about 12 % longer over the conformance vectors, which are mostly music.

## What is built

- **Decoder:** the whole of Opus: SILK, CELT and hybrid frames, one or two channels, output at 8 to 48 kHz, concealment of lost packets, comfort noise in pauses, and the low-rate copy of a lost packet.
- **Encoder:** speech in SILK from 8 and 16 kHz, in packets of 10, 20, 40 and 60 ms. On request it leaves pauses unsent and adds low-rate copies against packet loss.
- **Not built:** encoding in CELT and in hybrid frames; the encoder is for speech at 8 and 16 kHz.

Nothing is published on crates.io yet.

## Building and testing

Everything runs inside Docker through one script, so Rust need not be installed. Builds and tests run with no network and a read-only project folder.

```
./run test       all saved tests
./run lint       formatting, clippy and the dependency checks
./run fuzz 60    fuzz the decoder for 60 seconds
./run opus-ref   measure against libopus and the conformance vectors
./run arm        the build without floating point on 32-bit ARM
```

`./run` alone lists every command.

## How it is checked

- **Against the reference:** the tests compare with fixtures made by the reference implementation, libopus. The programs that made them are in `docker/opus-ref/`.
- **The reference rig:** `./run opus-ref` runs the conformance test vectors of both RFCs and times this codec beside libopus and other Rust Opus codecs. The rig has its own image and lock file, so neither libopus nor the other codecs are dependencies of this one.
- **Fuzzing:** `./run fuzz` runs the decoder on arbitrary bytes, starting from packets libopus made.
- **Both arithmetics:** the tests run with and without `fixed`; `FIXED=1` before `./run opus-ref` or `./run fuzz` takes the build in whole numbers.

## Authorship

The code in this repository was written by Claude, an AI model made by Anthropic, at the direction of a private individual.

## Licence

MIT, see [LICENSE](LICENSE).

No code here is copied from another implementation. The codec follows the Opus standard, whose normative part is the reference implementation, and was written with that implementation at hand. Its notice and the Opus patent licences are kept in [crates/aoede/NOTICE](crates/aoede/NOTICE).
