# aoede

An Opus codec written from scratch in Rust (RFC 6716, updated by RFC 8251), optimised for speech at 8 and 16 kHz. It has no dependencies outside this repository and no `unsafe` code.

The name is that of the muse of voice and song.

> **Status: work in progress, nowhere near a release.** The encoder covers speech only, interfaces change without notice, and nothing here has run in production. It is published to be read, tried and measured.

## Results

Measured with `./run opus-ref` on one core of an Apple M4 Max (arm64, Linux in Docker), against libopus 1.5.2 built with its defaults. Times are nanoseconds per packet; the figure in brackets is the time relative to libopus, so lower is better. `opus1` 0.3.0 was the fastest of the other Rust Opus codecs measured.

**Conformance.** The decoder passes all 120 runs of the conformance test vectors of RFC 6716 and RFC 8251 (12 vectors, 5 output rates, mono and stereo), with every final range equal to the reference's.

**Decoding speech.** Streams made by libopus, 20 ms packets. For every stream in this table the output is libopus's, sample for sample.

| Stream | libopus | aoede | opus1 |
|---|---|---|---|
| 8 kHz, 12 kbit/s | 3272 | 1663 (0.51) | 1685 (0.51) |
| 8 kHz, 20 kbit/s | 4008 | 1973 (0.49) | 2281 (0.57) |
| 16 kHz, 16 kbit/s | 5956 | 2963 (0.50) | 2716 (0.46) |
| 16 kHz, 24 kbit/s | 6754 | 3370 (0.50) | 3402 (0.50) |
| 48 kHz hybrid, 28 kbit/s, given out at 16 kHz | 11491 | 3223 (0.28) | 5979 (0.52) |

The last line is fast because the decoder skips the part of a hybrid frame that an output at 16 kHz cannot carry.

**Decoding everything.** Over all 12 conformance vectors at 48 kHz stereo, which are mostly music, aoede takes 14942 ns a packet (0.80 of libopus's 18671). `opus1` is faster there, at 10441 (0.56). This codec is tuned for speech.

**Encoding speech.** 60 s of speech in 20 ms packets. libopus decodes every packet.

| Input, bitrate asked | Encoder | ns per packet | kbit/s made | Signal to noise by frame, dB |
|---|---|---|---|---|
| 8 kHz, 12 kbit/s | libopus | 41520 | 10.5 | 8.8 |
| | aoede | 23807 (0.57) | 11.7 | 14.0 |
| | opus1 | 24796 (0.60) | 10.5 | 8.8 |
| 8 kHz, 20 kbit/s | libopus | 41695 | 17.3 | 9.6 |
| | aoede | 24772 (0.59) | 19.5 | 20.8 |
| | opus1 | 25595 (0.61) | 17.6 | 9.6 |
| 16 kHz, 16 kbit/s | libopus | 86292 | 14.4 | 9.1 |
| | aoede | 48104 (0.56) | 15.7 | 13.3 |
| | opus1 | 47103 (0.55) | 14.4 | 9.1 |
| 16 kHz, 24 kbit/s | libopus | 87532 | 21.2 | 9.9 |
| | aoede | 48685 (0.56) | 23.8 | 17.5 |
| | opus1 | 47921 (0.55) | 21.5 | 9.9 |

Read the last column with care. It measures how close the decoded waveform is to the source, which is what this encoder aims at; it is not a listening test. aoede also makes packets about a tenth larger for the same bitrate asked, which accounts for part of the gain. The spectral distance to the source is about the same for all three encoders.

## What is built

- **Decoder:** the whole of Opus: SILK, CELT and hybrid frames, one or two channels, output at 8 to 48 kHz, concealment of lost packets, comfort noise in pauses, and the low-rate copy of a lost packet.
- **Encoder:** speech in SILK from 8 and 16 kHz, in packets of 10, 20, 40 and 60 ms. On request it leaves pauses unsent and adds low-rate copies against packet loss.
- **Not built yet:** encoding in CELT and in hybrid frames.

Nothing is published on crates.io yet.

## The crates

| Crate | What it holds |
|---|---|
| `crates/aoede` | the Opus codec |
| `crates/aoede-audio` | linear audio as the common form between codecs: the `Decode` and `Encode` traits, G.711, G.722 and conversion between 8 and 16 kHz |

## Building and testing

Everything runs inside Docker through one script, so Rust need not be installed. Builds and tests run with no network and a read-only project folder.

```
./run test       all saved tests
./run lint       formatting, clippy and the dependency checks
./run bench      benchmarks
./run fuzz 60    fuzz the decoder for 60 seconds
./run opus-ref   measure against libopus and the conformance vectors
```

`./run` alone lists every command.

## How it is checked

- **Against the reference:** the tests compare with fixtures made by the reference implementation, libopus. The programs that made them are in `docker/opus-ref/`.
- **The reference rig:** `./run opus-ref` runs the conformance test vectors of both RFCs and times this codec beside libopus and other Rust Opus codecs. The rig has its own image and lock file, so neither libopus nor the other codecs are dependencies of this one.
- **Fuzzing:** `./run fuzz` runs the decoder on arbitrary bytes, starting from packets libopus made.

## Authorship

The code in this repository was written by Claude, an AI model made by Anthropic, at the direction of a private individual.

## Licence

MIT, see [LICENSE](LICENSE).

No code here is copied from another implementation. The codec follows the Opus standard, whose normative part is the reference implementation, and was written with that implementation at hand. Its notice and the Opus patent licences are kept in [crates/aoede/NOTICE](crates/aoede/NOTICE).
