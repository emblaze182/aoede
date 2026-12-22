//! The Opus reference rig.
//!
//! Measures Opus decoders and encoders against the reference implementation
//! (libopus) and the conformance test vectors of RFC 6716 and RFC 8251. It
//! runs only in its own image (`./run opus-ref`), where `$OPUS_REF` holds
//! libopus's programs and the vectors. libopus is no dependency of this
//! program: it runs `opus_demo`, `opus_compare` and `ref_bench`.
//!
//! ```text
//! opus-ref conformance   every decoder on the 12 vectors, as run_vectors.sh
//! opus-ref speed         time per packet, beside libopus
//! opus-ref speed-by-vector   the same, vector by vector
//! opus-ref encode        narrowband speech: each encoder beside libopus
//! opus-ref streams [N]   1 to N calls in turn, state cold: ours beside libopus
//! opus-ref mutate [N]    N damaged packets per decoder: panics and errors
//! opus-ref all           all of the above
//! ```
//!
//! A codec is measured through `Decode` and `Encode` (`codecs`). Our own
//! codec gets its lines there when it exists.

mod codecs;

use codecs::Decode;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

/// The longest Opus frame is 120 ms.
pub(crate) fn max_frame(rate: u32) -> usize {
    rate as usize * 120 / 1000
}

fn reference() -> PathBuf {
    PathBuf::from(std::env::var("OPUS_REF").unwrap_or_else(|_| "/opt/opus-ref".into()))
}

fn tool(name: &str) -> PathBuf {
    reference().join("bin").join(name)
}

fn vector(set: &str, number: usize, suffix: &str) -> PathBuf {
    reference()
        .join("vectors")
        .join(set)
        .join(format!("testvector{number:02}{suffix}"))
}

/// The packets of a file in `opus_demo`'s format: for each a 4-byte
/// big-endian length, a 4-byte big-endian final range, then the packet.
fn packets(bytes: &[u8]) -> Vec<(u32, &[u8])> {
    let mut list = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let length = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let range = u32::from_be_bytes(bytes[at + 4..at + 8].try_into().unwrap());
        at += 8;
        if at + length > bytes.len() {
            break;
        }
        list.push((range, &bytes[at..at + length]));
        at += length;
    }
    list
}

fn write_packets(path: &Path, list: &[(u32, Vec<u8>)]) {
    let mut bytes = Vec::new();
    for (range, packet) in list {
        bytes.extend_from_slice(&(packet.len() as u32).to_be_bytes());
        bytes.extend_from_slice(&range.to_be_bytes());
        bytes.extend_from_slice(packet);
    }
    std::fs::write(path, bytes).unwrap();
}

fn pcm_bytes(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn pcm_of(bytes: &[u8]) -> Vec<i16> {
    bytes
        .chunks_exact(2)
        .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
        .collect()
}

/// What decoding a stream gave.
#[derive(Default)]
struct Decoded {
    pcm: Vec<i16>,
    /// Packets the decoder refused.
    errors: usize,
    /// Packets on which it panicked; the stream was given up there.
    panics: usize,
    /// Packets after which its range coder's final state was not the
    /// encoder's: `None` when the decoder does not say.
    range_mismatches: Option<usize>,
}

fn decode_stream(decoder: &mut dyn Decode, list: &[(u32, &[u8])]) -> Decoded {
    let mut out = Decoded::default();
    let mut frame = Vec::new();
    let mut mismatches = 0;
    let mut says_range = false;
    for (range, packet) in list {
        frame.clear();
        let result = catch_unwind(AssertUnwindSafe(|| decoder.decode(packet, &mut frame)));
        match result {
            Ok(Ok(())) => {
                out.pcm.extend_from_slice(&frame);
                if let Some(mine) = decoder.final_range() {
                    says_range = true;
                    // A lost packet has no final range to match.
                    if !packet.is_empty() && mine != *range {
                        mismatches += 1;
                    }
                }
            }
            Ok(Err(_)) => out.errors += 1,
            Err(_) => {
                out.panics += 1;
                break;
            }
        }
    }
    out.range_mismatches = says_range.then_some(mismatches);
    out
}

/// `opus_compare`'s verdict on `pcm` against a reference decode: the
/// quality in percent when it passes, `None` when it fails.
fn compare(reference: &Path, pcm: &[i16], rate: u32, stereo: bool, scratch: &Path) -> Option<f64> {
    std::fs::write(scratch, pcm_bytes(pcm)).unwrap();
    let mut command = Command::new(tool("opus_compare"));
    if stereo {
        command.arg("-s");
    }
    command.args(["-r", &rate.to_string()]);
    let output = command.arg(reference).arg(scratch).output().unwrap();
    let text = String::from_utf8_lossy(&output.stderr).into_owned()
        + &String::from_utf8_lossy(&output.stdout);
    if !output.status.success() {
        return None;
    }
    let at = text.find("Opus quality metric:")?;
    text[at..]
        .split_whitespace()
        .nth(3)
        .and_then(|number| number.parse().ok())
}

fn scratch(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("opus-ref-{}-{name}", std::process::id()))
}

const RATES: [u32; 5] = [48_000, 24_000, 16_000, 12_000, 8_000];

/// Whether a codec is to run: `ONLY` keeps those whose names start with one
/// of its parts, `ONLY=ours,opus1` for two. Without it all run.
fn chosen(name: &str) -> bool {
    std::env::var("ONLY").map_or(true, |only| {
        only.split(',').any(|start| name.starts_with(start))
    })
}

/// Every decoder on the 12 vectors, at five output rates, mono and stereo,
/// as libopus's `run_vectors.sh` does: 120 runs each. A run passes when
/// `opus_compare` accepts the output against the vector's reference decode
/// of RFC 8251, either of its two.
fn conformance() {
    println!("## Conformance: the 12 test vectors, 5 rates, mono and stereo (120 runs)\n");
    println!("| Decoder | Passed | Lowest quality of a pass | Refused packets | Panics | Final range differs |");
    println!("|---|---|---|---|---|---|");
    let pcm_file = scratch("out.pcm");
    // The control: libopus's own decoder through the same runs. Anything
    // but all passed would be a fault of the rig.
    if chosen("libopus") {
        let (mut passed, mut runs) = (0, 0);
        let mut lowest = f64::MAX;
        let decoded_file = scratch("control.pcm");
        for number in 1..=12 {
            for rate in RATES {
                for channels in [1usize, 2] {
                    runs += 1;
                    let pcm = reference_decode(
                        &vector("rfc8251", number, ".bit"),
                        &decoded_file,
                        rate,
                        channels,
                    )
                    .unwrap_or_default();
                    let verdict = [".dec", "m.dec"]
                        .iter()
                        .filter_map(|suffix| {
                            compare(
                                &vector("rfc8251", number, suffix),
                                &pcm,
                                rate,
                                channels == 2,
                                &pcm_file,
                            )
                        })
                        .fold(None, |best: Option<f64>, q| {
                            Some(best.map_or(q, |b| b.max(q)))
                        });
                    if let Some(quality) = verdict {
                        passed += 1;
                        lowest = lowest.min(quality);
                    }
                }
            }
        }
        let _ = std::fs::remove_file(decoded_file);
        println!("| libopus (the control) | {passed} of {runs} | {lowest:.1} % | 0 | 0 | - |");
    }
    for (name, make) in codecs::decoders() {
        if !chosen(name) {
            continue;
        }
        let (mut passed, mut runs) = (0, 0);
        let mut lowest = f64::MAX;
        let (mut errors, mut panics) = (0, 0);
        let mut ranges: Option<usize> = None;
        let mut failed: Vec<String> = Vec::new();
        for number in 1..=12 {
            let bytes = std::fs::read(vector("rfc8251", number, ".bit")).unwrap();
            let list = packets(&bytes);
            for rate in RATES {
                for channels in [1usize, 2] {
                    runs += 1;
                    let label = format!("{number:02}@{}k/{channels}", rate / 1000);
                    let mut decoder = match catch_unwind(|| make(rate, channels)) {
                        Ok(Ok(decoder)) => decoder,
                        _ => {
                            failed.push(label);
                            continue;
                        }
                    };
                    let decoded = decode_stream(decoder.as_mut(), &list);
                    errors += decoded.errors;
                    panics += decoded.panics;
                    if let Some(count) = decoded.range_mismatches {
                        *ranges.get_or_insert(0) += count;
                    }
                    let verdict = [".dec", "m.dec"]
                        .iter()
                        .filter_map(|suffix| {
                            compare(
                                &vector("rfc8251", number, suffix),
                                &decoded.pcm,
                                rate,
                                channels == 2,
                                &pcm_file,
                            )
                        })
                        .fold(None, |best: Option<f64>, q| {
                            Some(best.map_or(q, |b| b.max(q)))
                        });
                    match verdict {
                        Some(quality) => {
                            passed += 1;
                            lowest = lowest.min(quality);
                        }
                        None => failed.push(label),
                    }
                }
            }
        }
        let lowest = if passed > 0 {
            format!("{lowest:.1} %")
        } else {
            "-".into()
        };
        let ranges = ranges.map_or("not told".to_string(), |count| count.to_string());
        println!("| {name} | {passed} of {runs} | {lowest} | {errors} | {panics} | {ranges} |");
        if !failed.is_empty() {
            let shown: Vec<&str> = failed.iter().take(12).map(String::as_str).collect();
            println!(
                "\n{name} failed {} runs (vector@rate/channels): {}{}\n",
                failed.len(),
                shown.join(", "),
                if failed.len() > shown.len() {
                    ", ..."
                } else {
                    ""
                }
            );
        }
    }
    let _ = std::fs::remove_file(pcm_file);
    println!();
}

/// `frames=N ns_per_frame=X` from `ref_bench`.
fn ref_bench(arguments: &[&str]) -> Option<u64> {
    let output = Command::new(tool("ref_bench"))
        .args(arguments)
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.split_whitespace()
        .find_map(|part| part.strip_prefix("ns_per_frame="))
        .and_then(|number| number.parse().ok())
}

const ROUNDS: usize = 5;

/// The best time per packet over `ROUNDS` passes of a stream, in ns.
fn time_decoder(
    make: codecs::MakeDecoder,
    rate: u32,
    channels: usize,
    list: &[(u32, &[u8])],
) -> Option<u64> {
    time_decoder_over(make, rate, channels, list, ROUNDS)
}

fn time_decoder_over(
    make: codecs::MakeDecoder,
    rate: u32,
    channels: usize,
    list: &[(u32, &[u8])],
    rounds: usize,
) -> Option<u64> {
    let mut best = u64::MAX;
    // A slow decoder is not given all its passes: three, and then as many
    // as fit in three seconds.
    let begun = Instant::now();
    for round in 0..rounds {
        if round >= 3 && begun.elapsed().as_secs() >= 3 {
            break;
        }
        let mut decoder = catch_unwind(|| make(rate, channels)).ok()?.ok()?;
        let mut frame = Vec::new();
        let started = Instant::now();
        let done = catch_unwind(AssertUnwindSafe(|| {
            for (_, packet) in list {
                frame.clear();
                let _ = decoder.decode(packet, &mut frame);
            }
        }));
        let took = started.elapsed().as_nanos() as u64;
        done.ok()?;
        best = best.min(took / list.len().max(1) as u64);
    }
    Some(best)
}

/// Time to decode one packet: the 12 vectors together at 48 kHz stereo,
/// and the three SILK vectors (02 to 04) at 8 kHz mono, as a speech call
/// decodes them. Beside libopus on the same streams.
fn speed() {
    println!("## Decoding speed: ns per packet, best of {ROUNDS} passes\n");
    let streams: Vec<Vec<u8>> = (1..=12)
        .map(|number| std::fs::read(vector("rfc8251", number, ".bit")).unwrap())
        .collect();
    let cases: [(&str, u32, usize, Vec<usize>); 3] = [
        (
            "all 12 vectors, 48 kHz stereo",
            48_000,
            2,
            (1..=12).collect(),
        ),
        ("SILK vectors 02 to 04, 8 kHz mono", 8_000, 1, vec![2, 3, 4]),
        (
            "SILK vectors 02 to 04, 16 kHz mono",
            16_000,
            1,
            vec![2, 3, 4],
        ),
    ];
    println!(
        "| Decoder | {} | {} | {} |",
        cases[0].0, cases[1].0, cases[2].0
    );
    println!("|---|---|---|---|");
    let mut reference = Vec::new();
    for (_, rate, channels, numbers) in &cases {
        let (mut total, mut count) = (0u64, 0u64);
        for &number in numbers {
            let frames = packets(&streams[number - 1]).len() as u64;
            let path = vector("rfc8251", number, ".bit");
            let ns = ref_bench(&[
                "decode",
                path.to_str().unwrap(),
                &rate.to_string(),
                &channels.to_string(),
                &ROUNDS.to_string(),
            ])
            .unwrap_or(0);
            total += ns * frames;
            count += frames;
        }
        reference.push(total / count.max(1));
    }
    println!(
        "| libopus (reference) | {} | {} | {} |",
        reference[0], reference[1], reference[2]
    );
    for (name, make) in codecs::decoders() {
        if !chosen(name) {
            continue;
        }
        let mut cells = Vec::new();
        for (index, (_, rate, channels, numbers)) in cases.iter().enumerate() {
            let (mut total, mut count) = (0u64, 0u64);
            let mut failed = false;
            for &number in numbers {
                let list = packets(&streams[number - 1]);
                match time_decoder(make, *rate, *channels, &list) {
                    Some(ns) => {
                        total += ns * list.len() as u64;
                        count += list.len() as u64;
                    }
                    None => failed = true,
                }
            }
            cells.push(if failed || count == 0 {
                "failed".to_string()
            } else {
                let ns = total / count;
                format!("{ns} ({:.2} x)", ns as f64 / reference[index].max(1) as f64)
            });
        }
        println!("| {name} | {} | {} | {} |", cells[0], cells[1], cells[2]);
    }
    println!();
}

/// The same at 48 kHz stereo, vector by vector, to see where a decoder's
/// time goes: ns per packet, and times libopus.
fn speed_by_vector() {
    println!("## Decoding speed by vector: 48 kHz stereo, ns per packet (times libopus)\n");
    let streams: Vec<Vec<u8>> = (1..=12)
        .map(|number| std::fs::read(vector("rfc8251", number, ".bit")).unwrap())
        .collect();
    let numbers: Vec<String> = (1..=12).map(|number| format!("{number:02}")).collect();
    println!("| Decoder | {} |", numbers.join(" | "));
    println!("|---|{}", "---|".repeat(12));
    let reference: Vec<u64> = (1..=12)
        .map(|number| {
            let path = vector("rfc8251", number, ".bit");
            ref_bench(&[
                "decode",
                path.to_str().unwrap(),
                "48000",
                "2",
                &ROUNDS.to_string(),
            ])
            .unwrap_or(0)
        })
        .collect();
    let cells: Vec<String> = reference.iter().map(u64::to_string).collect();
    println!("| libopus (reference) | {} |", cells.join(" | "));
    for (name, make) in codecs::decoders() {
        let cells: Vec<String> = streams
            .iter()
            .zip(&reference)
            .map(
                |(stream, &reference)| match time_decoder(make, 48_000, 2, &packets(stream)) {
                    Some(ns) => format!("{ns} ({:.1})", ns as f64 / reference.max(1) as f64),
                    None => "failed".into(),
                },
            )
            .collect();
        println!("| {name} | {} |", cells.join(" | "));
    }
    println!();
}

/// Speech at 8 or 16 kHz mono from the reference decodes of the SILK
/// vectors, which are 48 kHz stereo: the left channel through a low-pass
/// (a windowed sinc of 97 taps, at 3.4 or 7 kHz), every sixth or third
/// sample. Vectors 02 to 04 for 8 kHz; for 16 kHz vector 04 alone, the one
/// coded in wideband, three times over to fill the time.
fn speech(rate: u32) -> Vec<i16> {
    let step = (48_000 / rate) as usize;
    let numbers: [usize; 3] = if rate == 8_000 { [2, 3, 4] } else { [4, 4, 4] };
    let mut left: Vec<f32> = Vec::new();
    for number in numbers {
        let bytes = std::fs::read(vector("rfc8251", number, ".dec")).unwrap();
        left.extend(
            pcm_of(&bytes)
                .chunks_exact(2)
                .map(|pair| f32::from(pair[0])),
        );
    }
    const TAPS: usize = 97;
    let cutoff = match rate {
        8_000 => 3_400.0,
        16_000 => 7_000.0,
        _ => 20_000.0,
    } / 48_000.0;
    let middle = (TAPS / 2) as f32;
    let mut filter = [0f32; TAPS];
    let mut sum = 0.0;
    for (index, tap) in filter.iter_mut().enumerate() {
        let x = index as f32 - middle;
        let sinc = if x == 0.0 {
            2.0 * cutoff
        } else {
            (2.0 * std::f32::consts::PI * cutoff * x).sin() / (std::f32::consts::PI * x)
        };
        let window =
            0.54 - 0.46 * (2.0 * std::f32::consts::PI * index as f32 / (TAPS - 1) as f32).cos();
        *tap = sinc * window;
        sum += *tap;
    }
    for tap in &mut filter {
        *tap /= sum;
    }
    let mut out = Vec::with_capacity(left.len() / step);
    let mut at = TAPS;
    while at < left.len() {
        let mut value = 0.0;
        for (index, tap) in filter.iter().enumerate() {
            value += tap * left[at - index];
        }
        out.push(value.round().clamp(-32768.0, 32767.0) as i16);
        at += step;
    }
    // Whole 20 ms frames, at most 60 s.
    let frame = rate as usize / 50;
    out.truncate((out.len().min(rate as usize * 60) / frame) * frame);
    out
}

/// The mean distance in dB between the log spectra of two signals, over
/// 20 ms frames and 100 Hz to 3.4 kHz (7 kHz at 16 kHz), frames of near
/// silence left out. A crude measure of how far a coded signal is from its
/// source: for comparing encoders at one bitrate, not a quality score.
fn spectral_distance(source: &[i16], coded: &[i16], delay: usize, rate: u32) -> f64 {
    #[allow(non_snake_case)]
    let N = rate as usize / 50;
    // Bins of 50 Hz.
    let top = if rate == 8_000 { 68 } else { 140 };
    let spectrum = |frame: &[i16]| -> Vec<f64> {
        (2..=top)
            .map(|k| {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (n, &sample) in frame.iter().enumerate() {
                    let window =
                        0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N as f64).cos();
                    let phase = 2.0 * std::f64::consts::PI * (k * n) as f64 / N as f64;
                    re += window * f64::from(sample) * phase.cos();
                    im -= window * f64::from(sample) * phase.sin();
                }
                10.0 * (re * re + im * im + 1.0).log10()
            })
            .collect()
    };
    let (mut total, mut frames) = (0.0, 0usize);
    let mut at = 0;
    while at + N <= source.len() && at + delay + N <= coded.len() {
        let a = &source[at..at + N];
        let energy: f64 = a.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>() / N as f64;
        if energy > 100.0 * 100.0 {
            let (x, y) = (spectrum(a), spectrum(&coded[at + delay..at + delay + N]));
            let mean: f64 = x
                .iter()
                .zip(&y)
                .map(|(p, q)| (p - q) * (p - q))
                .sum::<f64>()
                / x.len() as f64;
            total += mean.sqrt();
            frames += 1;
        }
        at += N;
    }
    if frames == 0 {
        f64::NAN
    } else {
        total / frames as f64
    }
}

/// The mean over 20 ms frames of the signal's power over the error's, in
/// dB, each frame's held between -10 and 35, frames of near silence left
/// out. It rewards a coded signal that follows the source's waveform, which
/// the spectral distance does not ask for.
fn signal_to_noise(source: &[i16], coded: &[i16], delay: usize, rate: u32) -> f64 {
    let samples = rate as usize / 50;
    let (mut total, mut frames) = (0.0, 0usize);
    let mut at = 0;
    while at + samples <= source.len() && at + delay + samples <= coded.len() {
        let a = &source[at..at + samples];
        let b = &coded[at + delay..at + delay + samples];
        let power: f64 = a.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
        if power / samples as f64 > 100.0 * 100.0 {
            let noise: f64 = a
                .iter()
                .zip(b)
                .map(|(&p, &q)| (f64::from(p) - f64::from(q)).powi(2))
                .sum();
            total += (10.0 * (power / noise.max(1.0)).log10()).clamp(-10.0, 35.0);
            frames += 1;
        }
        at += samples;
    }
    if frames == 0 {
        f64::NAN
    } else {
        total / frames as f64
    }
}

/// The delay of `coded` behind `source`, in samples, up to 20 ms: where
/// their product is largest over the first 10 s.
fn delay_of(source: &[i16], coded: &[i16]) -> usize {
    let span = source.len().min(coded.len()).min(80_000);
    (0..=320usize)
        .max_by_key(|&delay| {
            let mut sum = 0i64;
            for index in 0..span.saturating_sub(delay) {
                sum += i64::from(source[index]) * i64::from(coded[index + delay]);
            }
            sum
        })
        .unwrap_or(0)
}

/// What libopus's decoder makes of a stream; `None` when it refuses it.
fn reference_decode(bit: &Path, out: &Path, rate: u32, channels: usize) -> Option<Vec<i16>> {
    let status = Command::new(tool("opus_demo"))
        .args(["-d", &rate.to_string(), &channels.to_string()])
        .arg(bit)
        .arg(out)
        .output()
        .ok()?;
    if !status.status.success() {
        return None;
    }
    Some(pcm_of(&std::fs::read(out).ok()?))
}

/// Speech from 16-bit samples at 8 and at 16 kHz mono, 20 ms
/// frames, the VoIP application: each encoder at two bitrates per rate.
fn encode() {
    encode_at(8_000, [12_000, 20_000]);
    encode_at(16_000, [16_000, 24_000]);
}

/// Each encoder's stream is decoded by libopus, which shows that a peer
/// can read it, and measured against the source. Then each decoder reads
/// libopus's stream, and `opus_compare` judges it against libopus's own
/// decode.
fn encode_at(rate: u32, bitrates: [u32; 2]) {
    let speech = speech(rate);
    let seconds = speech.len() / rate as usize;
    // `PACKET_MS` has all encoders make packets of 10, 40 or 60 ms.
    let milliseconds: usize = std::env::var("PACKET_MS")
        .ok()
        .and_then(|text| text.parse().ok())
        .unwrap_or(20);
    let samples = rate as usize / 1000 * milliseconds;
    let rate_text = rate.to_string();
    println!(
        "## Encoding speech: {} kHz mono, {milliseconds} ms packets, {seconds} s\n",
        rate / 1000
    );
    let pcm_file = scratch("speech.pcm");
    let bit_file = scratch("coded.bit");
    let out_file = scratch("decoded.pcm");
    std::fs::write(&pcm_file, pcm_bytes(&speech)).unwrap();
    let frames = speech.len() / samples;
    let mut reference_streams = Vec::new();
    for bitrate in bitrates {
        println!("### {} kbit/s asked\n", bitrate / 1000);
        println!(
            "| Encoder | ns per packet | kbit/s made | libopus decodes it | Spectral distance, dB | Signal to noise by frame, dB |"
        );
        println!("|---|---|---|---|---|---|");
        let ns = ref_bench(&[
            "encode",
            pcm_file.to_str().unwrap(),
            &rate_text,
            "1",
            &bitrate.to_string(),
            &ROUNDS.to_string(),
            bit_file.to_str().unwrap(),
            &milliseconds.to_string(),
        ]);
        let stream = std::fs::read(&bit_file).unwrap_or_default();
        let made: usize = packets(&stream)
            .iter()
            .map(|(_, packet)| packet.len())
            .sum();
        let decoded = reference_decode(&bit_file, &out_file, rate, 1);
        let distance = decoded
            .as_ref()
            .map(|pcm| spectral_distance(&speech, pcm, delay_of(&speech, pcm), rate));
        let ratio = decoded
            .as_ref()
            .map(|pcm| signal_to_noise(&speech, pcm, delay_of(&speech, pcm), rate));
        let reference_ns = ns.unwrap_or(0);
        println!(
            "| libopus (reference) | {reference_ns} | {:.1} | yes | {} | {} |",
            made as f64 * 8.0 / (frames as f64 * milliseconds as f64),
            distance.map_or("-".into(), |d| format!("{d:.2}")),
            ratio.map_or("-".into(), |d| format!("{d:.2}")),
        );
        // `opus_compare` wants its reference at 48 kHz stereo, whatever
        // the signal under test.
        let at_48k = reference_decode(&bit_file, &out_file, 48_000, 2).unwrap_or_default();
        reference_streams.push((bitrate, stream, at_48k));
        // `OURS_ASK` asks ours for other bitrates, one row each: for work
        // on one encoder.
        let asks: Vec<u32> = std::env::var("OURS_ASK")
            .ok()
            .map(|text| {
                text.split(',')
                    .filter_map(|part| part.parse().ok())
                    .collect()
            })
            .unwrap_or_default();
        let mut rows: Vec<(String, codecs::MakeEncoder, u32)> = Vec::new();
        for (name, make) in codecs::encoders() {
            if !chosen(name) {
                continue;
            }
            if name == "ours" && !asks.is_empty() {
                for &ask in &asks {
                    rows.push((format!("ours, asked {ask}"), make, ask));
                }
            } else {
                rows.push((name.to_string(), make, bitrate));
            }
        }
        for (name, make, bitrate) in rows {
            let mut best = u64::MAX;
            let mut list: Vec<(u32, Vec<u8>)> = Vec::new();
            let mut problem: Option<String> = None;
            for round in 0..ROUNDS {
                let mut encoder = match catch_unwind(|| make(rate, 1, bitrate)) {
                    Ok(Ok(encoder)) => encoder,
                    Ok(Err(error)) => {
                        problem = Some(error);
                        break;
                    }
                    Err(_) => {
                        problem = Some("panicked when made".into());
                        break;
                    }
                };
                let mut packet = Vec::new();
                let mut spent = 0u64;
                let mut made_now = Vec::new();
                let result = catch_unwind(AssertUnwindSafe(|| {
                    for frame in speech.chunks_exact(samples) {
                        packet.clear();
                        let started = Instant::now();
                        let outcome = encoder.encode(frame, &mut packet);
                        spent += started.elapsed().as_nanos() as u64;
                        outcome?;
                        made_now.push((encoder.final_range().unwrap_or(0), packet.clone()));
                    }
                    Ok::<(), String>(())
                }));
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        problem = Some(error);
                        break;
                    }
                    Err(_) => {
                        problem = Some("panicked".into());
                        break;
                    }
                }
                best = best.min(spent / frames.max(1) as u64);
                if round == 0 {
                    list = made_now;
                }
            }
            if let Some(problem) = problem {
                println!("| {name} | failed: {problem} | - | - | - | - |");
                continue;
            }
            write_packets(&bit_file, &list);
            let made: usize = list.iter().map(|(_, packet)| packet.len()).sum();
            let decoded = reference_decode(&bit_file, &out_file, rate, 1);
            let distance = decoded
                .as_ref()
                .map(|pcm| spectral_distance(&speech, pcm, delay_of(&speech, pcm), rate));
            let ratio = decoded
                .as_ref()
                .map(|pcm| signal_to_noise(&speech, pcm, delay_of(&speech, pcm), rate));
            println!(
                "| {name} | {best} ({:.2} x) | {:.1} | {} | {} | {} |",
                best as f64 / reference_ns.max(1) as f64,
                made as f64 * 8.0 / (frames as f64 * milliseconds as f64),
                if decoded.is_some() { "yes" } else { "no" },
                distance.map_or("-".into(), |d| format!("{d:.2}")),
                ratio.map_or("-".into(), |d| format!("{d:.2}")),
            );
        }
        println!();
    }
    if std::env::var("ONLY").is_ok() {
        return;
    }
    println!(
        "### Each decoder on libopus's stream, {} kHz mono\n",
        rate / 1000
    );
    println!(
        "| Decoder | {} kbit/s | {} kbit/s |",
        bitrates[0] / 1000,
        bitrates[1] / 1000
    );
    println!("|---|---|---|");
    let reference_pcm = scratch("reference.pcm");
    for (name, make) in codecs::decoders() {
        let mut cells = Vec::new();
        for (_, stream, reference) in &reference_streams {
            std::fs::write(&reference_pcm, pcm_bytes(reference)).unwrap();
            let list = packets(stream);
            let cell = match catch_unwind(|| make(rate, 1)) {
                Ok(Ok(mut decoder)) => {
                    let decoded = decode_stream(decoder.as_mut(), &list);
                    if decoded.panics > 0 {
                        "panicked".to_string()
                    } else {
                        match compare(&reference_pcm, &decoded.pcm, rate, false, &out_file) {
                            Some(quality) => format!("passes, {quality:.1} %"),
                            None => "fails".to_string(),
                        }
                    }
                }
                _ => "cannot be made".to_string(),
            };
            cells.push(cell);
        }
        println!("| {name} | {} | {} |", cells[0], cells[1]);
    }
    for file in [pcm_file, bit_file, out_file, reference_pcm] {
        let _ = std::fs::remove_file(file);
    }
    println!();
}

/// Speech of our own coded by libopus at `bitrate`, as a stream in
/// `opus_demo`'s format: what the bridge decodes.
fn speech_stream(rate: u32, bitrate: u32) -> Vec<u8> {
    let pcm_file = scratch("stream.pcm");
    let bit_file = scratch("stream.bit");
    std::fs::write(&pcm_file, pcm_bytes(&speech(rate))).unwrap();
    ref_bench(&[
        "encode",
        pcm_file.to_str().unwrap(),
        &rate.to_string(),
        "1",
        &bitrate.to_string(),
        "1",
        bit_file.to_str().unwrap(),
    ]);
    let stream = std::fs::read(&bit_file).unwrap_or_default();
    for file in [pcm_file, bit_file] {
        let _ = std::fs::remove_file(file);
    }
    stream
}

/// Decoding the bridge's own traffic: speech coded by libopus at 8 and at
/// 16 kHz mono in 20 ms packets, decoded at the same rate and at the other
/// one. Time for each packet beside libopus, and whether the samples are
/// libopus's.
fn speech_decode() {
    // Many passes: the streams are short, and the least time of many is
    // steadier than of few.
    const PASSES: usize = 40;
    println!("## Decoding speech coded by libopus: ns per packet, best of {PASSES} passes\n");
    println!("| Decoder | Stream | ns per packet | Times libopus | Output |");
    println!("|---|---|---|---|---|");
    let bit_file = scratch("speech.bit");
    let out_file = scratch("speech.out");
    let reference_pcm = scratch("speech.ref");
    // Coded at, bits per second, decoded at. The last two are a peer that
    // sends another rate than the bridge's other side has.
    for (coded, bitrate, rate) in [
        (8_000, 12_000, 8_000),
        (8_000, 20_000, 8_000),
        (16_000, 16_000, 16_000),
        (16_000, 24_000, 16_000),
        (16_000, 20_000, 8_000),
        (8_000, 16_000, 16_000),
        // A peer with full audio bandwidth: hybrid frames at this rate,
        // CELT frames at the higher one.
        (48_000, 28_000, 16_000),
        (48_000, 28_000, 8_000),
        (48_000, 96_000, 16_000),
        (48_000, 96_000, 8_000),
    ] {
        let stream = speech_stream(coded, bitrate);
        let list = packets(&stream);
        std::fs::write(&bit_file, &stream).unwrap();
        // What the encoder chose: frames by mode.
        let (mut silk, mut hybrid, mut celt) = (0, 0, 0);
        for (_, packet) in &list {
            match packet.first().map(|byte| byte >> 3) {
                Some(0..=11) => silk += 1,
                Some(12..=15) => hybrid += 1,
                Some(_) => celt += 1,
                None => {}
            }
        }
        let modes = if hybrid == 0 && celt == 0 {
            String::new()
        } else {
            format!(" ({silk} SILK, {hybrid} hybrid, {celt} CELT)")
        };
        let label = if coded == rate {
            format!("{} kHz, {} kbit/s", rate / 1000, bitrate / 1000)
        } else {
            format!(
                "{} kHz, {} kbit/s, given out at {} kHz{modes}",
                coded / 1000,
                bitrate / 1000,
                rate / 1000
            )
        };
        let reference_ns = ref_bench(&[
            "decode",
            bit_file.to_str().unwrap(),
            &rate.to_string(),
            "1",
            &PASSES.to_string(),
        ])
        .unwrap_or(0);
        println!("| libopus (reference) | {label} | {reference_ns} | 1.00 | - |");
        let same_rate = reference_decode(&bit_file, &out_file, rate, 1).unwrap_or_default();
        let at_48k = reference_decode(&bit_file, &out_file, 48_000, 2).unwrap_or_default();
        std::fs::write(&reference_pcm, pcm_bytes(&at_48k)).unwrap();
        for (name, make) in codecs::decoders() {
            if !chosen(name) {
                continue;
            }
            let Some(ns) = time_decoder_over(make, rate, 1, &list, PASSES) else {
                println!("| {name} | {label} | failed | - | - |");
                continue;
            };
            let verdict = match catch_unwind(|| make(rate, 1)) {
                Ok(Ok(mut decoder)) => {
                    let decoded = decode_stream(decoder.as_mut(), &list);
                    if decoded.panics > 0 {
                        "panicked".to_string()
                    } else if decoded.errors > 0 {
                        format!("refused {} of {} packets", decoded.errors, list.len())
                    } else if decoded.pcm == same_rate {
                        "libopus's, sample for sample".to_string()
                    } else {
                        match compare(&reference_pcm, &decoded.pcm, rate, false, &out_file) {
                            Some(quality) => format!("passes, {quality:.1} %"),
                            None => "fails".to_string(),
                        }
                    }
                }
                _ => "cannot be made".to_string(),
            };
            println!(
                "| {name} | {label} | {ns} | {:.2} | {verdict} |",
                ns as f64 / reference_ns.max(1) as f64
            );
        }
    }
    for file in [bit_file, out_file, reference_pcm] {
        let _ = std::fs::remove_file(file);
    }
    println!();
}

/// Many calls on one core, as a server has them: 1, 10, 100 and so on up
/// to `limit` pairs of a decoder and an encoder, mono, at 8 and at 16 kHz.
/// In each round every pair in turn decodes its next packet of speech
/// coded by libopus and encodes its next 20 ms of the speech, each pair
/// starting at its own place in both. With many pairs, a pair's state and
/// data have left the caches before its turn comes again; one pair is the
/// warm loop of the other tables. libopus is run the same way by
/// `ref_bench streams`. Every call is timed on its own, on both sides.
fn streams(limit: usize) {
    const PASSES: usize = 3;
    // Calls of each kind in a pass, at least 20 rounds.
    const CALLS: usize = 50_000;
    let bit_file = scratch("streams.bit");
    let pcm_file = scratch("streams.pcm");
    for rate in [8_000u32, 16_000] {
        let bitrate = rate * 3 / 2;
        let speech = speech(rate);
        let stream = speech_stream(rate, bitrate);
        std::fs::write(&bit_file, &stream).unwrap();
        std::fs::write(&pcm_file, pcm_bytes(&speech)).unwrap();
        let list = packets(&stream);
        let frames: Vec<&[i16]> = speech.chunks_exact(rate as usize / 50).collect();
        println!(
            "## Many streams in turn: {} kHz mono, {} kbit/s, ns per call, best of {PASSES} passes\n",
            rate / 1000,
            bitrate / 1000
        );
        let mut sizes = String::new();
        let mut rows = Vec::new();
        let mut count = 1;
        while count <= limit.max(1) {
            let rounds = (CALLS / count).max(20);
            let (mut ours_decode, mut ours_encode) = (u64::MAX, u64::MAX);
            let (mut ref_decode, mut ref_encode) = (u64::MAX, u64::MAX);
            for _ in 0..PASSES {
                let (decode, encode) = streams_pass(count, rounds, rate, bitrate, &list, &frames);
                ours_decode = ours_decode.min(decode);
                ours_encode = ours_encode.min(encode);
                let output = Command::new(tool("ref_bench"))
                    .args([
                        "streams",
                        bit_file.to_str().unwrap(),
                        pcm_file.to_str().unwrap(),
                        &rate.to_string(),
                        &bitrate.to_string(),
                        &count.to_string(),
                        &rounds.to_string(),
                    ])
                    .output()
                    .unwrap();
                let text = String::from_utf8_lossy(&output.stdout).into_owned();
                let field = |name: &str| -> u64 {
                    text.split_whitespace()
                        .find_map(|part| part.strip_prefix(name))
                        .and_then(|number| number.parse().ok())
                        .unwrap_or(0)
                };
                ref_decode = ref_decode.min(field("decode_ns="));
                ref_encode = ref_encode.min(field("encode_ns="));
                if sizes.is_empty() {
                    sizes = format!(
                        "State of one stream, bytes: ours {} to decode and {} to encode, libopus {} and {}.\n",
                        std::mem::size_of::<ours::Decoder>(),
                        std::mem::size_of::<ours::Encoder>(),
                        field("decoder_bytes="),
                        field("encoder_bytes="),
                    );
                }
            }
            rows.push(format!(
                "| {count} | {ours_decode} ({:.2} x) | {ref_decode} | {ours_encode} ({:.2} x) | {ref_encode} |",
                ours_decode as f64 / ref_decode.max(1) as f64,
                ours_encode as f64 / ref_encode.max(1) as f64,
            ));
            count *= 10;
        }
        println!("{sizes}");
        println!("| Streams | Decode, ours | Decode, libopus | Encode, ours | Encode, libopus |");
        println!("|---|---|---|---|---|");
        for row in rows {
            println!("{row}");
        }
        println!();
    }
    for file in [bit_file, pcm_file] {
        let _ = std::fs::remove_file(file);
    }
}

/// One pass of `streams` for our own codec: the mean ns of a decoded packet
/// and of an encoded frame.
fn streams_pass(
    count: usize,
    rounds: usize,
    rate: u32,
    bitrate: u32,
    list: &[(u32, &[u8])],
    frames: &[&[i16]],
) -> (u64, u64) {
    let decoder_of = codecs::decoders()[0].1;
    let encoder_of = codecs::encoders()[0].1;
    let mut pairs: Vec<(Box<dyn Decode>, Box<dyn codecs::Encode>, usize)> = (0..count)
        .map(|stream| {
            (
                decoder_of(rate, 1).unwrap(),
                encoder_of(rate, 1, bitrate).unwrap(),
                stream * list.len() / count,
            )
        })
        .collect();
    let (mut pcm, mut packet) = (Vec::new(), Vec::new());
    let (mut decode_ns, mut encode_ns) = (0u64, 0u64);
    for round in 0..=rounds {
        for (decoder, encoder, start) in &mut pairs {
            let at = *start + round;
            pcm.clear();
            packet.clear();
            let t0 = Instant::now();
            let _ = decoder.decode(list[at % list.len()].1, &mut pcm);
            let t1 = Instant::now();
            let _ = encoder.encode(frames[at % frames.len()], &mut packet);
            let t2 = Instant::now();
            if round > 0 {
                decode_ns += (t1 - t0).as_nanos() as u64;
                encode_ns += (t2 - t1).as_nanos() as u64;
            }
        }
    }
    let calls = (count * rounds) as u64;
    (decode_ns / calls, encode_ns / calls)
}

/// Runs one decoder or encoder over and over for `seconds`, for a profiler
/// to watch: the decoder on the SILK vectors 02 to 04 at 8 kHz mono, or on
/// all 12 at 48 kHz stereo with `wide`, or on speech coded by libopus at
/// `speech_rate`, decoded at that rate; the encoder on the narrowband
/// speech at 12 kbit/s. `name` is the start of a codec's name in the tables.
fn spin(what: &str, name: &str, seconds: u64, wide: bool, speech_rate: Option<u32>) {
    let span = std::time::Duration::from_secs(seconds);
    let begun: Instant;
    let mut passes = 0u64;
    let mut done = 0u64;
    if what == "decode" {
        let Some((_, make)) = codecs::decoders()
            .into_iter()
            .find(|(label, _)| label.starts_with(name))
        else {
            panic!("no decoder {name}");
        };
        let numbers: Vec<usize> = if wide {
            (1..=12).collect()
        } else {
            vec![2, 3, 4]
        };
        // `SPIN_OUT` gives the stream out at another rate than it is coded at.
        let out_rate = std::env::var("SPIN_OUT")
            .ok()
            .and_then(|text| text.parse().ok());
        let (rate, channels) = match speech_rate {
            Some(rate) => (out_rate.unwrap_or(rate), 1),
            None if wide => (48_000, 2),
            None => (8_000, 1),
        };
        // `SPIN_CODED` codes the speech at another rate than 8 or 16 kHz,
        // as a peer with full audio bandwidth does.
        let speech_rate = speech_rate.map(|rate| {
            std::env::var("SPIN_CODED")
                .ok()
                .and_then(|text| text.parse().ok())
                .unwrap_or(rate)
        });
        let streams: Vec<Vec<u8>> = if let Some(rate) = speech_rate {
            vec![speech_stream(
                rate,
                std::env::var("SPIN_BITRATE")
                    .ok()
                    .and_then(|text| text.parse().ok())
                    .unwrap_or(rate * 3 / 2),
            )]
        } else {
            numbers
                .iter()
                .map(|&number| std::fs::read(vector("rfc8251", number, ".bit")).unwrap())
                .collect()
        };
        let mut frame = Vec::new();
        // The clock starts once the input is ready.
        begun = Instant::now();
        while begun.elapsed() < span {
            for stream in &streams {
                let mut decoder = make(rate, channels).unwrap();
                for (_, packet) in packets(stream) {
                    frame.clear();
                    let _ = decoder.decode(packet, &mut frame);
                    done += 1;
                }
            }
            passes += 1;
        }
    } else {
        let Some((_, make)) = codecs::encoders()
            .into_iter()
            .find(|(label, _)| label.starts_with(name))
        else {
            panic!("no encoder {name}");
        };
        // `SPIN_RATE` gives the speech's rate, 8 kHz without it.
        let rate: u32 = std::env::var("SPIN_RATE")
            .ok()
            .and_then(|text| text.parse().ok())
            .unwrap_or(8_000);
        let speech = speech(rate);
        let mut packet = Vec::new();
        begun = Instant::now();
        while begun.elapsed() < span {
            let mut encoder = make(rate, 1, rate * 3 / 2).unwrap();
            for frame in speech.chunks_exact(rate as usize / 50) {
                packet.clear();
                let _ = encoder.encode(frame, &mut packet);
                done += 1;
            }
            passes += 1;
        }
    }
    eprintln!(
        "{passes} passes, {} ns per packet",
        begun.elapsed().as_nanos() as u64 / done.max(1)
    );
}

/// A small generator, so a run repeats exactly (xorshift64*).
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, limit: usize) -> usize {
        (self.next() % limit.max(1) as u64) as usize
    }
}

/// `count` damaged packets per decoder: real packets from the vectors with
/// bytes changed, cut short, grown or made up, as a peer or a fault on the
/// path might send. A decoder may refuse a packet; it must not panic, and
/// must not take long. Not coverage-guided: a first look only.
fn mutate(count: usize) {
    println!("## Damaged packets: {count} per decoder, 48 kHz stereo, seed 1\n");
    let streams: Vec<Vec<u8>> = (1..=12)
        .map(|number| std::fs::read(vector("rfc8251", number, ".bit")).unwrap())
        .collect();
    let pool: Vec<&[u8]> = streams
        .iter()
        .flat_map(|stream| packets(stream).into_iter().map(|(_, packet)| packet))
        .filter(|packet| !packet.is_empty())
        .collect();
    println!("| Decoder | Panics | Refused | Slowest packet, µs | First panic |");
    println!("|---|---|---|---|---|");
    // Panics are counted, not shown one by one.
    let hook = std::panic::take_hook();
    for (name, make) in codecs::decoders() {
        let last_panic = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let seen = last_panic.clone();
        std::panic::set_hook(Box::new(move |info| {
            let mut text = seen.lock().unwrap();
            if text.is_empty() {
                *text = info.to_string().replace('\n', " ");
            }
        }));
        let mut random = Random(1);
        let (mut panics, mut refused) = (0usize, 0usize);
        let mut slowest = 0u128;
        let mut decoder = make(48_000, 2).ok();
        let mut frame = Vec::new();
        for _ in 0..count {
            let mut packet = pool[random.below(pool.len())].to_vec();
            match random.below(6) {
                0 => {
                    for _ in 0..1 + random.below(3) {
                        let at = random.below(packet.len());
                        packet[at] ^= 1 << random.below(8);
                    }
                }
                1 => packet.truncate(1 + random.below(packet.len())),
                2 => {
                    let at = random.below(packet.len());
                    packet[at] = random.next() as u8;
                }
                3 => {
                    packet = (0..1 + random.below(64))
                        .map(|_| random.next() as u8)
                        .collect();
                }
                4 => {
                    let more = random.below(400);
                    packet.extend((0..more).map(|_| random.next() as u8));
                }
                _ => packet[0] = random.next() as u8,
            }
            let Some(live) = decoder.as_mut() else {
                decoder = make(48_000, 2).ok();
                continue;
            };
            frame.clear();
            let started = Instant::now();
            let result = catch_unwind(AssertUnwindSafe(|| live.decode(&packet, &mut frame)));
            slowest = slowest.max(started.elapsed().as_micros());
            match result {
                Ok(Ok(())) => {}
                Ok(Err(_)) => refused += 1,
                Err(_) => {
                    panics += 1;
                    // Its state may be broken: a new one.
                    decoder = make(48_000, 2).ok();
                }
            }
        }
        let first = last_panic.lock().unwrap().clone();
        let first: String = first.chars().take(110).collect();
        println!(
            "| {name} | {panics} | {refused} | {slowest} | {} |",
            if first.is_empty() { "-" } else { &first }
        );
    }
    std::panic::set_hook(hook);
    println!();
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let count = arguments
        .get(1)
        .and_then(|text| text.parse().ok())
        .unwrap_or(200_000);
    match arguments.first().map(String::as_str) {
        Some("conformance") => conformance(),
        Some("speed") => speed(),
        Some("speed-by-vector") => speed_by_vector(),
        Some("encode") => encode(),
        Some("mutate") => mutate(count),
        Some("speech-decode") => speech_decode(),
        Some("streams") => streams(
            arguments
                .get(1)
                .and_then(|text| text.parse().ok())
                .unwrap_or(1_000),
        ),
        Some("spin-decode")
        | Some("spin-decode-wide")
        | Some("spin-decode-speech")
        | Some("spin-decode-speech-wide")
        | Some("spin-encode") => {
            let what = arguments[0].as_str();
            let name = arguments.get(1).map_or("opus1", String::as_str);
            let seconds = arguments
                .get(2)
                .and_then(|text| text.parse().ok())
                .unwrap_or(10);
            let kind = if what == "spin-encode" {
                "encode"
            } else {
                "decode"
            };
            spin(
                kind,
                name,
                seconds,
                what == "spin-decode-wide",
                match what {
                    "spin-decode-speech" => Some(8_000),
                    "spin-decode-speech-wide" => Some(16_000),
                    _ => None,
                },
            );
        }
        Some("all") => {
            conformance();
            speed();
            speech_decode();
            encode();
            streams(1_000);
            mutate(count);
        }
        _ => {
            eprintln!(
                "usage: opus-ref conformance | speed | speed-by-vector | speech-decode | encode | streams [N] | mutate [N] | all [N]"
            );
            std::process::exit(2);
        }
    }
}
