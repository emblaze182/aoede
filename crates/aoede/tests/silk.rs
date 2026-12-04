//! The SILK decoder against the reference library's: speech-like signals
//! coded by libopus forced to SILK and decoded by libopus at the stream's
//! own rate (`docker/opus-ref/silk_fixture.c`). For every packet our
//! decoder must end with the same range and give the same samples.

use aoede::range::RangeDecoder;
use aoede::{packet, silk, Decoder};

fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
        .collect()
}

/// The checksum the fixture carries: 64-bit FNV-1a over the samples as
/// little-endian bytes.
fn fnv(samples: &[i16]) -> u64 {
    samples
        .iter()
        .flat_map(|sample| sample.to_le_bytes())
        .fold(14_695_981_039_346_656_037, |sum, byte| {
            (sum ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
        })
}

struct Packet {
    /// Lost, and stood in for with the help of the packet after it.
    recovered: bool,
    bytes: Vec<u8>,
    range: u32,
    samples: usize,
    fnv: u64,
}

/// The rate a fixture was decoded at, and its packets.
fn read(fixture: &str) -> (usize, Vec<Packet>) {
    let mut lines = fixture.lines();
    let head: Vec<&str> = lines.next().unwrap().split(' ').collect();
    assert_eq!(head[0], "silk");
    let packets = lines
        .map(|line| {
            let fields: Vec<&str> = line.split(' ').collect();
            Packet {
                recovered: fields[0] == "+",
                // "-" and "+" are packets that were lost.
                bytes: if fields[0] == "-" || fields[0] == "+" {
                    Vec::new()
                } else {
                    hex(fields[0])
                },
                range: fields[1].parse().unwrap(),
                samples: fields[2].parse().unwrap(),
                fnv: fields[3].parse().unwrap(),
            }
        })
        .collect();
    // The first fixtures were decoded at the rate they were coded at and
    // do not name it again.
    (head.get(5).unwrap_or(&head[1]).parse().unwrap(), packets)
}

/// Replays a fixture through the SILK decoder, at the rate the reference
/// decoded it at. Returns the packets checked, and the rates SILK ran at.
fn replay_silk(fixture: &str) -> (usize, Vec<silk::Rate>) {
    let (hertz, packets) = read(fixture);
    let output = match hertz {
        8_000 => silk::Output::Hz8000,
        12_000 => silk::Output::Hz12000,
        16_000 => silk::Output::Hz16000,
        24_000 => silk::Output::Hz24000,
        _ => silk::Output::Hz48000,
    };
    let mut decoder = silk::Decoder::new(output);
    let mut out = [0i16; 2_880];
    let mut rates = Vec::new();
    for (number, packet) in packets.iter().enumerate() {
        if packet.recovered {
            // Lost; the packet after it is asked for its low-rate copy.
            let next = packet::parse(&packets[number + 1].bytes).unwrap();
            let rate = match next.toc.bandwidth {
                aoede::Bandwidth::Narrow => silk::Rate::Hz8000,
                aoede::Bandwidth::Medium => silk::Rate::Hz12000,
                _ => silk::Rate::Hz16000,
            };
            let mut range = RangeDecoder::new(next.frames()[0]);
            let milliseconds = usize::from(next.toc.frame_samples) / 48;
            let samples = decoder
                .recover(&mut range, rate, milliseconds, false, &mut out)
                .unwrap();
            assert_eq!(samples, packet.samples, "packet {number}: samples");
            assert_eq!(
                fnv(&out[..samples]),
                packet.fnv,
                "packet {number}: recovered"
            );
            continue;
        }
        if packet.bytes.len() <= 1 {
            // Lost, or not filled by the encoder in a pause.
            let milliseconds = packet.samples * 1000 / hertz;
            let samples = decoder.conceal(milliseconds, &mut out);
            assert_eq!(samples, packet.samples, "packet {number}: samples");
            assert_eq!(
                fnv(&out[..samples]),
                packet.fnv,
                "packet {number}: concealed"
            );
            continue;
        }
        let frames = packet::parse(&packet.bytes).unwrap();
        assert_eq!(frames.len(), 1);
        let rate = match frames.toc.bandwidth {
            aoede::Bandwidth::Narrow => silk::Rate::Hz8000,
            aoede::Bandwidth::Medium => silk::Rate::Hz12000,
            _ => silk::Rate::Hz16000,
        };
        if rates.last() != Some(&rate) {
            rates.push(rate);
        }
        let mut range = RangeDecoder::new(frames.frames()[0]);
        let milliseconds = usize::from(frames.toc.frame_samples) / 48;
        let samples = decoder
            .decode(&mut range, rate, milliseconds, false, &mut out)
            .unwrap();
        assert_eq!(samples, packet.samples, "packet {number}: samples");
        assert_eq!(range.range(), packet.range, "packet {number}: range");
        assert_eq!(fnv(&out[..samples]), packet.fnv, "packet {number}: sound");
    }
    (packets.len(), rates)
}

/// Replays a fixture decoded at 8 or 16 kHz through the whole Opus
/// decoder as well. Returns the packets checked.
fn replay(fixture: &str) -> usize {
    let (hertz, packets) = read(fixture);
    let mut decoder = Decoder::new(match hertz {
        8_000 => silk::Output::Hz8000,
        _ => silk::Output::Hz16000,
    });
    let mut out = [0i16; 960];
    for (number, packet) in packets.iter().enumerate() {
        if packet.recovered {
            let next = &packets[number + 1].bytes;
            let samples = decoder.recover(next, &mut out[..packet.samples]);
            assert_eq!(
                fnv(&out[..samples]),
                packet.fnv,
                "packet {number}: recovered"
            );
            continue;
        }
        if packet.bytes.is_empty() {
            let samples = decoder.conceal(&mut out[..packet.samples]);
            assert_eq!(
                fnv(&out[..samples]),
                packet.fnv,
                "packet {number}: concealed"
            );
            continue;
        }
        let samples = decoder.decode(&packet.bytes, &mut out).unwrap();
        assert_eq!(samples, packet.samples, "packet {number}: samples");
        assert_eq!(
            decoder.final_range(),
            packet.range,
            "packet {number}: range"
        );
        assert_eq!(fnv(&out[..samples]), packet.fnv, "packet {number}: sound");
    }
    assert_eq!(replay_silk(fixture).0, packets.len());
    packets.len()
}

#[test]
fn narrowband_speech_is_the_reference_decoders_sample_for_sample() {
    assert_eq!(replay(include_str!("fixtures/silk-nb-20.txt")), 200);
    assert_eq!(replay(include_str!("fixtures/silk-nb-20-high.txt")), 150);
}

#[test]
fn wideband_speech_is_the_reference_decoders_sample_for_sample() {
    assert_eq!(replay(include_str!("fixtures/silk-wb-20.txt")), 200);
    assert_eq!(replay(include_str!("fixtures/silk-wb-20-low.txt")), 150);
}

#[test]
fn frames_of_ten_milliseconds_are_decoded() {
    assert_eq!(replay(include_str!("fixtures/silk-nb-10.txt")), 200);
    assert_eq!(replay(include_str!("fixtures/silk-wb-10.txt")), 200);
}

#[test]
fn packets_of_two_and_three_frames_are_decoded() {
    assert_eq!(replay(include_str!("fixtures/silk-nb-40.txt")), 100);
    assert_eq!(replay(include_str!("fixtures/silk-wb-60.txt")), 66);
}

#[test]
fn low_rate_copies_of_earlier_frames_are_read_past() {
    assert_eq!(replay(include_str!("fixtures/silk-nb-20-fec.txt")), 150);
    assert_eq!(replay(include_str!("fixtures/silk-wb-60-fec.txt")), 66);
}

#[test]
fn medium_band_speech_is_the_reference_decoders_sample_for_sample() {
    assert_eq!(replay_silk(include_str!("fixtures/silk-mb-20.txt")).0, 150);
    assert_eq!(replay_silk(include_str!("fixtures/silk-mb-10.txt")).0, 200);
}

/// Every pair of SILK's rate and a rate given out, the reference's way.
#[test]
fn each_rate_is_given_out_at_every_other() {
    for fixture in [
        include_str!("fixtures/silk-nb-to-12.txt"),
        include_str!("fixtures/silk-nb-to-24.txt"),
        include_str!("fixtures/silk-nb-to-48.txt"),
        include_str!("fixtures/silk-mb-to-24.txt"),
        include_str!("fixtures/silk-mb-to-48.txt"),
        include_str!("fixtures/silk-wb-to-12.txt"),
        include_str!("fixtures/silk-wb-to-24.txt"),
        include_str!("fixtures/silk-wb-to-48.txt"),
    ] {
        assert_eq!(replay_silk(fixture).0, 75);
    }
    for fixture in [
        include_str!("fixtures/silk-nb-to-16.txt"),
        include_str!("fixtures/silk-mb-to-8.txt"),
        include_str!("fixtures/silk-mb-to-16.txt"),
        include_str!("fixtures/silk-wb-to-8.txt"),
    ] {
        assert_eq!(replay(fixture), 75);
    }
}

/// A stream that moves between SILK's three rates while it is given out
/// at one.
#[test]
fn a_stream_that_changes_its_rate_is_followed() {
    use silk::Rate::{Hz12000, Hz16000, Hz8000};
    for fixture in [
        include_str!("fixtures/silk-moving-to-8.txt"),
        include_str!("fixtures/silk-moving-to-16.txt"),
    ] {
        let (packets, rates) = replay_silk(fixture);
        assert_eq!(packets, 200);
        for rate in [Hz8000, Hz12000, Hz16000] {
            assert!(rates.contains(&rate), "the stream never ran at {rate:?}");
        }
        assert!(
            rates.len() >= 6,
            "the stream changed its rate {} times",
            rates.len()
        );
        assert_eq!(replay(fixture), 200);
    }
}

/// How many of a fixture's packets were lost, and how many the encoder
/// left empty.
fn gaps(fixture: &str) -> (usize, usize) {
    let (_, packets) = read(fixture);
    (
        packets
            .iter()
            .filter(|packet| packet.bytes.is_empty())
            .count(),
        packets
            .iter()
            .filter(|packet| packet.bytes.len() == 1)
            .count(),
    )
}

/// Lost packets are concealed as the reference conceals them, and what
/// follows a gap is decoded as the reference decodes it.
#[test]
fn a_lost_packet_is_recovered_from_the_copy_in_the_next() {
    for (fixture, least) in [
        (include_str!("fixtures/silk-wb-20-fec-recover.txt"), 40),
        (include_str!("fixtures/silk-nb-20-fec-recover.txt"), 40),
        (include_str!("fixtures/silk-wb-60-fec-recover.txt"), 20),
        (include_str!("fixtures/silk-wb-40-fec-recover-to-8.txt"), 30),
        (include_str!("fixtures/silk-mb-10-fec-recover.txt"), 60),
    ] {
        let recovered = fixture.lines().filter(|line| line.starts_with('+')).count();
        assert!(recovered >= least, "only {recovered} packets recovered");
        replay_silk(fixture);
    }
    // Through the whole Opus decoder as well.
    for fixture in [
        include_str!("fixtures/silk-wb-20-fec-recover.txt"),
        include_str!("fixtures/silk-nb-20-fec-recover.txt"),
        include_str!("fixtures/silk-wb-40-fec-recover-to-8.txt"),
    ] {
        replay(fixture);
    }
}

#[test]
fn lost_packets_are_concealed_as_the_reference_conceals_them() {
    for (fixture, packets) in [
        (include_str!("fixtures/silk-nb-20-loss.txt"), 300),
        (include_str!("fixtures/silk-wb-20-loss.txt"), 300),
        (include_str!("fixtures/silk-mb-20-loss.txt"), 200),
        (include_str!("fixtures/silk-nb-10-loss.txt"), 400),
        (include_str!("fixtures/silk-wb-60-loss.txt"), 100),
        (include_str!("fixtures/silk-wb-20-fec-loss.txt"), 200),
        (include_str!("fixtures/silk-wb-to-8-loss.txt"), 200),
        (include_str!("fixtures/silk-moving-to-16-loss.txt"), 300),
    ] {
        let (lost, _) = gaps(fixture);
        assert!(lost * 12 > packets, "only {lost} of {packets} packets lost");
        assert_eq!(replay(fixture), packets);
    }
    // Runs of several lost packets, at 12 kHz.
    let heavy = include_str!("fixtures/silk-mb-20-heavy-loss.txt");
    assert!(gaps(heavy).0 > 60);
    assert_eq!(replay_silk(heavy).0, 200);
}

/// A sender that stops in a pause: the packets it leaves empty, and those
/// it does not send at all, give the background noise the reference gives.
#[test]
fn a_pause_that_is_not_sent_gives_comfort_noise() {
    for fixture in [
        include_str!("fixtures/silk-nb-20-dtx.txt"),
        include_str!("fixtures/silk-wb-20-dtx.txt"),
        include_str!("fixtures/silk-wb-20-dtx-loss.txt"),
    ] {
        let (_, empty) = gaps(fixture);
        assert!(empty > 20, "the encoder left only {empty} packets empty");
        assert_eq!(replay(fixture), 500);
    }
}

/// A server holds a decoder for every call, and each packet finds the
/// decoder's state cold in memory: what it keeps between packets is
/// what it costs. A decoder of one channel keeps no more than speech
/// needs, 6 KB; what only CELT or two channels need is made when they
/// come.
#[test]
fn a_decoder_of_one_channel_keeps_6_kb_between_packets() {
    let bytes = core::mem::size_of::<Decoder>();
    assert!(bytes <= 6 * 1024, "{bytes} bytes");
}
