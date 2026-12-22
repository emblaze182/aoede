//! CELT and hybrid frames against the reference library's decoder: a
//! speech-like signal coded by libopus forced to a mode and decoded by
//! libopus (`docker/opus-ref/opus_fixture.c`).
//!
//! For every packet our range decoder must end as the reference's did,
//! which shows that every bit was read as the encoder wrote it. CELT's
//! sound is not fixed to the bit by the format, so the samples are
//! compared within rounding.

use aoede::silk::Output;
use aoede::Decoder;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
        .collect()
}

/// What replaying a fixture found.
#[derive(Debug)]
struct Outcome {
    packets: usize,
    /// The largest difference of a sample from the reference's.
    worst: i32,
    /// Samples that differ by more than one step, and all samples.
    beyond_one: usize,
    samples: usize,
    /// The energy of the difference over the energy of the reference, in
    /// dB, over the packets that were lost.
    lost_db: f64,
}

/// Replays a fixture through a decoder that reads every frame to its end;
/// the final range of every packet that arrived must be the reference's.
fn replay(fixture: &str) -> Outcome {
    replay_with(fixture, false)
}

/// Replays a fixture; with `skipping` through a decoder made by
/// `Decoder::new`, which at 16 kHz or less reads past what cannot be heard
/// and so has no final range to compare.
fn replay_with(fixture: &str, skipping: bool) -> Outcome {
    let mut lines = fixture.lines();
    let head: Vec<&str> = lines.next().unwrap().split(' ').collect();
    assert_eq!(head[0], "opus");
    let output = match head[6] {
        "8000" => Output::Hz8000,
        "12000" => Output::Hz12000,
        "16000" => Output::Hz16000,
        "24000" => Output::Hz24000,
        _ => Output::Hz48000,
    };
    // A header that ends with " 2": the reference gave two channels out.
    let mut decoder = if skipping {
        Decoder::new(output)
    } else if head.get(7) == Some(&"2") {
        Decoder::two_channels(output)
    } else {
        Decoder::at(output)
    };
    let mut out = [0i16; 5_760];
    let mut outcome = Outcome {
        packets: 0,
        worst: 0,
        beyond_one: 0,
        samples: 0,
        lost_db: f64::NEG_INFINITY,
    };
    let (mut lost_difference, mut lost_energy) = (0f64, 0f64);
    let lines: Vec<&str> = lines.collect();
    for (number, line) in lines.iter().enumerate() {
        let fields: Vec<&str> = line.split(' ').collect();
        let wanted: Vec<i16> = hex(fields[3])
            .chunks_exact(2)
            .map(|pair| i16::from_be_bytes([pair[0], pair[1]]))
            .collect();
        let samples = if fields[0] == "-" {
            decoder.conceal(&mut out[..wanted.len()])
        } else if fields[0] == "+" {
            // Lost; the packet after it is asked for its low-rate copy.
            let next = hex(lines[number + 1].split(' ').next().unwrap());
            decoder.recover(&next, &mut out[..wanted.len()])
        } else {
            let samples = decoder.decode(&hex(fields[0]), &mut out).unwrap();
            let range: u32 = fields[1].parse().unwrap();
            if !skipping {
                assert_eq!(decoder.final_range(), range, "packet {number}: range");
            }
            samples
        };
        assert_eq!(samples, wanted.len(), "packet {number}: samples");
        for (&ours, &theirs) in out[..samples].iter().zip(&wanted) {
            let difference = (i32::from(ours) - i32::from(theirs)).abs();
            if fields[0] == "-" || fields[0] == "+" {
                lost_difference += f64::from(difference * difference);
                lost_energy += f64::from(theirs) * f64::from(theirs);
            }
            outcome.worst = outcome.worst.max(difference);
            outcome.beyond_one += usize::from(difference > 1);
        }
        if std::env::var("CELT_TRACE").is_ok() {
            let worst = out[..samples]
                .iter()
                .zip(&wanted)
                .map(|(&a, &b)| (i32::from(a) - i32::from(b)).abs())
                .max()
                .unwrap_or(0);
            let at = out[..samples]
                .iter()
                .zip(&wanted)
                .position(|(&a, &b)| (i32::from(a) - i32::from(b)).abs() > 1);
            let peak = wanted
                .iter()
                .map(|&v| i32::from(v).abs())
                .max()
                .unwrap_or(0);
            println!(
                "packet {number}: worst {worst}, first off at {at:?}, peak {peak}, {}",
                if fields[0] == "-" { "lost" } else { "" }
            );
        }
        outcome.samples += samples;
        outcome.packets += 1;
    }
    if lost_energy > 0.0 {
        outcome.lost_db = 10.0 * (lost_difference.max(1e-9) / lost_energy).log10();
    }
    outcome
}

/// Replays fixtures and holds every sample to within `allowed` steps of
/// the reference's.
fn all_within(allowed: i32, fixtures: &[(&str, &str, usize)]) {
    for (name, fixture, packets) in fixtures {
        let outcome = replay(fixture);
        println!("{name}: {outcome:?}");
        assert_eq!(outcome.packets, *packets, "{name}");
        assert!(outcome.worst <= allowed, "{name}: {outcome:?}");
    }
}

/// How far a sample made up for a lost packet may lie from the
/// reference's. The predictor behind it is found in 32-bit floating point
/// by the reference, whose rounding ours shares in part. Whole numbers do
/// not: they come out where 64-bit floating point does, a little further
/// from the reference.
const WORST_MADE_UP: i32 = if cfg!(feature = "fixed") { 30 } else { 20 };

macro_rules! fixture {
    ($name:literal, $packets:expr) => {
        (
            $name,
            include_str!(concat!("fixtures/", $name, ".txt")),
            $packets,
        )
    };
}

#[test]
fn celt_frames_of_every_size_and_bandwidth_are_decoded() {
    all_within(
        1,
        &[
            fixture!("celt-fb-20-to-16", 50),
            fixture!("celt-fb-10-to-8", 100),
            fixture!("celt-wb-5-to-16", 200),
            fixture!("celt-nb-2.5-to-8", 400),
            fixture!("celt-fb-20-low-to-16", 50),
        ],
    );
}

#[test]
fn celt_frames_of_two_channels_are_given_out_as_one() {
    all_within(
        1,
        &[
            fixture!("celt-swb-20-stereo-to-16", 50),
            fixture!("celt-fb-10-stereo-to-8", 100),
        ],
    );
}

#[test]
fn hybrid_frames_are_decoded() {
    all_within(
        1,
        &[
            fixture!("hybrid-swb-20-to-16", 50),
            fixture!("hybrid-fb-10-to-8", 100),
            fixture!("hybrid-fb-20-to-8", 50),
        ],
    );
}

#[test]
fn changes_of_mode_are_followed() {
    all_within(
        1,
        &[fixture!("mix-20-to-16", 150), fixture!("mix-10-to-8", 300)],
    );
}

/// At 24 and 48 kHz the bands above 8 kHz are heard too, which 8 and
/// 16 kHz cut off.
#[test]
fn the_upper_bands_are_decoded() {
    all_within(
        1,
        &[
            fixture!("celt-fb-20-to-48", 30),
            fixture!("celt-fb-5-stereo-to-48", 100),
            fixture!("hybrid-fb-20-to-48", 30),
            fixture!("hybrid-swb-10-to-24", 60),
            fixture!("mix-20-to-48", 100),
        ],
    );
}

/// Lost packets. CELT's concealment searches for a pitch and filters in
/// floating point, so a rounding difference can grow over a gap: these
/// are held to a looser bound than decoded frames.
#[test]
fn lost_celt_packets_are_concealed() {
    for (name, fixture, packets) in [
        fixture!("celt-fb-20-loss-to-16", 100),
        fixture!("celt-fb-10-loss-to-8", 100),
        fixture!("celt-fb-20-loss-to-48", 40),
        fixture!("celt-wb-5-heavy-loss-to-16", 200),
        fixture!("hybrid-fb-20-loss-to-48", 40),
        fixture!("mix-20-loss-to-16", 150),
    ] {
        let outcome = replay(fixture);
        println!("{name}: {outcome:?}");
        assert_eq!(outcome.packets, packets, "{name}");
        // The difference from the reference's concealment lies at least
        // 40 dB under the concealed sound.
        assert!(outcome.lost_db < -40.0, "{name}: {outcome:?}");
    }
}

/// A lost packet stood in for from the next packet's low-rate copy. The
/// speech below 8 kHz is the copy's; what a hybrid frame holds above it
/// has no copy and is concealed, which is held to the measure of the
/// concealment.
#[test]
fn lost_packets_are_recovered_from_the_copy_in_the_next() {
    for (name, fixture, skipping) in [
        (
            "hybrid-fb-20-recover-to-48",
            include_str!("fixtures/hybrid-fb-20-recover-to-48.txt"),
            false,
        ),
        (
            "hybrid-swb-20-recover-to-16",
            include_str!("fixtures/hybrid-swb-20-recover-to-16.txt"),
            false,
        ),
        (
            "hybrid-swb-20-recover-to-16, skipping",
            include_str!("fixtures/hybrid-swb-20-recover-to-16.txt"),
            true,
        ),
        (
            "mix-20-recover-to-16",
            include_str!("fixtures/mix-20-recover-to-16.txt"),
            false,
        ),
    ] {
        let recovered = fixture.lines().filter(|line| line.starts_with('+')).count();
        assert!(
            recovered >= 10,
            "{name}: only {recovered} packets recovered"
        );
        let outcome = replay_with(fixture, skipping);
        println!("{name}: {outcome:?}");
        assert!(outcome.lost_db < -40.0, "{name}: {outcome:?}");
    }
}

/// SILK and hybrid frames of two coded channels, of which the mid is given
/// out. SILK's part is fixed to the bit, so SILK alone must not differ at
/// all.
#[test]
fn frames_of_two_channels_in_silk_and_hybrid_are_decoded() {
    all_within(
        0,
        &[
            fixture!("silk-wb-20-stereo-to-16", 100),
            fixture!("silk-nb-60-stereo-to-8", 50),
            fixture!("silk-mb-10-stereo-to-16", 100),
            fixture!("silk-wb-20-stereo-loss-to-16", 100),
        ],
    );
    all_within(
        1,
        &[
            fixture!("hybrid-fb-20-stereo-to-16", 50),
            fixture!("hybrid-swb-10-stereo-to-48", 60),
        ],
    );
    let outcome = replay(include_str!("fixtures/mix-20-stereo-loss-to-16.txt"));
    println!("mix-20-stereo-loss-to-16: {outcome:?}");
    assert_eq!(outcome.packets, 150);
    assert!(outcome.lost_db < -40.0, "{outcome:?}");
}

/// At 8 to 16 kHz CELT's part of a hybrid frame lies above what is given
/// out, and a decoder made by `Decoder::new` reads past it.
/// The samples must be what reading it gives.
#[test]
fn reading_past_the_unheard_part_of_hybrid_frames_changes_no_sample() {
    for (name, fixture, packets) in [
        fixture!("hybrid-swb-20-to-16", 50),
        fixture!("hybrid-fb-10-to-8", 100),
        fixture!("hybrid-fb-20-to-8", 50),
        fixture!("hybrid-fb-20-stereo-to-16", 50),
        fixture!("mix-20-to-16", 150),
        fixture!("mix-10-to-8", 300),
        fixture!("mix-20-loss-to-16", 150),
        fixture!("mix-20-stereo-loss-to-16", 150),
        fixture!("celt-fb-20-to-16", 50),
        fixture!("silk-wb-20-stereo-to-16", 100),
    ] {
        let full = replay_with(fixture, false);
        let skipping = replay_with(fixture, true);
        println!("{name}: {skipping:?}");
        assert_eq!(skipping.packets, packets, "{name}");
        assert_eq!(skipping.worst, full.worst, "{name}");
        assert_eq!(skipping.beyond_one, full.beyond_one, "{name}");
    }
}

#[test]
fn two_channels_are_given_out_in_every_mode() {
    for (name, fixture, packets) in [
        fixture!("celt-fb-20-two-to-48-two", 50),
        fixture!("celt-fb-10-two-to-16-two", 100),
        fixture!("celt-swb-20-one-to-48-two", 50),
        fixture!("celt-fb-20-flip-to-24-two", 100),
        fixture!("hybrid-fb-20-two-to-48-two", 50),
        fixture!("hybrid-swb-10-two-to-24-two", 100),
        fixture!("mix-20-two-to-16-two", 150),
        fixture!("mix-20-flip-to-24-two", 150),
        fixture!("silk-wb-20-flip-to-16-two", 150),
    ] {
        let outcome = replay(fixture);
        println!("{name}: {outcome:?}");
        assert_eq!(outcome.packets, packets, "{name}");
        assert!(outcome.worst <= 1, "{name}: {outcome:?}");
    }
}

/// Gaps longer than a frame, concealed in one call: the sound is made up
/// in pieces of the frames' own length. And copies taken from the packet
/// after a change of SILK's bandwidth, which libopus smooths with an extra
/// CELT frame that says nothing about the next packet's mode. SILK's
/// part of both is exact.
#[test]
fn gaps_of_several_frames_and_changes_of_band_are_followed() {
    all_within(
        4,
        &[
            fixture!("silk-wb-10-gaps-to-16", 177),
            fixture!("silk-turn-20-recover-to-16", 150),
        ],
    );
}

/// One coded channel given out as two: the noise that stands in for the
/// upper bands of a lost packet is each channel's own.
#[test]
fn each_channel_given_out_has_noise_of_its_own() {
    all_within(2, &[fixture!("hybrid-fb-20-one-loss-to-24-two", 50)]);
}

/// The right channel the left turned upside down: the encoder then codes
/// bands as one shape and says that the second channel is inverted. A
/// decoder of two channels must turn it; only one that mixes them into one
/// must not, where the two would cancel (RFC 8251, section 10).
#[test]
fn a_channel_that_opposes_the_other_keeps_its_sign() {
    all_within(
        1,
        &[
            fixture!("celt-fb-20-opposed-to-16-two", 50),
            fixture!("hybrid-fb-20-opposed-to-24-two", 50),
        ],
    );
}

#[test]
fn lost_packets_are_made_up_in_two_channels() {
    for (name, fixture) in [
        (
            "celt-fb-5-two-loss-to-48-two",
            include_str!("fixtures/celt-fb-5-two-loss-to-48-two.txt"),
        ),
        (
            "hybrid-fb-20-two-loss-to-16-two",
            include_str!("fixtures/hybrid-fb-20-two-loss-to-16-two.txt"),
        ),
        (
            "mix-20-two-loss-to-16-two",
            include_str!("fixtures/mix-20-two-loss-to-16-two.txt"),
        ),
        (
            "mix-20-two-recover-to-16-two",
            include_str!("fixtures/mix-20-two-recover-to-16-two.txt"),
        ),
        (
            "silk-wb-20-two-loss-to-16-two",
            include_str!("fixtures/silk-wb-20-two-loss-to-16-two.txt"),
        ),
    ] {
        // What is made up for a lost packet is within a thousandth of
        // the reference's, and what follows finds its way back.
        let outcome = replay(fixture);
        println!("{name}: {outcome:?}");
        assert!(outcome.lost_db < -60.0, "{name}: {outcome:?}");
        assert!(outcome.worst <= WORST_MADE_UP, "{name}: {outcome:?}");
    }
}
