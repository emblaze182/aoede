//! The Opus encoder through the Opus decoder: packets of every length it
//! makes, at 8 and 16 kHz.

use aoede::silk::{self, Output, Rate};
use aoede::{Decoder, EncodeError, Encoder};

/// A tone that glides, with a little noise in it.
fn signal(hertz: usize, samples: usize) -> Vec<i16> {
    let mut seed = 5u32;
    let mut turn = 0f64;
    (0..samples)
        .map(|at| {
            let time = at as f64 / hertz as f64;
            turn += 2.0 * core::f64::consts::PI * (200.0 + 150.0 * time) / hertz as f64;
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (6_000.0 * turn.sin()) as i16 + ((seed >> 16) as i16 >> 8)
        })
        .collect()
}

#[test]
fn packets_of_every_length_are_decoded_whole() {
    for (rate, output) in [
        (silk::Rate::Hz8000, Output::Hz8000),
        (silk::Rate::Hz16000, Output::Hz16000),
    ] {
        let hertz = rate.hertz();
        let pcm = signal(hertz, 3 * hertz);
        for milliseconds in [10, 20, 40, 60] {
            let mut encoder = aoede::Encoder::new(rate, 20_000);
            let mut decoder = aoede::Decoder::new(output);
            let samples = hertz / 1000 * milliseconds;
            let (mut power, mut noise) = (0f64, 0f64);
            let mut before = vec![0i16; samples];
            for frame in pcm.chunks_exact(samples) {
                let mut packet = [0u8; 1_276];
                let length = encoder.encode(frame, &mut packet);
                assert!(length > 1);
                let mut out = [0i16; 960];
                assert_eq!(decoder.decode(&packet[..length], &mut out), Ok(samples));
                assert_eq!(decoder.final_range(), encoder.final_range());
                // The decoder is some samples behind: against the input
                // of this packet and the one before, at the best delay.
                let joined: Vec<i16> = before.iter().chain(frame).copied().collect();
                let error = (0..=20)
                    .map(|delay| {
                        out[..samples]
                            .iter()
                            .zip(&joined[samples - delay..])
                            .map(|(&got, &wanted)| (f64::from(got) - f64::from(wanted)).powi(2))
                            .sum::<f64>()
                    })
                    .fold(f64::MAX, f64::min);
                noise += error;
                power += frame.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>();
                before.copy_from_slice(frame);
            }
            let ratio = 10.0 * (power / noise).log10();
            assert!(ratio > 10.0, "{hertz} Hz, {milliseconds} ms: {ratio:.1} dB");
        }
    }
}

#[test]
fn audio_of_another_length_makes_no_packet() {
    let mut encoder = aoede::Encoder::new(silk::Rate::Hz8000, 16_000);
    let mut packet = [0u8; 1_276];
    for samples in [0, 79, 120, 240, 400, 560] {
        assert_eq!(encoder.encode(&vec![0; samples], &mut packet), 0);
    }
}

#[test]
fn frames_of_20_ms_are_packed_into_one_packet() {
    // 20 to 120 ms in one packet.
    for (rate, output) in [
        (silk::Rate::Hz8000, Output::Hz8000),
        (silk::Rate::Hz16000, Output::Hz16000),
    ] {
        let hertz = rate.hertz();
        let frame = hertz / 50;
        let pcm = signal(hertz, 3 * hertz);
        for frames in 1..=6 {
            let mut encoder = aoede::Encoder::new(rate, 20_000);
            assert_eq!(encoder.frame_samples(), frame);
            let mut decoder = aoede::Decoder::new(output);
            assert_eq!(decoder.output(), output);
            let samples = frames * frame;
            for pcm in pcm.chunks_exact(samples) {
                let mut packet = [0u8; 1_500];
                let length = encoder.encode_packet(pcm, &mut packet).unwrap();
                let mut out = [0i16; 1_920];
                assert_eq!(decoder.decode(&packet[..length], &mut out), Ok(samples));
            }
            // Seven frames are too many for a packet, and a part of a
            // frame is none.
            let mut packet = [0u8; 1_500];
            assert_eq!(
                encoder.encode_packet(&pcm[..7 * frame], &mut packet),
                Err(EncodeError::BadFrame)
            );
            assert_eq!(
                encoder.encode_packet(&pcm[..frame + 1], &mut packet),
                Err(EncodeError::BadFrame)
            );
            // Too little room is never overrun, and none at all is said.
            for room in 0..40 {
                let made = encoder.encode_packet(&pcm[..samples], &mut packet[..room]);
                assert!(made.is_ok_and(|length| length <= room) || made.is_err());
                assert!(room >= 2 || made.is_err());
            }
        }
    }
}

#[test]
fn a_pause_left_unsent_is_no_packet_whatever_its_length() {
    for frames in [1usize, 4, 5] {
        let mut encoder = aoede::Encoder::new(silk::Rate::Hz8000, 16_000);
        encoder.leave_pauses_unsent(true);
        let mut decoder = aoede::Decoder::new(Output::Hz8000);
        let samples = frames * 160;
        let speech = signal(8_000, 10 * samples);
        let mut unsent = 0;
        // Speech, then two seconds of silence, then speech.
        let silence = vec![0i16; 16_000 / samples * samples];
        for pcm in speech
            .chunks_exact(samples)
            .chain(silence.chunks_exact(samples))
            .chain(speech.chunks_exact(samples))
        {
            let mut packet = [0u8; 1_500];
            let length = encoder.encode_packet(pcm, &mut packet).unwrap();
            let mut out = [0i16; 1_920];
            if length == 0 {
                unsent += 1;
                assert_eq!(decoder.conceal(&mut out[..samples]), samples);
            } else {
                assert_eq!(decoder.decode(&packet[..length], &mut out), Ok(samples));
            }
        }
        assert!(
            unsent * frames >= 60,
            "{frames} frames a packet: {unsent} unsent"
        );
    }
}

/// Whether a packet of one SILK frame carries a low-rate copy: the second
/// bit of the frame, after the bit for voice.
fn carries_a_copy(packet: &[u8]) -> bool {
    let mut range = aoede::RangeDecoder::new(&packet[1..]);
    range.decode_bit_logp(1);
    range.decode_bit_logp(1)
}

/// Copies are sent while the far side reports loss, where it can use
/// them, and not otherwise: they take bits from the frame itself.
#[test]
fn copies_follow_the_loss_the_far_side_reports() {
    let pcm = signal(8_000, 8 * 8_000);
    let copies_in = |allowed: bool, reports: &[(usize, u8)]| -> Vec<bool> {
        let mut encoder = aoede::Encoder::new(silk::Rate::Hz8000, 16_000);
        encoder.copies_on_loss(allowed);
        pcm.chunks_exact(160)
            .enumerate()
            .map(|(number, frame)| {
                if let Some(&(_, loss)) = reports.iter().find(|(at, _)| *at == number) {
                    encoder.expect_loss(loss);
                }
                let mut packet = [0u8; 1_276];
                let length = encoder.encode_packet(frame, &mut packet).unwrap();
                carries_a_copy(&packet[..length])
            })
            .collect()
    };
    // No loss reported: none. 10 % reported at frame 100: copies from the
    // packet after; 2 % at 200 keeps them; none at 300 ends them.
    let reports = [(100, 26), (200, 5), (300, 0)];
    let with = copies_in(true, &reports);
    assert!(with[..101].iter().all(|&copy| !copy));
    assert!(with[102..300].iter().filter(|&&copy| copy).count() > 150);
    assert!(with[301..].iter().all(|&copy| !copy));
    // A far side that cannot use copies gets none, whatever it loses.
    assert!(copies_in(false, &reports).iter().all(|&copy| !copy));
}

/// A buffer too small for a packet, however coarsely it is coded: the
/// packet is refused, and never given out cut off. The next one is made as
/// if that one had been lost.
#[test]
fn a_packet_that_does_not_fit_is_refused_and_not_cut_off() {
    let mut seed = 5u32;
    let noise: Vec<i16> = (0..960)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as i16 >> 4
        })
        .collect();
    let (mut refused, mut made) = (0, 0);
    for room in (2..400).step_by(7) {
        let mut encoder = Encoder::new(Rate::Hz8000, 16_000);
        let mut decoder = Decoder::at(Output::Hz8000);
        for _ in 0..4 {
            let mut bytes = [0u8; 400];
            let mut heard = [0i16; 960];
            match encoder.encode_packet(&noise[..480], &mut bytes[..room]) {
                Ok(length) => {
                    made += 1;
                    decoder.decode(&bytes[..length], &mut heard).unwrap();
                    assert_eq!(decoder.final_range(), encoder.final_range(), "{room} bytes");
                }
                Err(EncodeError::OutputTooSmall) => {
                    refused += 1;
                    decoder.conceal(&mut heard[..480]);
                }
                Err(other) => panic!("{other:?}"),
            }
        }
    }
    assert!(
        refused >= 10 && made >= 100,
        "{refused} refused, {made} made"
    );
}
