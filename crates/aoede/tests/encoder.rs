//! The Opus encoder through the Opus decoder: packets of every length it
//! makes, at both rates of the linear audio.

use aoede::silk;
use aoede_audio::{Decode, Encode, EncodeError};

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
    for (rate, linear) in [
        (silk::Rate::Hz8000, aoede_audio::Rate::Hz8000),
        (silk::Rate::Hz16000, aoede_audio::Rate::Hz16000),
    ] {
        let hertz = rate.hertz();
        let pcm = signal(hertz, 3 * hertz);
        for milliseconds in [10, 20, 40, 60] {
            let mut encoder = aoede::Encoder::new(rate, 20_000);
            let mut decoder = aoede::Decoder::new(linear);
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
fn frames_of_one_packet_are_packed_as_the_linear_audio_asks() {
    // 20 to 120 ms in one packet, behind the linear audio's `Encode`.
    for (rate, linear) in [
        (silk::Rate::Hz8000, aoede_audio::Rate::Hz8000),
        (silk::Rate::Hz16000, aoede_audio::Rate::Hz16000),
    ] {
        let hertz = rate.hertz();
        let pcm = signal(hertz, 3 * hertz);
        for frames in 1..=6 {
            let mut encoder = aoede::Encoder::for_linear(linear, 20_000);
            assert_eq!(Encode::rate(&encoder), linear);
            let mut decoder = aoede::Decoder::new(linear);
            let samples = frames * linear.frame();
            for pcm in pcm.chunks_exact(samples) {
                let mut packet = [0u8; 1_500];
                let length = encoder.encode_frames(pcm, &mut packet).unwrap();
                let mut out = [0i16; 1_920];
                assert_eq!(decoder.decode(&packet[..length], &mut out), Ok(samples));
            }
            // Seven frames are too many for a packet, and a part of a
            // frame is none.
            let mut packet = [0u8; 1_500];
            assert_eq!(
                encoder.encode_frames(&pcm[..7 * linear.frame()], &mut packet),
                Err(EncodeError::BadFrame)
            );
            assert_eq!(
                encoder.encode_frames(&pcm[..linear.frame() + 1], &mut packet),
                Err(EncodeError::BadFrame)
            );
            // Too little room is never overrun, and none at all is said.
            for room in 0..40 {
                let made = encoder.encode_frames(&pcm[..samples], &mut packet[..room]);
                assert!(made.is_ok_and(|length| length <= room) || made.is_err());
                assert!(room >= 2 || made.is_err());
            }
        }
    }
}

#[test]
fn a_pause_left_unsent_is_no_packet_whatever_its_length() {
    for frames in [1usize, 4, 5] {
        let mut encoder = aoede::Encoder::for_linear(aoede_audio::Rate::Hz8000, 16_000);
        encoder.leave_pauses_unsent(true);
        let mut decoder = aoede::Decoder::new(aoede_audio::Rate::Hz8000);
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
            let length = encoder.encode_frames(pcm, &mut packet).unwrap();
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
        let mut encoder = aoede::Encoder::for_linear(aoede_audio::Rate::Hz8000, 16_000);
        encoder.copies_on_loss(allowed);
        pcm.chunks_exact(160)
            .enumerate()
            .map(|(number, frame)| {
                if let Some(&(_, loss)) = reports.iter().find(|(at, _)| *at == number) {
                    encoder.expect_loss(loss);
                }
                let mut packet = [0u8; 1_276];
                let length = encoder.encode_frames(frame, &mut packet).unwrap();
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
