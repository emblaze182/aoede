//! The Opus decoder on any bytes: a run of packets, each behind its
//! length in two bytes, a length of zero standing for a lost packet. A
//! packet after a lost one is first asked for its low-rate copy, for
//! 20 ms or 60. The decoder must take whatever comes, at both rates of
//! the linear audio and, as two channels, at 16 and 48 kHz, and never
//! write more than it says.
#![no_main]

use aoede_audio::{Decode, Rate};
use libfuzzer_sys::fuzz_target;
use aoede::silk::Output;

/// Runs the packets in `data` through `decoder`, whose 20 ms are `frame`
/// samples, of all its channels.
fn run(decoder: &mut aoede::Decoder, frame: usize, data: &[u8]) {
    // 120 ms of two channels at 48 kHz.
    let mut out = [0i16; 11_520];
    let mut rest = data;
    let (mut lost, mut waiting) = (0u32, false);
    while let [high, low, tail @ ..] = rest {
        let length = (usize::from(*high) << 8 | usize::from(*low)).min(tail.len());
        let (packet, tail) = tail.split_at(length);
        rest = tail;
        if packet.is_empty() {
            lost += 1;
            if lost & 1 == 1 {
                // Left for the next packet to stand in for.
                waiting = true;
                continue;
            }
            assert_eq!(decoder.conceal(&mut out[..frame]), frame);
            continue;
        }
        if waiting {
            waiting = false;
            let gap = frame * if packet[0] & 1 == 1 { 3 } else { 1 };
            assert_eq!(decoder.recover(packet, &mut out[..gap]), gap);
        }
        if let Ok(samples) = decoder.decode(packet, &mut out) {
            assert!(samples <= out.len());
        }
    }
}

fuzz_target!(|data: &[u8]| {
    for rate in [Rate::Hz8000, Rate::Hz16000] {
        run(&mut aoede::Decoder::new(rate), rate.frame(), data);
    }
    for (output, frame) in [(Output::Hz16000, 640), (Output::Hz48000, 1_920)] {
        run(&mut aoede::Decoder::two_channels(output), frame, data);
    }
});
