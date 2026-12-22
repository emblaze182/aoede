//! Encodes and decodes speech-like sound of its own making, frame by
//! frame, for `./run arm` to count what each frame costs. Around each frame
//! it asks the system for its parent's id, a call that does nothing here:
//! the counter takes it for a mark.
//!
//!   frames HERTZ BITRATE FRAMES

use aoede::silk::{Output, Rate};
use aoede::{Decoder, Encoder};
use std::f64::consts::PI;

fn mark() {
    std::hint::black_box(std::os::unix::process::parent_id());
}

/// Pulses at a gliding pitch through two resonances, hiss, and short
/// pauses, in turn.
fn sound(hertz: usize, samples: usize) -> Vec<i16> {
    let mut seed = 9u32;
    let mut phase = 0f64;
    let mut poles = [[0f64; 2]; 2];
    (0..samples)
        .map(|at| {
            let time = at as f64 / hertz as f64;
            let kind = (time * 4.0) as u32 % 8;
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let hiss = f64::from(seed >> 16) / 65_536.0 - 0.5;
            phase += (120.0 + 40.0 * (2.0 * PI * 0.7 * time).sin()) / hertz as f64;
            let mut x = match kind {
                3 => 0.3 * hiss,
                7 => 0.0,
                _ => 0.01 * hiss,
            };
            if phase >= 1.0 {
                phase -= 1.0;
                if kind != 3 && kind != 7 {
                    x += 1.0;
                }
            }
            let mut y = 0.0;
            for (pole, hz) in poles
                .iter_mut()
                .zip([500.0 + 200.0 * (time * 3.0).sin(), 1_700.0])
            {
                let r = (-PI * 90.0 / hertz as f64).exp();
                let c = 2.0 * r * (2.0 * PI * hz / hertz as f64).cos();
                let out = x + c * pole[0] - r * r * pole[1];
                *pole = [out, pole[0]];
                y += out;
            }
            (y * 4_000.0 + 20.0 * hiss).clamp(-32_768.0, 32_767.0) as i16
        })
        .collect()
}

fn main() {
    let number = |at: usize| -> usize {
        let argument = std::env::args().nth(at);
        argument
            .and_then(|text| text.parse().ok())
            .expect("HERTZ BITRATE FRAMES")
    };
    let (hertz, bitrate, frames) = (number(1), number(2), number(3));
    let (rate, output) = match hertz {
        8_000 => (Rate::Hz8000, Output::Hz8000),
        _ => (Rate::Hz16000, Output::Hz16000),
    };
    let frame = rate.hertz() / 50;
    let sound = sound(rate.hertz(), frames * frame);
    let mut encoder = Encoder::new(rate, bitrate as u32);
    let mut decoder = Decoder::new(output);
    let mut packets = Vec::with_capacity(frames);
    for pcm in sound.chunks_exact(frame) {
        let mut bytes = [0u8; 1_276];
        mark();
        let length = encoder.encode(pcm, &mut bytes);
        mark();
        packets.push(bytes[..length].to_vec());
    }
    let mut heard = [0i16; 320];
    for packet in &packets {
        mark();
        decoder.decode(packet, &mut heard).expect("our own packet");
        mark();
    }
    let bytes: usize = packets.iter().map(Vec::len).sum();
    println!("{hertz} Hz, {} bit/s", bytes * 400 / frames);
}
