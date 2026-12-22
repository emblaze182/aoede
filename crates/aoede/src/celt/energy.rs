//! The energy of each band (RFC 6716, section 4.3.2): a coarse value in
//! steps of 6 dB, predicted from the band below and from the frame before,
//! then finer bits as the allocation gives them, then whatever bits the
//! frame has left.
//!
//! Energies are base-2 logs, less each band's mean.

use super::tables as t;
use super::BANDS;
use crate::num::{bound, energy, fine_step, last_step, mul, steps, weight, Energy, Weight, ZERO};
use crate::range::RangeDecoder;

/// How much of the last frame's energy predicts this frame's, and how
/// much of a band's step carries to the band above, by frame size.
const FROM_LAST: [Weight; 4] = [
    weight(29_440.0 / 32_768.0),
    weight(26_112.0 / 32_768.0),
    weight(21_248.0 / 32_768.0),
    weight(16_384.0 / 32_768.0),
];
const FROM_BELOW: [Weight; 4] = [
    weight(30_147.0 / 32_768.0),
    weight(22_282.0 / 32_768.0),
    weight(12_124.0 / 32_768.0),
    weight(6_554.0 / 32_768.0),
];
const FROM_BELOW_INTRA: Weight = weight(4_915.0 / 32_768.0);
/// The most fine bits a band's energy gets.
pub(crate) const MAX_FINE_BITS: i32 = 8;

/// A step with a two-sided, geometrically falling chance: `zero` is the
/// chance of 0 and `decay` the fall from step to step, both of 2^15.
fn laplace(range: &mut RangeDecoder<'_>, zero: u32, decay: u32) -> i32 {
    let mut value = 0i32;
    let point = range.decode_bin(15);
    let mut low = 0u32;
    let mut size = zero;
    if point >= size {
        value += 1;
        low = size;
        size = (((32_768 - 32 - zero) * (16_384 - decay)) >> 15) + 1;
        // The falling part.
        while size > 1 && point >= low + 2 * size {
            size *= 2;
            low += size;
            size = (((size - 2) * decay) >> 15) + 1;
            value += 1;
        }
        // Beyond it every step has the least chance there is.
        if size <= 1 {
            let more = (point - low) >> 1;
            value += more as i32;
            low += 2 * more;
        }
        if point < low + size {
            value = -value;
        } else {
            low += size;
        }
    }
    range.update(low, (low + size).min(32_768), 32_768);
    value
}

/// The coarse energies of bands `start..end`, into `energies`, which holds
/// the last frame's on entry: 21 for the first channel, then 21 for the
/// second.
pub(crate) fn coarse(
    range: &mut RangeDecoder<'_>,
    start: usize,
    end: usize,
    energies: &mut [Energy; 2 * BANDS],
    intra: bool,
    channels: usize,
    lm: usize,
) {
    let model = &t::ENERGY_MODEL[(2 * lm + usize::from(intra)) * 42..][..42];
    let (from_last, from_below) = if intra {
        (ZERO, FROM_BELOW_INTRA)
    } else {
        (FROM_LAST[lm], FROM_BELOW[lm])
    };
    let budget = 8 * range.len() as i32;
    let mut carried = [ZERO; 2];
    for band in start..end {
        for channel in 0..channels {
            let left = budget - range.tell() as i32;
            let step = if left >= 15 {
                let at = 2 * band.min(20);
                laplace(
                    range,
                    u32::from(model[at]) << 7,
                    u32::from(model[at + 1]) << 6,
                )
            } else if left >= 2 {
                let code = range.decode_icdf(&[2, 1, 0], 2) as i32;
                (code >> 1) ^ -(code & 1)
            } else if left >= 1 {
                -i32::from(range.decode_bit_logp(1))
            } else {
                -1
            };
            let step = steps(step);
            let value = &mut energies[band + channel * BANDS];
            let last = mul((*value).max(const { energy(-9.0) }), from_last);
            *value = bound(bound(last + carried[channel]) + step);
            carried[channel] = bound(bound(carried[channel] + step) - mul(step, from_below));
        }
    }
}

/// The fine bits the allocation gave each band.
pub(crate) fn fine(
    range: &mut RangeDecoder<'_>,
    start: usize,
    end: usize,
    energies: &mut [Energy; 2 * BANDS],
    bits: &[i32; BANDS],
    channels: usize,
) {
    for band in start..end {
        if bits[band] <= 0 {
            continue;
        }
        for channel in 0..channels {
            let code = range.decode_bits(bits[band] as u32);
            let value = &mut energies[band + channel * BANDS];
            *value = bound(*value + fine_step(code, bits[band]));
        }
    }
}

/// One more bit for each band that the frame still has room for, the
/// bands whose fine bits were rounded down first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalise(
    range: &mut RangeDecoder<'_>,
    start: usize,
    end: usize,
    energies: &mut [Energy; 2 * BANDS],
    bits: &[i32; BANDS],
    priority: &[bool; BANDS],
    mut left: i32,
    channels: usize,
) {
    for first in [false, true] {
        for band in start..end {
            if left < channels as i32 {
                break;
            }
            if bits[band] >= MAX_FINE_BITS || priority[band] != first {
                continue;
            }
            for channel in 0..channels {
                let code = range.decode_bits(1);
                let value = &mut energies[band + channel * BANDS];
                *value = bound(*value + last_step(code, bits[band]));
                left -= 1;
            }
        }
    }
}
