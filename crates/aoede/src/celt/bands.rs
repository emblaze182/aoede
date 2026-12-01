//! The shape of each band (RFC 6716, section 4.3.4): a vector of unit
//! length, which the band's energy later scales.
//!
//! - A band with enough bits is split in two halves, in time or in
//!   frequency, with an angle that says how the energy divides between
//!   them, and so on down; a part with few bits is a vector of pulses.
//! - A band, or part of one, that got no bits is filled from the decoded
//!   bands below it, or with noise, so that it is never silent.
//! - Two channels are coded as mid and side with an angle between them, as
//!   left and right, or from some band up as one shape for both.
//!
//! How the bits go is fixed by the format in integers, so the range
//! decoder ends each frame exactly as the encoder's did. The vectors
//! themselves are floating point.

use super::pvq;
use super::rate::BITRES;
use super::tables as t;
use super::BANDS;
use crate::range::RangeDecoder;

/// How much a band's pulses are spread over its samples.
pub(crate) const SPREAD_NONE: usize = 0;
pub(crate) const SPREAD_NORMAL: usize = 2;
pub(crate) const SPREAD_AGGRESSIVE: usize = 3;

const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;
/// The widest band: 22 bins of a 2.5 ms frame, in a 20 ms frame.
const MAX_BAND: usize = pvq::MAX_SIZE;
/// Room for the bands below the last one, which later bands fold from.
const NORM: usize = 8 * 78;

/// The generator behind noise filling.
pub(crate) fn lcg(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

fn frac_mul16(a: i32, b: i32) -> i32 {
    (16_384 + i32::from(a as i16) * i32::from(b as i16)) >> 15
}

/// A cosine in integers, the same on every machine: it decides how bits
/// are shared, so it must be.
fn bitexact_cos(x: i32) -> i32 {
    let x2 = (4096 + x * x) >> 13;
    let x2 = (32_767 - x2) + frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2)));
    1 + x2
}

/// The base-2 log of a tangent, from its sine and cosine, in integers.
fn bitexact_log2tan(sine: i32, cosine: i32) -> i32 {
    let log_cosine = 32 - (cosine as u32).leading_zeros() as i32;
    let log_sine = 32 - (sine as u32).leading_zeros() as i32;
    let cosine = cosine << (15 - log_cosine);
    let sine = sine << (15 - log_sine);
    (log_sine - log_cosine) * (1 << 11) + frac_mul16(sine, frac_mul16(sine, -2597) + 7932)
        - frac_mul16(cosine, frac_mul16(cosine, -2597) + 7932)
}

fn isqrt(value: u32) -> u32 {
    let mut root = (f64::from(value)).sqrt() as u32;
    while u64::from(root) * u64::from(root) > u64::from(value) {
        root -= 1;
    }
    while u64::from(root + 1) * u64::from(root + 1) <= u64::from(value) {
        root += 1;
    }
    root
}

/// A band's row of pulse costs for a frame size (`lm + 1`, from 0).
fn costs(lm_plus_one: usize, band: usize) -> &'static [u8] {
    let at = t::CACHE_INDEX[(lm_plus_one * BANDS + band).min(t::CACHE_INDEX.len() - 1)];
    match usize::try_from(at) {
        Ok(at) => &t::CACHE_BITS[at..],
        Err(_) => &[0],
    }
}

/// The count of pulses a code stands for: all counts up to 8, then ever
/// coarser.
fn pulses_of(code: usize) -> usize {
    if code < 8 {
        code
    } else {
        (8 + (code & 7)) << ((code >> 3) - 1)
    }
}

/// The code whose cost is nearest to `bits`.
fn bits_to_code(costs: &[u8], bits: i32) -> usize {
    let bits = bits - 1;
    let cost = |code: usize| i32::from(costs.get(code).copied().unwrap_or(255));
    let (mut low, mut high) = (0usize, usize::from(costs[0]));
    for _ in 0..6 {
        let middle = (low + high + 1) >> 1;
        if cost(middle) >= bits {
            high = middle;
        } else {
            low = middle;
        }
    }
    let below = if low == 0 { -1 } else { cost(low) };
    if bits - below <= cost(high) - bits {
        low
    } else {
        high
    }
}

fn code_to_bits(costs: &[u8], code: usize) -> i32 {
    if code == 0 {
        0
    } else {
        i32::from(costs.get(code).copied().unwrap_or(255)) + 1
    }
}

struct Context<'a, 'b> {
    range: &'a mut RangeDecoder<'b>,
    band: usize,
    intensity: usize,
    spread: usize,
    tf_change: i32,
    remaining_bits: i32,
    seed: u32,
    no_inversion: bool,
    /// Working room for a vector's pulses.
    placed: [i32; MAX_BAND],
    /// The band lies above what the output rate keeps: its bits are read
    /// and nothing is made of them.
    unheard: bool,
}

/// How a band, or a pair of channels, divides in two.
struct Split {
    inverted: bool,
    mid: i32,
    side: i32,
    delta: i32,
    theta: i32,
    used: i32,
}

/// The steps the angle is coded in, from the bits there are.
fn angle_steps(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    const EXP2: [i32; 8] = [
        16_384, 17_866, 19_483, 21_247, 23_170, 25_267, 27_554, 30_048,
    ];
    let mut n2 = 2 * n as i32 - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b + n2 * offset) / n2;
    qb = qb.min(b - pulse_cap - (4 << BITRES));
    qb = qb.min(8 << BITRES);
    if qb < (1 << BITRES >> 1) {
        1
    } else {
        let steps = EXP2[(qb & 7) as usize] >> (14 - (qb >> BITRES));
        (steps + 1) >> 1 << 1
    }
}

/// Reads the angle between the two halves of `n` samples each.
#[allow(clippy::too_many_arguments)]
fn split(
    ctx: &mut Context<'_, '_>,
    n: usize,
    b: &mut i32,
    blocks: usize,
    blocks_before: usize,
    lm: i32,
    stereo: bool,
    fill: &mut u32,
) -> Split {
    let pulse_cap = i32::from(t::LOG_N[ctx.band]) + lm * (1 << BITRES);
    let offset = (pulse_cap >> 1)
        - if stereo && n == 2 {
            QTHETA_OFFSET_TWOPHASE
        } else {
            QTHETA_OFFSET
        };
    let mut steps = angle_steps(n, *b, offset, pulse_cap, stereo);
    if stereo && ctx.band >= ctx.intensity {
        steps = 1;
    }
    let before = ctx.range.tell_frac() as i32;
    let mut theta = 0i32;
    let mut inverted = false;
    if steps != 1 {
        let range = &mut *ctx.range;
        if stereo && n > 2 {
            // A step: small angles are three times as likely.
            let half = steps / 2;
            let total = (3 * (half + 1) + half) as u32;
            let point = range.decode(total) as i32;
            let x = if point < (half + 1) * 3 {
                point / 3
            } else {
                half + 1 + (point - (half + 1) * 3)
            };
            let (low, high) = if x <= half {
                (3 * x, 3 * (x + 1))
            } else {
                ((x - 1 - half) + (half + 1) * 3, (x - half) + (half + 1) * 3)
            };
            range.update(low as u32, high as u32, total);
            theta = x;
        } else if blocks_before > 1 || stereo {
            // All angles alike.
            theta = range.decode_uint(steps as u32 + 1) as i32;
        } else {
            // A triangle: the middle is most likely.
            let half = steps >> 1;
            let total = ((half + 1) * (half + 1)) as u32;
            let point = range.decode(total) as i32;
            let (low, size);
            if point < ((half * (half + 1)) >> 1) {
                theta = ((isqrt(8 * point as u32 + 1) - 1) >> 1) as i32;
                size = theta + 1;
                low = (theta * (theta + 1)) >> 1;
            } else {
                theta = (2 * (steps + 1) - isqrt(8 * (total as i32 - point - 1) as u32 + 1) as i32)
                    >> 1;
                size = steps + 1 - theta;
                low = total as i32 - (((steps + 1 - theta) * (steps + 2 - theta)) >> 1);
            }
            range.update(low as u32, (low + size) as u32, total);
        }
        theta = theta * 16_384 / steps;
    } else if stereo {
        // One shape for both channels; a bit may say the second is
        // inverted.
        if *b > 2 << BITRES && ctx.remaining_bits > 2 << BITRES {
            inverted = ctx.range.decode_bit_logp(2);
        }
        // Not when the two channels are to be mixed into one: an inverted
        // channel would cancel the other.
        if ctx.no_inversion {
            inverted = false;
        }
    }
    let used = ctx.range.tell_frac() as i32 - before;
    *b -= used;
    let (mid, side, delta);
    if theta == 0 {
        mid = 32_767;
        side = 0;
        *fill &= (1 << blocks) - 1;
        delta = -16_384;
    } else if theta == 16_384 {
        mid = 0;
        side = 32_767;
        *fill &= ((1 << blocks) - 1) << blocks;
        delta = 16_384;
    } else {
        mid = bitexact_cos(theta);
        side = bitexact_cos(16_384 - theta);
        // The share of bits that leaves the least error.
        delta = frac_mul16((n as i32 - 1) << 7, bitexact_log2tan(side, mid));
    }
    Split {
        inverted,
        mid,
        side,
        delta,
        theta,
        used,
    }
}

/// One rotation pass over neighbours `stride` apart, up and back down.
fn rotate(x: &mut [f32], stride: usize, c: f32, s: f32) {
    let len = x.len();
    if len < stride + 1 {
        return;
    }
    for at in 0..len - stride {
        let (x1, x2) = (x[at], x[at + stride]);
        x[at + stride] = c * x2 + s * x1;
        x[at] = c * x1 - s * x2;
    }
    if len < 2 * stride + 1 {
        return;
    }
    for at in (0..len - 2 * stride).rev() {
        let (x1, x2) = (x[at], x[at + stride]);
        x[at + stride] = c * x2 + s * x1;
        x[at] = c * x1 - s * x2;
    }
}

/// Undoes the encoder's spreading of a band's pulses over its samples,
/// which keeps a few pulses from sounding like a tone.
fn unspread(x: &mut [f32], blocks: usize, pulses: usize, spread: usize) {
    const FACTOR: [usize; 3] = [15, 10, 5];
    let len = x.len();
    if 2 * pulses >= len || spread == SPREAD_NONE {
        return;
    }
    let gain = len as f32 / (len + FACTOR[spread - 1] * pulses) as f32;
    let theta = 0.5 * gain * gain;
    let quarter_turn = 0.5 * core::f32::consts::PI;
    let c = (quarter_turn * theta).cos();
    let s = (quarter_turn * (1.0 - theta)).cos();
    let mut stride2 = 0;
    if len >= 8 * blocks {
        // About the square root of the samples in a block.
        stride2 = 1;
        while (stride2 * stride2 + stride2) * blocks + (blocks >> 2) < len {
            stride2 += 1;
        }
    }
    for block in x.chunks_exact_mut(len / blocks) {
        if stride2 > 0 {
            rotate(block, stride2, s, c);
        }
        rotate(block, 1, c, s);
    }
}

/// Scales a vector to length `gain`.
pub(crate) fn normalise(x: &mut [f32], gain: f32) {
    let energy: f32 = 1e-15 + x.iter().map(|&value| value * value).sum::<f32>();
    let scale = (1.0 / energy.sqrt()) * gain;
    for value in x {
        *value *= scale;
    }
}

/// A vector of `code`'s pulses, read and brought to length `gain`.
/// Returns which of its blocks have a pulse.
fn pulses(ctx: &mut Context<'_, '_>, x: &mut [f32], k: usize, blocks: usize, gain: f32) -> u32 {
    let n = x.len();
    let placed = &mut ctx.placed[..n];
    let energy = pvq::decode(ctx.range, placed, k);
    let scale = (1.0 / energy.sqrt()) * gain;
    for (value, &pulse) in x.iter_mut().zip(placed.iter()) {
        *value = scale * pulse as f32;
    }
    unspread(x, blocks, k, ctx.spread);
    if blocks <= 1 {
        return 1;
    }
    let mut mask = 0;
    for (block, part) in placed.chunks_exact(n / blocks).enumerate() {
        mask |= u32::from(part.iter().any(|&pulse| pulse != 0)) << block;
    }
    mask
}

/// A band of one channel, or a part of it: split further, or read as
/// pulses, or filled in. Returns which blocks are not empty.
#[allow(clippy::too_many_arguments)]
fn partition(
    ctx: &mut Context<'_, '_>,
    x: &mut [f32],
    mut b: i32,
    mut blocks: usize,
    lowband: Option<&[f32]>,
    mut lm: i32,
    gain: f32,
    mut fill: u32,
) -> u32 {
    let n = x.len();
    let row = costs((lm + 1) as usize, ctx.band);
    let most = i32::from(row.get(usize::from(row[0])).copied().unwrap_or(0));
    if lm != -1 && b > most + 12 && n > 2 {
        // Two halves and the angle between them.
        let half = n >> 1;
        let blocks_before = blocks;
        lm -= 1;
        if blocks == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        blocks = (blocks + 1) >> 1;
        let split = split(
            ctx,
            half,
            &mut b,
            blocks,
            blocks_before,
            lm,
            false,
            &mut fill,
        );
        let mid = split.mid as f32 * (1.0 / 32_768.0);
        let side = split.side as f32 * (1.0 / 32_768.0);
        let mut delta = split.delta;
        if blocks_before > 1 && split.theta & 0x3fff != 0 {
            if split.theta > 8192 {
                delta -= delta >> (4 - lm);
            } else {
                delta = (delta + ((half as i32) << BITRES >> (5 - lm))).min(0);
            }
        }
        let mut mid_bits = ((b - delta) / 2).min(b).max(0);
        let mut side_bits = b - mid_bits;
        ctx.remaining_bits -= split.used;
        let (low_first, low_second) = match lowband {
            Some(lowband) if lowband.len() >= n => {
                (Some(&lowband[..half]), Some(&lowband[half..n]))
            }
            Some(lowband) => (Some(lowband), None),
            None => (None, None),
        };
        let (first, second) = x.split_at_mut(half);
        let before = ctx.remaining_bits;
        let shift = blocks_before >> 1;
        // The half with more bits goes first; bits it does not use go to
        // the other.
        if mid_bits >= side_bits {
            let mut mask = partition(
                ctx,
                first,
                mid_bits,
                blocks,
                low_first,
                lm,
                gain * mid,
                fill,
            );
            let spare = mid_bits - (before - ctx.remaining_bits);
            if spare > 3 << BITRES && split.theta != 0 {
                side_bits += spare - (3 << BITRES);
            }
            mask |= partition(
                ctx,
                second,
                side_bits,
                blocks,
                low_second,
                lm,
                gain * side,
                fill >> blocks,
            ) << shift;
            mask
        } else {
            let mut mask = partition(
                ctx,
                second,
                side_bits,
                blocks,
                low_second,
                lm,
                gain * side,
                fill >> blocks,
            ) << shift;
            let spare = side_bits - (before - ctx.remaining_bits);
            if spare > 3 << BITRES && split.theta != 16_384 {
                mid_bits += spare - (3 << BITRES);
            }
            mask |= partition(
                ctx,
                first,
                mid_bits,
                blocks,
                low_first,
                lm,
                gain * mid,
                fill,
            );
            mask
        }
    } else {
        // As many pulses as the bits pay for and the frame still has.
        let mut code = bits_to_code(row, b);
        let mut cost = code_to_bits(row, code);
        ctx.remaining_bits -= cost;
        while ctx.remaining_bits < 0 && code > 0 {
            ctx.remaining_bits += cost;
            code -= 1;
            cost = code_to_bits(row, code);
            ctx.remaining_bits -= cost;
        }
        if ctx.unheard {
            if code != 0 {
                pvq::skip(ctx.range, n, pulses_of(code));
            }
            return 0;
        }
        if code != 0 {
            return pulses(ctx, x, pulses_of(code), blocks, gain);
        }
        // No pulses: nothing, or the bands below folded up, or noise.
        let all = (1u32 << blocks) - 1;
        fill &= all;
        if fill == 0 {
            x.fill(0.0);
            return 0;
        }
        let mask = match lowband {
            None => {
                for value in x.iter_mut() {
                    ctx.seed = lcg(ctx.seed);
                    *value = ((ctx.seed as i32) >> 20) as f32;
                }
                all
            }
            Some(lowband) => {
                for (value, &low) in x.iter_mut().zip(lowband) {
                    ctx.seed = lcg(ctx.seed);
                    let dither = if ctx.seed & 0x8000 != 0 {
                        1.0 / 256.0
                    } else {
                        -1.0 / 256.0
                    };
                    *value = low + dither;
                }
                fill
            }
        };
        normalise(x, gain);
        mask
    }
}

/// One step of a Haar transform over pairs `stride` apart: trades time
/// resolution for frequency resolution, or back.
fn haar(x: &mut [f32], n0: usize, stride: usize) {
    const HALF_ROOT: f32 = core::f32::consts::FRAC_1_SQRT_2;
    for i in 0..stride {
        for j in 0..n0 >> 1 {
            let (a, b) = (stride * 2 * j + i, stride * (2 * j + 1) + i);
            let (first, second) = (HALF_ROOT * x[a], HALF_ROOT * x[b]);
            x[a] = first + second;
            x[b] = first - second;
        }
    }
}

/// The order blocks are put in when they are gathered, so that after a
/// Hadamard-like recombination they lie by frequency.
const ORDER: [usize; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];

/// Samples that lie block by block interleaved are gathered block after
/// block (`gather`), or the other way round.
fn reorder(x: &mut [f32], n0: usize, stride: usize, hadamard: bool, gather: bool) {
    let n = n0 * stride;
    let mut copy = [0f32; MAX_BAND];
    copy[..n].copy_from_slice(&x[..n]);
    for i in 0..stride {
        let block = if hadamard { ORDER[stride - 2 + i] } else { i };
        for j in 0..n0 {
            if gather {
                x[block * n0 + j] = copy[j * stride + i];
            } else {
                x[j * stride + i] = copy[block * n0 + j];
            }
        }
    }
}

/// A band of one channel. `lowband` is what it may be folded from;
/// `lowband_out` takes the decoded band for later bands to fold from.
#[allow(clippy::too_many_arguments)]
fn band(
    ctx: &mut Context<'_, '_>,
    x: &mut [f32],
    b: i32,
    mut blocks: usize,
    mut lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    gain: f32,
    mut fill: u32,
) -> u32 {
    let n = x.len();
    if n == 1 {
        return single(ctx, x, None, lowband_out);
    }
    let long_blocks = blocks == 1;
    let mut per_block = n / blocks;
    let mut tf_change = ctx.tf_change;
    let recombine = tf_change.max(0) as usize;
    // The folding source is the caller's copy, and is changed along with
    // the band.

    // Blocks are joined for more frequency resolution...
    for k in 0..recombine {
        const INTERLEAVE: [u32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
        if let Some(lowband) = lowband.as_deref_mut() {
            haar(lowband, n >> k, 1 << k);
        }
        fill = INTERLEAVE[(fill & 0xF) as usize] | INTERLEAVE[(fill >> 4 & 0xF) as usize] << 2;
    }
    blocks >>= recombine;
    per_block <<= recombine;
    // ...or cut for more time resolution.
    let mut time_divide = 0;
    while per_block & 1 == 0 && tf_change < 0 {
        if let Some(lowband) = lowband.as_deref_mut() {
            haar(lowband, per_block, blocks);
        }
        fill |= fill << blocks;
        blocks <<= 1;
        per_block >>= 1;
        time_divide += 1;
        tf_change += 1;
    }
    let blocks_coded = blocks;
    let per_block_coded = per_block;
    if blocks_coded > 1 {
        if let Some(lowband) = lowband.as_deref_mut() {
            reorder(
                lowband,
                per_block >> recombine,
                blocks_coded << recombine,
                long_blocks,
                true,
            );
        }
    }

    let mut mask = partition(ctx, x, b, blocks, lowband.as_deref(), lm, gain, fill);

    if ctx.unheard {
        return 0;
    }
    // Back to the frame's own blocks.
    if blocks_coded > 1 {
        reorder(
            x,
            per_block >> recombine,
            blocks_coded << recombine,
            long_blocks,
            false,
        );
    }
    per_block = per_block_coded;
    blocks = blocks_coded;
    for _ in 0..time_divide {
        blocks >>= 1;
        per_block <<= 1;
        mask |= mask >> blocks;
        haar(x, per_block, blocks);
    }
    for k in 0..recombine {
        const DEINTERLEAVE: [u32; 16] = [
            0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3,
            0xFC, 0xFF,
        ];
        mask = DEINTERLEAVE[(mask & 0xF) as usize];
        haar(x, n >> k, 1 << k);
    }
    blocks <<= recombine;
    if let Some(out) = lowband_out {
        let scale = (n as f32).sqrt();
        for (out, &value) in out.iter_mut().zip(x.iter()) {
            *out = scale * value;
        }
    }
    mask & ((1 << blocks) - 1)
}

/// A band of one sample for each channel: only its sign is sent.
fn single(
    ctx: &mut Context<'_, '_>,
    x: &mut [f32],
    y: Option<&mut [f32]>,
    lowband_out: Option<&mut [f32]>,
) -> u32 {
    let sign = |ctx: &mut Context<'_, '_>| -> f32 {
        let mut negative = false;
        if ctx.remaining_bits >= 1 << BITRES {
            negative = ctx.range.decode_bits(1) != 0;
            ctx.remaining_bits -= 1 << BITRES;
        }
        if negative {
            -1.0
        } else {
            1.0
        }
    };
    x[0] = sign(ctx);
    if let Some(y) = y {
        y[0] = sign(ctx);
    }
    if let Some(out) = lowband_out {
        out[0] = x[0];
    }
    1
}

/// Mid and side back to left and right, each of unit length again.
fn merge(x: &mut [f32], y: &mut [f32], mid: f32) {
    let mut cross = 0f32;
    let mut side = 0f32;
    for (&a, &b) in x.iter().zip(y.iter()) {
        cross += b * a;
        side += b * b;
    }
    cross *= mid;
    let left = mid * mid + side - 2.0 * cross;
    let right = mid * mid + side + 2.0 * cross;
    if right < 6e-4 || left < 6e-4 {
        y.copy_from_slice(x);
        return;
    }
    let left_gain = 1.0 / left.sqrt();
    let right_gain = 1.0 / right.sqrt();
    for (a, b) in x.iter_mut().zip(y.iter_mut()) {
        let l = mid * *a;
        let r = *b;
        *a = left_gain * (l - r);
        *b = right_gain * (l + r);
    }
}

/// A band of two channels coded together.
#[allow(clippy::too_many_arguments)]
fn band_stereo(
    ctx: &mut Context<'_, '_>,
    x: &mut [f32],
    y: &mut [f32],
    mut b: i32,
    blocks: usize,
    lowband: Option<&mut [f32]>,
    lm: i32,
    lowband_out: Option<&mut [f32]>,
    mut fill: u32,
) -> u32 {
    let n = x.len();
    if n == 1 {
        return single(ctx, x, Some(y), lowband_out);
    }
    let fill_before = fill;
    let split = split(ctx, n, &mut b, blocks, blocks, lm, true, &mut fill);
    let mid = split.mid as f32 * (1.0 / 32_768.0);
    let side = split.side as f32 * (1.0 / 32_768.0);
    let mask;
    if n == 2 {
        // Mid and side are at right angles, so with two samples the side
        // is the mid turned, and one bit says which way.
        let mut mid_bits = b;
        let mut side_bits = 0;
        if split.theta != 0 && split.theta != 16_384 {
            side_bits = 1 << BITRES;
        }
        mid_bits -= side_bits;
        let swapped = split.theta > 8192;
        ctx.remaining_bits -= split.used + side_bits;
        let sign = if side_bits != 0 && ctx.range.decode_bits(1) != 0 {
            -1.0
        } else {
            1.0
        };
        let (main, other) = if swapped {
            (&mut *y, &mut *x)
        } else {
            (&mut *x, &mut *y)
        };
        mask = band(
            ctx,
            main,
            mid_bits,
            blocks,
            lowband,
            lm,
            lowband_out,
            1.0,
            fill_before,
        );
        if ctx.unheard {
            return 0;
        }
        other[0] = -sign * main[1];
        other[1] = sign * main[0];
        for (a, b) in x.iter_mut().zip(y.iter_mut()) {
            let (m, s) = (mid * *a, side * *b);
            *a = m - s;
            *b = m + s;
        }
    } else {
        let mut mid_bits = ((b - split.delta) / 2).min(b).max(0);
        let mut side_bits = b - mid_bits;
        ctx.remaining_bits -= split.used;
        let before = ctx.remaining_bits;
        // The mid keeps unit length here: later bands fold from it. The
        // side is never folded.
        if mid_bits >= side_bits {
            let mut both = band(
                ctx,
                x,
                mid_bits,
                blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                fill,
            );
            let spare = mid_bits - (before - ctx.remaining_bits);
            if spare > 3 << BITRES && split.theta != 0 {
                side_bits += spare - (3 << BITRES);
            }
            both |= band(
                ctx,
                y,
                side_bits,
                blocks,
                None,
                lm,
                None,
                side,
                fill >> blocks,
            );
            mask = both;
        } else {
            let mut both = band(
                ctx,
                y,
                side_bits,
                blocks,
                None,
                lm,
                None,
                side,
                fill >> blocks,
            );
            let spare = side_bits - (before - ctx.remaining_bits);
            if spare > 3 << BITRES && split.theta != 16_384 {
                mid_bits += spare - (3 << BITRES);
            }
            both |= band(
                ctx,
                x,
                mid_bits,
                blocks,
                lowband,
                lm,
                lowband_out,
                1.0,
                fill,
            );
            mask = both;
        }
        if ctx.unheard {
            return 0;
        }
        merge(x, y, mid);
    }
    if split.inverted {
        for value in y.iter_mut() {
            *value = -*value;
        }
    }
    mask
}

/// What `decode` needs to know about the frame.
pub(crate) struct Frame<'a> {
    pub start: usize,
    pub end: usize,
    pub pulses: &'a [i32; BANDS],
    pub short_blocks: bool,
    pub spread: usize,
    pub dual_stereo: bool,
    pub intensity: usize,
    pub tf: &'a [i32; BANDS],
    /// All of the frame's bits, in eighths, less what is held back.
    pub total_bits: i32,
    pub balance: i32,
    pub lm: usize,
    pub coded: usize,
    pub no_inversion: bool,
    /// Bands from this one up lie above what the output rate keeps.
    pub heard: usize,
}

/// Reads the shapes of bands `start..end` into `x`, and into `y` for a
/// second channel. `masks` gets, for each band and channel, which blocks
/// are not empty.
#[allow(clippy::manual_clamp)]
pub(crate) fn decode(
    range: &mut RangeDecoder<'_>,
    frame: &Frame<'_>,
    x: &mut [f32],
    mut y: Option<&mut [f32]>,
    masks: &mut [u8; 2 * BANDS],
    seed: &mut u32,
) {
    let lm = frame.lm;
    let m = 1usize << lm;
    let blocks = if frame.short_blocks { m } else { 1 };
    let channels = if y.is_some() { 2 } else { 1 };
    let edge = |band: usize| m * t::BANDS[band] as usize;
    let norm_offset = edge(frame.start);
    // The decoded bands as later bands fold from them.
    let mut norm = [0f32; NORM];
    let mut norm2 = [0f32; NORM];
    let mut lowband_offset = 0;
    let mut update_lowband = true;
    let mut dual_stereo = frame.dual_stereo;
    let mut balance = frame.balance;
    let mut ctx = Context {
        range,
        band: 0,
        intensity: frame.intensity,
        spread: frame.spread,
        tf_change: 0,
        remaining_bits: 0,
        seed: *seed,
        no_inversion: frame.no_inversion,
        placed: [0; MAX_BAND],
        unheard: false,
    };
    let mut source = [0f32; MAX_BAND];
    let mut source2 = [0f32; MAX_BAND];
    for i in frame.start..frame.end {
        ctx.band = i;
        let last = i == frame.end - 1;
        let n = edge(i + 1) - edge(i);
        let tell = ctx.range.tell_frac() as i32;
        if i != frame.start {
            balance -= tell;
        }
        let remaining = frame.total_bits - tell - 1;
        ctx.remaining_bits = remaining;
        let b = if i < frame.coded {
            let share = balance / (frame.coded - i).min(3) as i32;
            (frame.pulses[i] + share)
                .min(remaining + 1)
                .min(16_383)
                .max(0)
        } else {
            0
        };
        if (edge(i) >= n + norm_offset || i == frame.start + 1)
            && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }
        if i == frame.start + 1 {
            // In a hybrid frame the first band is narrower than the
            // second: enough of it is repeated to fold the second from.
            let n1 = edge(frame.start + 1) - edge(frame.start);
            let n2 = edge(frame.start + 2) - edge(frame.start + 1);
            if n2 > n1 && 2 * n1 >= n2 {
                norm.copy_within(2 * n1 - n2..n1, n1);
                if dual_stereo {
                    norm2.copy_within(2 * n1 - n2..n1, n1);
                }
            }
        }
        ctx.tf_change = frame.tf[i];

        // Where this band folds from, and which blocks there hold
        // anything.
        let mut folded_from = None;
        let (mut x_mask, mut y_mask);
        if lowband_offset != 0
            && (frame.spread != SPREAD_AGGRESSIVE || blocks > 1 || ctx.tf_change < 0)
        {
            let from =
                (edge(lowband_offset) as i32 - norm_offset as i32 - n as i32).max(0) as usize;
            folded_from = Some(from);
            let mut fold_start = lowband_offset;
            loop {
                fold_start -= 1;
                if edge(fold_start) <= from + norm_offset {
                    break;
                }
            }
            let mut fold_end = lowband_offset - 1;
            loop {
                fold_end += 1;
                if !(fold_end < i && edge(fold_end) < from + norm_offset + n) {
                    break;
                }
            }
            x_mask = 0;
            y_mask = 0;
            let mut fold = fold_start;
            loop {
                x_mask |= u32::from(masks[fold * channels]);
                y_mask |= u32::from(masks[fold * channels + channels - 1]);
                fold += 1;
                if fold >= fold_end {
                    break;
                }
            }
        } else {
            // Noise fills every block.
            x_mask = (1 << blocks) - 1;
            y_mask = x_mask;
        }

        let out_at = edge(i) - norm_offset;
        if dual_stereo && i == frame.intensity {
            // From here on both channels fold from their mean.
            dual_stereo = false;
            for (a, &b) in norm[..out_at].iter_mut().zip(&norm2[..out_at]) {
                *a = 0.5 * (*a + b);
            }
        }
        // The folding source is copied: the band's own output goes to the
        // same store.
        // In a frame of long blocks a band above the output's range is
        // read past: nothing later depends on what it would have held. (In
        // a frame of short blocks the filling of empty blocks draws on the
        // noise generator, which every band advances.)
        ctx.unheard = !frame.short_blocks && i >= frame.heard;
        if ctx.unheard {
            folded_from = None;
        }
        if let Some(from) = folded_from {
            let len = n.min(NORM - from);
            source[..len].copy_from_slice(&norm[from..from + len]);
            if dual_stereo {
                source2[..len].copy_from_slice(&norm2[from..from + len]);
            }
        }
        let lowband = folded_from.map(|_| &mut source[..n]);
        let lowband2 = folded_from.map(|_| &mut source2[..n]);
        let band_x = &mut x[edge(i)..edge(i + 1)];
        let out = if last || ctx.unheard {
            None
        } else {
            Some(&mut norm[out_at..out_at + n])
        };
        match y.as_deref_mut() {
            Some(y) if dual_stereo => {
                let band_y = &mut y[edge(i)..edge(i + 1)];
                x_mask = band(
                    &mut ctx,
                    band_x,
                    b / 2,
                    blocks,
                    lowband,
                    lm as i32,
                    out,
                    1.0,
                    x_mask,
                );
                let out2 = if last || ctx.unheard {
                    None
                } else {
                    Some(&mut norm2[out_at..out_at + n])
                };
                y_mask = band(
                    &mut ctx,
                    band_y,
                    b / 2,
                    blocks,
                    lowband2,
                    lm as i32,
                    out2,
                    1.0,
                    y_mask,
                );
            }
            Some(y) => {
                let band_y = &mut y[edge(i)..edge(i + 1)];
                x_mask = band_stereo(
                    &mut ctx,
                    band_x,
                    band_y,
                    b,
                    blocks,
                    lowband,
                    lm as i32,
                    out,
                    x_mask | y_mask,
                );
                y_mask = x_mask;
            }
            None => {
                x_mask = band(
                    &mut ctx,
                    band_x,
                    b,
                    blocks,
                    lowband,
                    lm as i32,
                    out,
                    1.0,
                    x_mask | y_mask,
                );
                y_mask = x_mask;
            }
        }
        masks[i * channels] = x_mask as u8;
        masks[i * channels + channels - 1] = y_mask as u8;
        balance += frame.pulses[i] + tell;
        update_lowband = b > (n as i32) << BITRES;
    }
    *seed = ctx.seed;
}

/// Fills blocks of a transient frame that got no pulses in this frame nor
/// energy from the last two with a little noise, so that a short block
/// does not drop out.
#[allow(clippy::too_many_arguments)]
pub(crate) fn anti_collapse(
    x: &mut [f32],
    masks: &[u8; 2 * BANDS],
    lm: usize,
    channels: usize,
    size: usize,
    start: usize,
    end: usize,
    energy: &[f32; 2 * BANDS],
    before: &[f32; 2 * BANDS],
    before2: &[f32; 2 * BANDS],
    pulses: &[i32; BANDS],
    mut seed: u32,
) {
    for i in start..end {
        let n0 = (t::BANDS[i + 1] - t::BANDS[i]) as usize;
        let depth = ((1 + pulses[i]) as usize / n0) >> lm;
        let threshold = 0.5 * exp2(-0.125 * depth as f32);
        let root = 1.0 / ((n0 << lm) as f32).sqrt();
        for c in 0..channels {
            let mut prev1 = before[c * BANDS + i];
            let mut prev2 = before2[c * BANDS + i];
            if channels == 1 {
                prev1 = prev1.max(before[BANDS + i]);
                prev2 = prev2.max(before2[BANDS + i]);
            }
            let fall = (energy[c * BANDS + i] - prev1.min(prev2)).max(0.0);
            // Short blocks hold less energy than a long one.
            let mut r = 2.0 * exp2(-fall);
            if lm == 3 {
                r *= core::f32::consts::SQRT_2;
            }
            r = threshold.min(r) * root;
            let band = &mut x[c * size + ((t::BANDS[i] as usize) << lm)..][..n0 << lm];
            let mut refill = false;
            for k in 0..1 << lm {
                if masks[i * channels + c] & (1 << k) == 0 {
                    for j in 0..n0 {
                        seed = lcg(seed);
                        band[(j << lm) + k] = if seed & 0x8000 != 0 { r } else { -r };
                    }
                    refill = true;
                }
            }
            if refill {
                normalise(band, 1.0);
            }
        }
    }
}

/// Two to the power of `x`, as the reference approximates it.
pub(crate) fn exp2(x: f32) -> f32 {
    let whole = x.floor();
    if whole < -50.0 {
        return 0.0;
    }
    let fraction = x - whole;
    let curve = 0.999_925_2
        + fraction * (0.695_833_54 + fraction * (0.226_067_16 + 0.078_024_52 * fraction));
    let bits = curve.to_bits().wrapping_add((whole as i32 as u32) << 23) & 0x7fff_ffff;
    f32::from_bits(bits)
}

/// Unit shapes times each band's energy: the frame's spectrum.
/// `bound` cuts it off where a lower output rate ends.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(crate) fn denormalise(
    x: &[f32],
    spectrum: &mut [f32],
    energy: &[f32],
    start: usize,
    end: usize,
    m: usize,
    downsample: usize,
    silence: bool,
) {
    let n = spectrum.len();
    let mut bound = m * t::BANDS[end] as usize;
    if downsample != 1 {
        bound = bound.min(n / downsample);
    }
    let (start, end) = if silence {
        bound = 0;
        (0, 0)
    } else {
        (start, end)
    };
    spectrum[..m * t::BANDS[start] as usize].fill(0.0);
    for band in start..end {
        let from = m * t::BANDS[band] as usize;
        let to = m * t::BANDS[band + 1] as usize;
        let gain = exp2((energy[band] + t::MEAN_ENERGY[band]).min(32.0));
        for (out, &value) in spectrum[from..to].iter_mut().zip(&x[from..to]) {
            *out = value * gain;
        }
    }
    spectrum[bound.min(n)..].fill(0.0);
}
