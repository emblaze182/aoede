//! The encoder's analysis in whole numbers, for a processor without
//! floating point. `analysis.rs` holds the same names in floating point,
//! and says what each is for.
//!
//! What the short-term filter leaves has 3 bits below the point, a power 6;
//! a base-2 log has 16. Products are taken in 64 bits, and the sums of a
//! frame fit them.

use super::encode::{contour_offset, Pitch, FLOOR_Q7, LTP_TAPS, SUBFRAMES};
use super::math::mla_w16;
use super::nlsf::GRID;
use super::tables as t;
use super::{Band, MAX_FRAME, MAX_MEMORY, MAX_ORDER};
use crate::num::{autocorrelation, mul, predictor, sine, weight, Weight, ONE, TAP_BITS};

pub(super) type Sample = i16;
pub(super) type Residual = i32;
pub(super) type Power = i64;
/// The base-2 log of the quantiser's step.
pub(super) type Step = i32;
/// Bits asked for a second.
pub(super) type Target = u32;
/// How far an output sample was from the input's: in the state's own unit
/// while a frame is quantised, in steps of the output between frames.
pub(super) type Miss = i32;
/// A step squared is 2^20.
pub(super) type Cost = i32;
/// A coefficient of a predictor, `TAP_BITS` below the point.
pub(super) type Tap = i32;
pub(super) type Closeness = i32;
pub(super) type Distance = i64;

const POWER_BITS: u32 = 6;
const LEFT_BITS: u32 = POWER_BITS / 2;
const LOG_BITS: u32 = 16;
pub(super) const SILENCE: Miss = 0;
pub(super) const START: Step = 1 << (LOG_BITS - 1);
pub(super) const DOUBLE: Step = 1 << LOG_BITS;
pub(super) const COPY_COARSER: Step = 3 << (LOG_BITS - 1);
/// The noise takes this much of the signal's shape, as in `analysis.rs`.
const SHAPE: f64 = 0.9;
/// What a pulse must gain over the next smaller one: 0.3.
const DEAD_ZONE: Cost = 314_573;
pub(super) const NEVER: Cost = Cost::MAX;
pub(super) const FREE: Cost = 0;
pub(super) const FARTHEST: Distance = Distance::MAX;

pub(super) const fn sample(value: i16) -> Sample {
    value
}
pub(super) fn power(x: &[Sample]) -> Power {
    let sum: i64 = x
        .iter()
        .map(|&v| i64::from(i32::from(v) * i32::from(v)))
        .sum();
    sum << POWER_BITS
}
pub(super) fn left_power(x: &[Residual]) -> Power {
    dot(x, x)
}
pub(super) fn is_active(power: Power, samples: usize) -> bool {
    power > (100 * samples as i64) << POWER_BITS
}
pub(super) fn is_foreseen(power: Power, _samples: usize, left: &[Power; SUBFRAMES]) -> bool {
    power > 4 * left.iter().sum::<i64>()
}

pub(super) fn target(bitrate: u32) -> Target {
    bitrate
}
pub(super) fn affords(target: Target, least: u32) -> bool {
    target >= least
}
/// The step moves by a twentieth of how far the packet was from the bits
/// asked, counted in frames of 20 ms.
pub(super) fn follow(step: Step, used: usize, target: Target, milliseconds: u32) -> Step {
    // 400 times the bytes over the bitrate are the frames' worth used; a
    // packet's 1,275 bytes times 2^16 / 20 * 400 fit 31 bits.
    let made = (1_310_720 * used as u32 / target.max(1)) as i32;
    let asked = ((16_384 * milliseconds + 50) / 100) as i32;
    (step + made - asked).clamp(-3 << LOG_BITS, 4 << LOG_BITS)
}

/// The base-2 log of `x`, within 0.0003.
fn log2(x: u64) -> i32 {
    let x = x.max(1);
    let whole = x.ilog2();
    let f = ((x << (63 - whole)) >> 32) as i32 & i32::MAX;
    const C: [Weight; 3] = [weight(0.438073), weight(-0.236693), weight(0.080307)];
    let curve = C[0] + mul(C[1] + mul(C[2], f), f);
    let log = i64::from(f) + i64::from(mul(mul(f, ONE - f), curve));
    ((whole << LOG_BITS) as i64 + (log >> (31 - LOG_BITS))) as i32
}

pub(super) fn gain_index(left: Power, subframe: usize, step: Step) -> i32 {
    let mean = log2(left as u64) - ((POWER_BITS as i32) << LOG_BITS) - log2(subframe as u64);
    // The root's log is half; the gain has 16 bits below the point.
    let wanted = mean.max(0) / 2 + step + (16 << LOG_BITS);
    // 64 steps over the logarithm.
    const STEPS: i32 = 1834 << (LOG_BITS - 7);
    ((wanted - (FLOOR_Q7 << (LOG_BITS - 7))) * 63 + STEPS / 2).div_euclid(STEPS)
}

pub(super) fn whiten(input: &[Sample], a_q12: &[i16], residual: &mut [Residual]) {
    // Each order has its own loop, whose length the compiler then knows.
    if a_q12.len() == 10 {
        whiten_by::<10>(input, a_q12, residual);
    } else {
        whiten_by::<MAX_ORDER>(input, a_q12, residual);
    }
}
fn whiten_by<const ORDER: usize>(input: &[Sample], a_q12: &[i16], residual: &mut [Residual]) {
    const HIGHEST: i64 = 1 << 22;
    // The oldest first, as the samples lie.
    let taps: [i32; ORDER] = core::array::from_fn(|at| -i32::from(a_q12[ORDER - 1 - at]));
    for (left, past) in residual[ORDER..].iter_mut().zip(input.windows(ORDER + 1)) {
        let past: &[i16] = past;
        let mut sum = i64::from(past[ORDER]) << 12;
        for (&tap, &old) in taps.iter().zip(past) {
            sum += i64::from(tap) * i64::from(old);
        }
        // Sixteen times full scale is the most.
        *left = (sum >> (12 - LEFT_BITS)).clamp(-HIGHEST, HIGHEST) as i32;
    }
}

/// 26 bits below the point: sixteen distances then fit 64 bits, whatever
/// the frequencies are.
pub(super) fn closeness(below: i32, above: i32) -> Closeness {
    (1 << 26) / below.max(1) + (1 << 26) / above.max(1)
}
pub(super) fn distance(difference: i32, closeness: Closeness) -> Distance {
    i64::from(difference * difference) * i64::from(closeness)
}

/// What the quantiser weighs its choices with in one quarter of a frame.
/// Errors are held in the unit of the decoder's state, 2^14 to a step, so
/// that they pass through the same filter arithmetic as the state does.
pub(super) struct Shaper {
    /// The state one step of the input asks for, 16 bits below the point.
    to_state_q16: i32,
    taps_q12: [i16; MAX_ORDER],
}

/// An error is held to 4,096 steps, so that the filter's sum fits.
const FARTHEST_MISS: i64 = 1 << 26;

impl Shaper {
    pub(super) fn new(a_q12: &[i16], gain_q16: i32) -> Self {
        const fn widening() -> [Weight; MAX_ORDER] {
            let mut table = [0; MAX_ORDER];
            let (mut at, mut value) = (0, SHAPE);
            while at < MAX_ORDER {
                table[at] = weight(value);
                value *= SHAPE;
                at += 1;
            }
            table
        }
        static WIDENING: [Weight; MAX_ORDER] = widening();
        let mut taps_q12 = [0; MAX_ORDER];
        for ((to, &tap), &widen) in taps_q12.iter_mut().zip(a_q12).zip(&WIDENING) {
            *to = ((i64::from(tap) * i64::from(widen) + (1 << 30)) >> 31) as i16;
        }
        // The least gain is over 2^16, so this fits 30 bits.
        Self {
            to_state_q16: ((1u64 << 46) / gain_q16 as u64) as i32,
            taps_q12,
        }
    }
    /// Turns the errors before this quarter into its unit: from steps of
    /// the output for a frame's first, from the last quarter's else.
    pub(super) fn enter(&self, errors: &mut [Miss], first: bool, rescale_q16: i32) {
        let factor = if first {
            self.to_state_q16
        } else {
            rescale_q16
        };
        if factor == 1 << 16 {
            return;
        }
        for error in errors {
            let turned = (i64::from(*error) * i64::from(factor)) >> 16;
            *error = turned.clamp(-FARTHEST_MISS, FARTHEST_MISS) as i32;
        }
    }
    #[inline(always)]
    pub(super) fn aim(&self, pcm: i16) -> i32 {
        ((i64::from(pcm) * i64::from(self.to_state_q16)) >> 16) as i32
    }
    #[inline(always)]
    pub(super) fn wanted<const ORDER: usize>(&self, aim: i32, errors: &[Miss]) -> i64 {
        // Half a unit for each product cut off.
        let mut sum = (ORDER / 2) as i32;
        for (&error, &tap) in errors[..ORDER].iter().zip(&self.taps_q12) {
            sum = mla_w16(sum, error, i32::from(tap));
        }
        i64::from(aim) + (i64::from(sum) << 4)
    }
    #[inline(always)]
    pub(super) fn miss(&self, state: i32, _pcm: i16, aim: i32) -> Miss {
        (i64::from(state) - i64::from(aim)).clamp(-FARTHEST_MISS, FARTHEST_MISS) as i32
    }
}

/// A distance counts as eight steps at most: only at the largest pulse can
/// it be more, where there is nothing to choose. So a sample adds less than
/// 2^27, and the eight for which two ways can differ less than 2^30.
#[inline(always)]
pub(super) fn cost(before: Cost, distance: i32, pulse: i32) -> Cost {
    let distance = distance.clamp(-(1 << 17), 1 << 17) >> 4;
    before + distance * distance + DEAD_ZONE * pulse.abs()
}
/// The best way's cost is taken off all.
#[inline(always)]
pub(super) fn carry_on(cost: Cost, least: Cost) -> Cost {
    cost - least
}

/// What tells speech from the noise of the line: see `analysis.rs`.
#[derive(Clone, Copy)]
pub(super) struct Ear {
    /// `FLOOR_BITS` below the point.
    floor: [i64; 2],
    frames: u32,
}

const FLOOR_BITS: u32 = 12;
const LEAST_FLOOR: i64 = 25 << FLOOR_BITS;

impl Default for Ear {
    fn default() -> Self {
        Self {
            floor: [LEAST_FLOOR; 2],
            frames: 0,
        }
    }
}

impl Ear {
    pub(super) fn hears_speech(&mut self, frame: &[Sample], foreseen: bool) -> bool {
        let (mut low, mut high) = (0i64, 0i64);
        for pair in frame.chunks_exact(2) {
            let (a, b) = (i32::from(pair[0]), i32::from(pair[1]));
            low += i64::from(a + b) * i64::from(a + b);
            high += i64::from(a - b) * i64::from(a - b);
        }
        let mean = |sum: i64| (sum << (FLOOR_BITS - 1)) / frame.len() as i64;
        let settling = self.frames < 25;
        self.frames = self.frames.saturating_add(1);
        let mut speech = false;
        for (floor, power) in self.floor.iter_mut().zip([mean(low), mean(high)]) {
            if power < *floor {
                *floor += (power - *floor) >> 2;
            } else if power < 4 * *floor {
                // A fiftieth.
                *floor += (*floor * 1_311) >> 16;
            } else {
                if !foreseen {
                    // Twice, or a five-hundredth more.
                    *floor += if settling {
                        *floor
                    } else {
                        (*floor * 131) >> 16
                    };
                }
                speech = true;
            }
            *floor = (*floor).max(LEAST_FLOOR);
        }
        speech
    }
}

/// The line spectral frequencies of a short-term filter for `signal`: of a
/// slightly widened one if its roots are not found, and evenly spread ones
/// if nothing helps.
pub(super) fn frequencies(signal: &[Sample], order: usize) -> [i16; MAX_ORDER] {
    // The window: a quarter of a sine up and down. 4 bits below the point.
    let n = signal.len();
    let mut windowed = [0i32; MAX_FRAME + MAX_FRAME / 4];
    let windowed = &mut windowed[..n];
    for (to, &from) in windowed.iter_mut().zip(signal) {
        *to = i32::from(from) << 4;
    }
    let (rise, fall) = (n / 5, n / 10);
    let step = (1 << 30) / rise as i32;
    for (at, value) in windowed[..rise].iter_mut().enumerate() {
        *value = mul(*value, sine((2 * at as i32 + 1) * step));
    }
    let step = (1 << 30) / fall as i32;
    for (at, value) in windowed.iter_mut().rev().take(fall).enumerate() {
        *value = mul(*value, sine((2 * at as i32 + 1) * step));
    }

    // A noise floor, and a taper over the lags, keep the filter tame.
    const fn taper() -> [Weight; MAX_ORDER + 1] {
        let mut table = [0; MAX_ORDER + 1];
        let mut lag = 0;
        while lag <= MAX_ORDER {
            table[lag] = weight(6e-5 * (lag * lag) as f64);
            lag += 1;
        }
        table
    }
    static TAPER: [Weight; MAX_ORDER + 1] = taper();
    let mut ac = [0i32; MAX_ORDER + 1];
    let ac = &mut ac[..=order];
    autocorrelation(windowed, 1 << 8, ac);
    ac[0] += ac[0] / 10_000;
    for (value, &less) in ac.iter_mut().zip(&TAPER).skip(1) {
        *value -= mul(*value, less);
    }
    let mut a = [0; MAX_ORDER];
    let a = &mut a[..order];
    predictor(ac, a, const { weight(1e-9) });

    for _ in 0..8 {
        if let Some(nlsf) = from_predictor(a) {
            return nlsf;
        }
        let mut chirp = ONE;
        for value in a.iter_mut() {
            chirp = mul(chirp, const { weight(0.98) });
            *value = mul(*value, chirp);
        }
    }
    let mut flat = [0i16; MAX_ORDER];
    for (at, value) in flat[..order].iter_mut().enumerate() {
        *value = ((at + 1) * 32_768 / (order + 1)) as i16;
    }
    flat
}

const STEPS: usize = GRID.len() - 1;
/// The angle of a step of the grid, and the halvings of one that holds a
/// root before the line through its ends gives the root.
const STEP_ANGLE: Weight = weight(core::f64::consts::PI / STEPS as f64);
const HALVINGS: usize = 4;

#[cfg(test)]
pub(super) fn tap(value: f64) -> Tap {
    (value * f64::from(1 << TAP_BITS)).round() as Tap
}

/// The line spectral frequencies, in Q15, of a predictor: `analysis.rs`
/// says how.
pub(super) fn from_predictor(a: &[Tap]) -> Option<[i16; MAX_ORDER]> {
    const fn grid() -> [Weight; STEPS + 1] {
        let mut table = [0; STEPS + 1];
        let mut at = 0;
        while at <= STEPS {
            table[at] = weight(GRID[at]);
            at += 1;
        }
        table
    }
    static COSINES: [Weight; STEPS + 1] = grid();
    let order = a.len();
    let half = order / 2;
    let mut c = [0i64; MAX_ORDER + 2];
    c[0] = 1 << TAP_BITS;
    for (to, &from) in c[1..=order].iter_mut().zip(a) {
        *to = -i64::from(from);
    }
    let (mut p, mut q) = ([0i64; MAX_ORDER + 1], [0i64; MAX_ORDER + 1]);
    for k in 0..=order {
        let (low, high) = (c[k], c[order + 1 - k]);
        let (last_p, last_q) = if k == 0 { (0, 0) } else { (p[k - 1], q[k - 1]) };
        p[k] = low + high - last_p;
        q[k] = low - high + last_q;
    }
    // The sums on the way to a value come to at most the coefficients'
    // sizes added up, times half the order: scaled so that this and one
    // doubling fit.
    let series = |poly: &[i64; MAX_ORDER + 1]| {
        let size = poly[half].abs() + 2 * poly[..half].iter().map(|v| v.abs()).sum::<i64>();
        let room = (size * half as i64).max(1).leading_zeros() as i32 - 35;
        let fit = |v: i64| (if room >= 0 { v << room } else { v >> -room }) as i32;
        let mut g = [0i32; MAX_ORDER / 2 + 1];
        g[0] = fit(poly[half]);
        for m in 1..=half {
            g[m] = fit(2 * poly[half - m]);
        }
        g
    };
    let series = [series(&p), series(&q)];
    let value = |which: usize, x: Weight| {
        let g = &series[which];
        let (mut b1, mut b2) = (0i32, 0i32);
        for &g in g[1..=half].iter().rev() {
            let b0 = (i64::from(g) - i64::from(b2)
                + ((i64::from(x) * i64::from(b1) + (1 << 29)) >> 30)) as i32;
            b2 = b1;
            b1 = b0;
        }
        g[0] - b2 + mul(b1, x)
    };
    let crosses = |a: i32, b: i32| (a ^ b) < 0 || a == 0 || b == 0;

    let mut nlsf = [0i16; MAX_ORDER];
    let mut found = 0;
    let mut which = 0;
    let mut low_angle = 0;
    let mut low_value = value(which, COSINES[0]);
    let mut step = 1;
    while step <= STEPS && found < order {
        let high_value = value(which, COSINES[step]);
        if crosses(low_value, high_value) && low_value != high_value {
            let start_cos = COSINES[step - 1];
            let start_sin = COSINES[(step - 1).abs_diff(STEPS / 2)];
            // An angle under a step is under 0.0123.
            let turned = |angle: Weight| {
                let square = mul(angle, angle);
                let less = i64::from(start_cos) * i64::from(square >> 1);
                let sin = angle - mul(mul(angle, square), const { weight(1.0 / 6.0) });
                start_cos - ((less + i64::from(start_sin) * i64::from(sin)) >> 31) as i32
            };
            let (mut a_angle, mut a_v) = (low_angle, low_value);
            let (mut b_angle, mut b_v) = (STEP_ANGLE, high_value);
            for _ in 0..HALVINGS {
                let middle = (a_angle + b_angle) >> 1;
                let middle_value = value(which, turned(middle));
                let below = crosses(a_v, middle_value);
                b_angle = if below { middle } else { b_angle };
                b_v = if below { middle_value } else { b_v };
                a_angle = if below { a_angle } else { middle };
                a_v = if below { a_v } else { middle_value };
            }
            let across = i64::from(a_v) - i64::from(b_v);
            let angle = if across == 0 {
                (a_angle + b_angle) >> 1
            } else {
                a_angle + (i64::from(b_angle - a_angle) * i64::from(a_v) / across) as i32
            };
            // 128 to a step of the grid.
            const TO_Q15: i64 = (32_768.0 / core::f64::consts::PI * 256.0) as i64;
            let q15 = ((i64::from(angle) * TO_Q15 + (1 << 38)) >> 39) as i32;
            nlsf[found] = ((step as i32 - 1) * 128 + q15).clamp(1, 32_767) as i16;
            found += 1;
            which ^= 1;
            low_angle = angle;
            low_value = value(which, turned(angle));
        } else {
            low_angle = 0;
            low_value = high_value;
            step += 1;
        }
    }
    (found == order).then_some(nlsf)
}

/// The sum of the products of two runs, whose lengths are whole fours at
/// every rate.
fn dot(a: &[i32], b: &[i32]) -> i64 {
    let mut sum = 0;
    for (a, b) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for at in 0..4 {
            sum += i64::from(a[at]) * i64::from(b[at]);
        }
    }
    sum
}

/// `cross` squared over `past`, the power of what is repeated: how much of
/// the power the repetition explains, which bounds the result. By
/// multiplications: many lags are tried, and a processor may have no
/// division.
fn explained(cross: i64, past: Power) -> Power {
    if cross <= 0 {
        return 0;
    }
    let past = (past + (1 << POWER_BITS)) as u64;
    // Both to 32 bits: the divisor d is from a half to one.
    let room = past.leading_zeros();
    let d = ((past << room) >> 32) as u32;
    let mul = |a: u32, b: u32| ((u64::from(a) * u64::from(b)) >> 32) as u32;
    // One over it, 30 bits below the point, from the line that is nearest;
    // each round of Newton's squares the error: 0.09, 0.007, 5e-5, 3e-9.
    const LINE: u32 = (2.914_213_6 * (1u64 << 30) as f64) as u32;
    let mut inverse = LINE - (d >> 1);
    for _ in 0..3 {
        inverse = mul(inverse, (2 << 30) - mul(inverse, d)) << 2;
    }
    let up = cross.leading_zeros();
    let root = ((cross as u64) << up >> 32) as u32;
    let value = u64::from(mul(root, root)) * u64::from(inverse);
    // value = cross^2 / past * 2^(2 up - room - 2).
    let down = 2 * up as i32 - room as i32 - 2;
    (if down >= 0 {
        value.checked_shr(down as u32).unwrap_or(0)
    } else {
        value << -down
    }) as i64
}

/// What a long-term filter's error is made of besides the target's own
/// power: five products of the target with the past, and the fifteen of
/// the past with itself.
const TERMS: usize = LTP_TAPS + LTP_TAPS * (LTP_TAPS + 1) / 2;

/// The factors of each filter's terms, 14 bits below the point: they
/// depend on the filter only. What is off the diagonal counts twice.
const fn terms<const N: usize>(filters: &[[i8; LTP_TAPS]; N]) -> [[i16; TERMS]; N] {
    let mut table = [[0i16; TERMS]; N];
    let mut index = 0;
    while index < N {
        let b = &filters[index];
        let mut at = LTP_TAPS;
        let mut i = 0;
        while i < LTP_TAPS {
            table[index][i] = -(b[i] as i16) * 256;
            let mut j = i;
            while j < LTP_TAPS {
                let twice = if i == j { 1 } else { 2 };
                table[index][at] = b[i] as i16 * b[j] as i16 * twice;
                at += 1;
                j += 1;
            }
            i += 1;
        }
        index += 1;
    }
    table
}

/// Looks for a pitch in the frame's residual: see `analysis.rs`.
pub(super) fn pitch(
    residual: &[Residual],
    band: &Band,
    memory: usize,
    subframes: usize,
) -> Option<Pitch> {
    let subframe = 5 * band.khz;
    let frame = subframes * subframe;
    let (lowest, highest) = (2 * band.khz, 18 * band.khz);
    let energy = left_power(&residual[memory..memory + frame]) + (1 << POWER_BITS);

    // How well the `len` samples at `from` repeat at each lag from `first`
    // on: the power of what they repeat moves on by one sample a lag.
    let repeats = |signal: &[i32], from: usize, len: usize, first: usize, out: &mut [i64]| {
        let target = &signal[from..from + len];
        let start = from - first;
        let mut past = left_power(&signal[start..start + len]);
        for (more, value) in out.iter_mut().enumerate() {
            let at = start - more;
            if more > 0 {
                let (new, old) = (i64::from(signal[at]), i64::from(signal[at + len]));
                past += new * new - old * old;
            }
            *value = explained(dot(target, &signal[at..at + len]), past);
        }
    };

    // Coarsely first, for the frame as a whole, at 4 kHz.
    let thin = band.khz / 4;
    let mut thinned = [0i32; (MAX_MEMORY + MAX_FRAME) / 2];
    let count = (memory + frame) / thin;
    for (to, from) in thinned[..count].iter_mut().zip(residual.chunks_exact(thin)) {
        *to = from.iter().sum();
    }
    // The lags are 2 to 18 ms at any rate, so 8 to 72 samples here.
    let mut values = [0i64; 65];
    repeats(&thinned, memory / thin, frame / thin, 8, &mut values);
    let mut coarse = (0i64, lowest);
    for (at, &value) in values.iter().enumerate() {
        if value > coarse.0 {
            coarse = (value, (8 + at) * thin);
        }
    }

    // Around it, each quarter against each lag near by; then the lag and
    // contour under which the quarters together repeat best.
    const NEAR: usize = 12;
    let first = coarse.1.saturating_sub(NEAR).max(lowest);
    let last = (coarse.1 + NEAR).min(highest);
    let mut scores = [[0i64; 2 * NEAR + 1]; SUBFRAMES];
    let scores = &mut scores[..subframes];
    for (k, row) in scores.iter_mut().enumerate() {
        let row = &mut row[..=last - first];
        repeats(residual, memory + k * subframe, subframe, first, row);
    }
    let contours = match (band.khz == 8, subframes == SUBFRAMES) {
        (true, true) => 11,
        (true, false) => 3,
        (false, true) => 34,
        (false, false) => 12,
    };
    let most = lowest + 32 * (band.khz / 2) - 1;
    let mut best = (0i64, coarse.1.min(most), 0usize);
    for lag in first..=last.min(most) {
        'contour: for contour in 0..contours {
            let mut total = 0;
            for (k, row) in scores.iter().enumerate() {
                let at = lag as i32 + contour_offset(band, subframes, k, contour);
                if at < first as i32 || at > last as i32 {
                    continue 'contour;
                }
                total += row[at as usize - first];
            }
            // A flat contour wins a near tie: it costs fewest bits.
            if total - best.0 > best.0 >> 10 {
                best = (total, lag, contour);
            }
        }
    }
    let (found, lag, contour) = best;
    // A repetition must explain a fifth of the frame.
    if 5 * found < energy {
        return None;
    }

    // For each quarter, and each of the three books, the filter that
    // leaves least.
    static FIRST: [[i16; TERMS]; 8] = terms(&t::LTP_FILTER_0_Q7);
    static SECOND: [[i16; TERMS]; 16] = terms(&t::LTP_FILTER_1_Q7);
    static THIRD: [[i16; TERMS]; 32] = terms(&t::LTP_FILTER_2_Q7);
    let books: [&[[i16; TERMS]]; 3] = [&FIRST, &SECOND, &THIRD];
    let mut picks = [[0u8; SUBFRAMES]; 3];
    let mut lefts = [[0i64; SUBFRAMES]; 3];
    for k in 0..subframes {
        let from = memory + k * subframe;
        let lag = (lag as i32 + contour_offset(band, subframes, k, contour)) as usize;
        let target = &residual[from..from + subframe];
        let first = from + 2 - lag;
        let past = |tap: usize| &residual[first - tap..][..subframe];
        let own = left_power(target);
        let mut cross = [0i64; LTP_TAPS];
        let mut matrix = [[0i64; LTP_TAPS]; LTP_TAPS];
        let mut largest = own;
        for (i, value) in cross.iter_mut().enumerate() {
            *value = dot(target, past(i));
            matrix[0][i] = dot(past(0), past(i));
        }
        // Down a diagonal both runs move back by one sample.
        for i in 1..LTP_TAPS {
            for j in i..LTP_TAPS {
                let product = |at: usize| i64::from(residual[at - i]) * i64::from(residual[at - j]);
                matrix[i][j] = matrix[i - 1][j - 1] + product(first) - product(first + subframe);
            }
        }
        for (i, row) in matrix.iter().enumerate() {
            largest = largest.max(row[i]);
        }
        // No product is larger than the largest power: all cut to 30 bits
        // alike, in the order of a filter's `terms`.
        let down = 34 - largest.leading_zeros().min(34);
        let mut products = [0i32; TERMS];
        let upper = (0..LTP_TAPS).flat_map(|i| matrix[i][i..].iter());
        for (to, &from) in products.iter_mut().zip(cross.iter().chain(upper)) {
            *to = (from >> down) as i32;
        }
        for (book, filters) in books.iter().enumerate() {
            let mut least = i64::MAX;
            for (index, terms) in filters.iter().enumerate() {
                let mut left = (own >> down) << 14;
                for (&term, &product) in terms.iter().zip(&products) {
                    left += i64::from(term) * i64::from(product);
                }
                if left < least {
                    least = left;
                    picks[book][k] = index as u8;
                }
            }
            lefts[book][k] = (least.max(0) >> 14) << down;
        }
    }
    let total = |book: usize| lefts[book].iter().sum::<i64>();
    let book = (0..3).min_by_key(|&book| total(book)).unwrap_or(0);
    Some(Pitch {
        lag,
        contour: contour as u8,
        book: book as u8,
        vectors: picks[book],
        left: lefts[book],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repetition_explains_its_share() {
        for a in (0..46).map(|bit| (1i64 << bit) + (1 << bit) / 5) {
            for b in (0..50).map(|bit| (1i64 << bit) + (1 << bit) / 3) {
                let want = a as f64 * a as f64 / (b + 64) as f64;
                // It never explains more than there is.
                if want < 2f64.powi(52) {
                    let got = explained(a, b) as f64;
                    assert!(
                        (got - want).abs() <= 1.0 + want * 1e-8,
                        "{a} {b}: {got} {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn logs_are_close() {
        for x in (1..64).flat_map(|bit| [1u64 << bit, (1 << bit) + (1 << bit) / 3, (1 << bit) | 1])
        {
            let got = f64::from(log2(x)) / f64::from(1 << LOG_BITS);
            assert!((got - (x as f64).log2()).abs() < 3e-4, "{x}: {got}");
        }
    }
}
