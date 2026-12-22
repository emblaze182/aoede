//! What CELT gives for a frame that was lost, in whole numbers: `plc.rs`
//! has the same in floating point, and says what it does.
//!
//! Samples have 12 bits below the point, as everywhere (`num`). Before a
//! sum of products they are shifted down until it fits 64 bits; where two
//! such sums are compared, both are shifted alike.

use super::tables as t;
use super::{HISTORY, OVERLAP};
use crate::num::{
    autocorrelation, hold, mul, predicted, predictor, weight, Sound, Weight, ONE, TAP_BITS,
};

/// A coefficient of the predictor, `TAP_BITS` below the point.
pub(crate) type Tap = i32;
/// The predictor's order.
pub(crate) const ORDER: usize = 24;
/// As far back as a pitch period is looked for and copied from.
const MAX_PERIOD: usize = 1024;
const LAG_MAX: usize = 720;
const LAG_MIN: usize = 100;

/// Shifts samples down until none is larger than `bits` bits, and returns
/// by how much.
fn shrink(x: &mut [Sound], bits: u32) -> u32 {
    let peak = x.iter().fold(0, |peak, &value| peak | value.unsigned_abs());
    let down = (32 - peak.leading_zeros()).saturating_sub(bits);
    if down > 0 {
        for value in x {
            *value >>= down;
        }
    }
    down
}

/// A taper over the lags of an autocorrelation: what each loses.
const fn taper() -> [Weight; ORDER + 1] {
    let mut table = [0; ORDER + 1];
    let mut lag = 0;
    while lag <= ORDER {
        table[lag] = weight(0.000_064 * (lag * lag) as f64);
        lag += 1;
    }
    table
}
static TAPER: [Weight; ORDER + 1] = taper();

/// A noise floor at -40 dB, and the taper, keep the recursion steady.
fn steady(ac: &mut [i32]) {
    ac[0] += ac[0] / 10_000;
    for (value, &less) in ac.iter_mut().zip(&TAPER).skip(1) {
        *value -= mul(*value, less);
    }
}

fn dot(a: &[Sound], b: &[Sound]) -> i64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| i64::from(a) * i64::from(b))
        .sum()
}

/// The best and second best lag by normalised correlation. Every energy
/// has `one` more, so that next to nothing does not count as a match.
fn best_two(correlation: &[i64], y: &[Sound], len: usize, one: i64) -> [usize; 2] {
    // The square of a correlation over an energy, both cut to 31 bits
    // alike: compared crosswise, without a division.
    let whole = one + dot(y, y);
    let down = 33 - whole.leading_zeros().min(33);
    let mut best = [(0usize, 0u64, 0u32), (1, 0, 0)];
    let mut energy = one + dot(&y[..len], &y[..len]);
    for (lag, &value) in correlation.iter().enumerate() {
        if value > 0 {
            let root = (value >> down) as u64;
            let (num, den) = (root * root, (energy >> down) as u32 | 1);
            let better = |than: (usize, u64, u32)| {
                than.2 == 0
                    || u128::from(num) * u128::from(than.2) > u128::from(than.1) * u128::from(den)
            };
            if better(best[1]) {
                if better(best[0]) {
                    best = [(lag, num, den), best[0]];
                } else {
                    best[1] = (lag, num, den);
                }
            }
        }
        energy += i64::from(y[lag + len]) * i64::from(y[lag + len])
            - i64::from(y[lag]) * i64::from(y[lag]);
        energy = energy.max(one);
    }
    [best[0].0, best[1].0]
}

/// The pitch period of the newest output, in samples at 48 kHz; of two
/// channels, the period of their sum.
pub(crate) fn pitch(memory: &[Sound], second: Option<&[Sound]>) -> usize {
    // Half the rate, with the spectrum flattened a little.
    const HALF: usize = HISTORY / 2;
    let mut low = [0i32; HALF];
    for memory in core::iter::once(memory).chain(second) {
        for at in 1..HALF {
            low[at] +=
                (memory[2 * at - 1] >> 2) + (memory[2 * at + 1] >> 2) + (memory[2 * at] >> 1);
        }
        low[0] += (memory[1] >> 2) + (memory[0] >> 1);
    }
    // The square of one step of 16 bits, as the samples are now: they were
    // under 2^30, so at most 10 of their 12 bits below the point went.
    let one = 1i64 << (2 * (12 - shrink(&mut low, 20)));
    let mut ac = [0i32; 5];
    autocorrelation(&low, 0, &mut ac);
    steady(&mut ac);
    let mut a = [0i32; 4];
    predictor(&ac, &mut a, const { weight(0.001) });
    const WIDEN: [Weight; 4] = [weight(0.9), weight(0.81), weight(0.729), weight(0.6561)];
    for (value, &widen) in a.iter_mut().zip(&WIDEN) {
        *value = mul(*value, widen);
    }
    // The predictor's inverse, widened, and a zero at 0.8.
    let tilt = |value: i32| mul(value, const { weight(0.8) });
    let taps = [
        a[0] - tilt(1 << TAP_BITS),
        a[1] + tilt(a[0]),
        a[2] + tilt(a[1]),
        a[3] + tilt(a[2]),
        tilt(a[3]),
    ];
    // From the newest back, so that a sample's past is still unfiltered.
    for at in (0..HALF).rev() {
        let past = low[at.saturating_sub(5)..at].iter().rev();
        let sum: i64 = taps
            .iter()
            .zip(past)
            .map(|(&tap, &old)| i64::from(tap) * i64::from(old))
            .sum();
        low[at] = (i64::from(low[at]) - (sum >> TAP_BITS)).clamp(-(1 << 25), 1 << 25) as i32;
    }

    // The newest part against everything a lag back: coarsely first, at a
    // quarter of the rate, then around the two best at half the rate.
    let len = HISTORY - LAG_MAX;
    let max_pitch = LAG_MAX - LAG_MIN;
    let x = &low[LAG_MAX / 2..];
    let y = &low[..];
    let mut x4 = [0i32; (HISTORY - LAG_MAX) / 4];
    let mut y4 = [0i32; (HISTORY - LAG_MIN) / 4];
    for (at, value) in x4.iter_mut().enumerate() {
        *value = x[2 * at];
    }
    for (at, value) in y4.iter_mut().enumerate() {
        *value = y[2 * at];
    }
    let mut correlation = [0i64; (LAG_MAX - LAG_MIN) / 2];
    for (lag, value) in correlation[..max_pitch >> 2].iter_mut().enumerate() {
        *value = dot(&x4, &y4[lag..]);
    }
    let coarse = best_two(&correlation[..max_pitch >> 2], &y4, len >> 2, one);
    for (lag, value) in correlation.iter_mut().enumerate() {
        let near = |best: usize| (lag as i32 - 2 * best as i32).abs() <= 2;
        *value = if near(coarse[0]) || near(coarse[1]) {
            dot(&x[..len >> 1], &y[lag..])
        } else {
            0
        };
    }
    let fine = best_two(&correlation, y, len >> 1, one)[0];
    // Half a step up or down, from the neighbours.
    let mut offset = 0i32;
    if fine > 0 && fine < (max_pitch >> 1) - 1 {
        let [a, b, c] = [fine - 1, fine, fine + 1].map(|at| correlation[at].max(-one) >> 4);
        if 10 * (c - a) > 7 * (b - a) {
            offset = 1;
        } else if 10 * (a - c) > 7 * (b - c) {
            offset = -1;
        }
    }
    let found = 2 * fine as i32 - offset;
    (LAG_MAX as i32 - found).clamp(LAG_MIN as i32, LAG_MAX as i32) as usize
}

/// The power of samples, each cut by six bits: at most 1,024 of them, and
/// so under 2^57.
fn power(x: &[Sound]) -> i64 {
    x.iter().map(|&value| i64::from(value >> 6).pow(2)).sum()
}

/// The square of one step of 16 bits, as `power` counts.
const STEP: i64 = 1 << 12;

/// The root of `part` over `whole`, `part` being no larger.
fn root_of_ratio(part: i64, whole: i64) -> Weight {
    let down = 33 - whole.leading_zeros().min(33);
    let ratio = ((part >> down) << 32) / (whole >> down).max(1);
    ((ratio as u64) << 30).isqrt().min(ONE as u64) as i32
}

/// Fills the newest `n` samples of `memory`, and the 120 behind them that
/// the next frame laps onto, by repeating the last pitch period. `first`
/// says this is the first frame lost; `lpc` is the predictor, fitted then
/// and kept for the frames lost after it.
pub(crate) fn repeat(
    memory: &mut [Sound; HISTORY + OVERLAP],
    n: usize,
    period: usize,
    first: bool,
    lpc: &mut [Tap; ORDER],
) {
    if first {
        // A predictor for the last 1024 samples before the gap.
        let mut windowed = [0i32; MAX_PERIOD];
        windowed.copy_from_slice(&memory[HISTORY - MAX_PERIOD..HISTORY]);
        shrink(&mut windowed, 24);
        for at in 0..OVERLAP {
            windowed[at] = mul(windowed[at], t::WINDOW[at]);
            let last = MAX_PERIOD - 1 - at;
            windowed[last] = mul(windowed[last], t::WINDOW[at]);
        }
        let mut ac = [0i32; ORDER + 1];
        autocorrelation(&windowed, 0, &mut ac);
        steady(&mut ac);
        predictor(&ac, lpc, const { weight(0.001) });
    }

    // The last two periods, whitened.
    let length = (2 * period).min(MAX_PERIOD);
    let mut white = [0i32; MAX_PERIOD];
    let white = &mut white[..length];
    for (at, value) in white.iter_mut().enumerate() {
        let here = HISTORY - length + at;
        *value = hold(i64::from(memory[here]) - predicted(lpc, memory, here));
    }

    // Was the sound falling? Then the copies fall as fast.
    let half = length >> 1;
    let newer = STEP + power(&white[length - half..]);
    let older = STEP + power(&white[length - 2 * half..length - half]);
    let decay = root_of_ratio(newer.min(older), older);

    memory.copy_within(n..HISTORY, 0);
    let from = HISTORY - n;
    let total = n + OVERLAP;
    let mut attenuation = if first {
        decay
    } else {
        mul(decay, const { weight(0.8) })
    };
    let last_period = &white[length - period..];
    let mut copied_power = 0i64;
    let mut j = 0;
    for at in 0..total {
        if j >= period {
            j -= period;
            attenuation = mul(attenuation, decay);
        }
        let source = memory[from - period + j];
        copied_power += i64::from(source >> 6).pow(2);
        memory[from + at] = mul(last_period[j], attenuation);
        j += 1;
    }

    // Back to sound, continuing from the last samples before the gap.
    let mut made_power = 0i64;
    for at in from..from + total {
        let sum = hold(i64::from(memory[at]) + predicted(lpc, memory, at));
        memory[at] = sum;
        made_power += i64::from(sum >> 6).pow(2);
    }
    // Louder than what was copied means the filter rang: quieter, or
    // nothing.
    let made = &mut memory[from..from + total];
    if 5 * copied_power <= made_power {
        made.fill(0);
    } else if copied_power < made_power {
        let ratio = root_of_ratio(copied_power + STEP, made_power + STEP);
        for (at, value) in made.iter_mut().enumerate() {
            let gain = if at < OVERLAP {
                ONE - mul(t::WINDOW[at], ONE - ratio)
            } else {
                ratio
            };
            *value = mul(*value, gain);
        }
    }
}
