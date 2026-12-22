//! What CELT gives for a frame that was lost.
//!
//! - **The first lost frames** repeat the last pitch period of the sound
//!   before the gap: the past output is whitened by a predictor fitted to
//!   it, its last period is copied on, a little quieter each time round,
//!   and the predictor's inverse turns it back into sound.
//! - **A long gap, a hybrid frame, or a loss right at the start** gives
//!   noise shaped by the last frame's band energies, falling towards the
//!   background's.
//!
//! This is the reference decoder's concealment. It works in floating
//! point, and it picks a pitch by a search, so its output is close to the
//! reference's, not equal.

use super::tables as t;
use super::{HISTORY, OVERLAP};

/// A coefficient of the predictor.
pub(crate) type Tap = f32;
/// The predictor's order.
pub(crate) const ORDER: usize = 24;
/// As far back as a pitch period is looked for and copied from.
const MAX_PERIOD: usize = 1024;
const LAG_MAX: usize = 720;
const LAG_MIN: usize = 100;

/// `x` against itself moved by 0 to `lags` samples.
fn autocorrelation(x: &[f32], out: &mut [f32]) {
    for (lag, value) in out.iter_mut().enumerate() {
        *value = x[lag..].iter().zip(x).map(|(&a, &b)| a * b).sum();
    }
}

/// A predictor from an autocorrelation, by the Levinson-Durbin recursion.
fn predictor(lpc: &mut [f32], ac: &[f32]) {
    lpc.fill(0.0);
    let mut error = ac[0];
    if ac[0] <= 1e-10 {
        return;
    }
    for i in 0..lpc.len() {
        let mut sum = ac[i + 1];
        for j in 0..i {
            sum += lpc[j] * ac[i - j];
        }
        let reflection = -sum / error;
        lpc[i] = reflection;
        for j in 0..(i + 1) >> 1 {
            let (low, high) = (lpc[j], lpc[i - 1 - j]);
            lpc[j] = low + reflection * high;
            lpc[i - 1 - j] = high + reflection * low;
        }
        error -= reflection * reflection * error;
        if error <= 0.001 * ac[0] {
            break;
        }
    }
}

/// The best and second best lag by normalised correlation.
fn best_two(correlation: &[f32], y: &[f32], len: usize) -> [usize; 2] {
    let mut best = [0usize, 1];
    let mut best_num = [-1f32; 2];
    let mut best_den = [0f32; 2];
    let mut energy: f32 = 1.0 + y[..len].iter().map(|&value| value * value).sum::<f32>();
    for (lag, &value) in correlation.iter().enumerate() {
        if value > 0.0 {
            // Scaled so that its square neither overflows nor vanishes.
            let scaled = value * 1e-12;
            let num = scaled * scaled;
            if num * best_den[1] > best_num[1] * energy {
                if num * best_den[0] > best_num[0] * energy {
                    best_num[1] = best_num[0];
                    best_den[1] = best_den[0];
                    best[1] = best[0];
                    best_num[0] = num;
                    best_den[0] = energy;
                    best[0] = lag;
                } else {
                    best_num[1] = num;
                    best_den[1] = energy;
                    best[1] = lag;
                }
            }
        }
        energy += y[lag + len] * y[lag + len] - y[lag] * y[lag];
        energy = energy.max(1.0);
    }
    best
}

/// The pitch period of the newest output, in samples at 48 kHz; of two
/// channels, the period of their sum.
pub(crate) fn pitch(memory: &[f32], second: Option<&[f32]>) -> usize {
    // Half the rate, with the spectrum flattened a little.
    const HALF: usize = HISTORY / 2;
    let mut low = [0f32; HALF];
    for memory in core::iter::once(memory).chain(second) {
        for at in 1..HALF {
            low[at] += 0.25 * memory[2 * at - 1] + 0.25 * memory[2 * at + 1] + 0.5 * memory[2 * at];
        }
        low[0] += 0.25 * memory[1] + 0.5 * memory[0];
    }
    let mut ac = [0f32; 5];
    autocorrelation(&low, &mut ac);
    ac[0] *= 1.0001;
    for (lag, value) in ac.iter_mut().enumerate().skip(1) {
        *value -= *value * (0.008 * lag as f32) * (0.008 * lag as f32);
    }
    let mut lpc = [0f32; 4];
    predictor(&mut lpc, &ac);
    let mut widen = 1.0;
    for value in &mut lpc {
        widen *= 0.9;
        *value *= widen;
    }
    let taps = [
        lpc[0] + 0.8,
        lpc[1] + 0.8 * lpc[0],
        lpc[2] + 0.8 * lpc[1],
        lpc[3] + 0.8 * lpc[2],
        0.8 * lpc[3],
    ];
    let mut past = [0f32; 5];
    for value in &mut low {
        let sum = *value
            + taps
                .iter()
                .zip(&past)
                .map(|(&tap, &old)| tap * old)
                .sum::<f32>();
        past.copy_within(0..4, 1);
        past[0] = *value;
        *value = sum;
    }

    // The newest part against everything a lag back: coarsely first, at a
    // quarter of the rate, then around the two best at half the rate.
    let len = HISTORY - LAG_MAX;
    let max_pitch = LAG_MAX - LAG_MIN;
    let x = &low[LAG_MAX / 2..];
    let y = &low[..];
    let mut x4 = [0f32; (HISTORY - LAG_MAX) / 4];
    let mut y4 = [0f32; (HISTORY - LAG_MIN) / 4];
    for (at, value) in x4.iter_mut().enumerate() {
        *value = x[2 * at];
    }
    for (at, value) in y4.iter_mut().enumerate() {
        *value = y[2 * at];
    }
    let mut correlation = [0f32; (LAG_MAX - LAG_MIN) / 2];
    for (lag, value) in correlation[..max_pitch >> 2].iter_mut().enumerate() {
        *value = x4.iter().zip(&y4[lag..]).map(|(&a, &b)| a * b).sum();
    }
    let coarse = best_two(&correlation[..max_pitch >> 2], &y4, len >> 2);
    for (lag, value) in correlation.iter_mut().enumerate() {
        *value = 0.0;
        let near = |best: usize| (lag as i32 - 2 * best as i32).abs() <= 2;
        if !near(coarse[0]) && !near(coarse[1]) {
            continue;
        }
        let sum: f32 = x[..len >> 1]
            .iter()
            .zip(&y[lag..])
            .map(|(&a, &b)| a * b)
            .sum();
        *value = sum.max(-1.0);
    }
    let fine = best_two(&correlation, y, len >> 1)[0];
    // Half a step up or down, from the neighbours.
    let mut offset = 0i32;
    if fine > 0 && fine < (max_pitch >> 1) - 1 {
        let (a, b, c) = (
            correlation[fine - 1],
            correlation[fine],
            correlation[fine + 1],
        );
        if c - a > 0.7 * (b - a) {
            offset = 1;
        } else if a - c > 0.7 * (b - c) {
            offset = -1;
        }
    }
    let found = 2 * fine as i32 - offset;
    (LAG_MAX as i32 - found).clamp(LAG_MIN as i32, LAG_MAX as i32) as usize
}

/// Fills the newest `n` samples of `memory`, and the 120 behind them that
/// the next frame laps onto, by repeating the last pitch period. `first`
/// says this is the first frame lost; `lpc` is the predictor, fitted then
/// and kept for the frames lost after it.
pub(crate) fn repeat(
    memory: &mut [f32; HISTORY + OVERLAP],
    n: usize,
    period: usize,
    first: bool,
    lpc: &mut [f32; ORDER],
) {
    let mut exc = [0f32; MAX_PERIOD + ORDER];
    exc.copy_from_slice(&memory[HISTORY - MAX_PERIOD - ORDER..HISTORY]);
    if first {
        // A predictor for the last 1024 samples before the gap.
        let mut windowed = [0f32; MAX_PERIOD];
        windowed.copy_from_slice(&exc[ORDER..]);
        for at in 0..OVERLAP {
            windowed[at] *= t::WINDOW[at];
            windowed[MAX_PERIOD - 1 - at] *= t::WINDOW[at];
        }
        let mut ac = [0f32; ORDER + 1];
        autocorrelation(&windowed, &mut ac);
        // A noise floor at -40 dB, and a taper that keeps the recursion
        // steady.
        ac[0] *= 1.0001;
        for (lag, value) in ac.iter_mut().enumerate().skip(1) {
            *value -= *value * (0.008 * 0.008) * (lag * lag) as f32;
        }
        predictor(lpc, &ac);
    }
    let fade = if first { 1.0 } else { 0.8 };

    // The last two periods, whitened.
    let length = (2 * period).min(MAX_PERIOD);
    let from = ORDER + MAX_PERIOD - length;
    let mut white = [0f32; MAX_PERIOD];
    for (at, value) in white[..length].iter_mut().enumerate() {
        let here = from + at;
        let mut sum = exc[here];
        for (back, &tap) in lpc.iter().enumerate() {
            sum += tap * exc[here - 1 - back];
        }
        *value = sum;
    }
    exc[from..].copy_from_slice(&white[..length]);
    let exc = &exc[ORDER..];

    // Was the sound falling? Then the copies fall as fast.
    let half = length >> 1;
    let (mut newer, mut older) = (1f32, 1f32);
    for at in 0..half {
        let value = exc[MAX_PERIOD - half + at];
        newer += value * value;
        let value = exc[MAX_PERIOD - 2 * half + at];
        older += value * value;
    }
    let decay = (newer.min(older) / older).sqrt();

    memory.copy_within(n..HISTORY, 0);
    let offset = MAX_PERIOD - period;
    let total = n + OVERLAP;
    let mut attenuation = fade * decay;
    let mut copied_energy = 0f32;
    let mut j = 0;
    for at in 0..total {
        if j >= period {
            j -= period;
            attenuation *= decay;
        }
        memory[HISTORY - n + at] = attenuation * exc[offset + j];
        let source = memory[HISTORY - MAX_PERIOD - n + offset + j];
        copied_energy += source * source;
        j += 1;
    }

    // Back to sound, continuing from the last samples before the gap.
    let mut past = [0f32; ORDER];
    for (back, value) in past.iter_mut().enumerate() {
        *value = memory[HISTORY - n - 1 - back];
    }
    let mut made_energy = 0f32;
    for value in &mut memory[HISTORY - n..HISTORY - n + total] {
        let mut sum = *value;
        for (&tap, &old) in lpc.iter().zip(&past) {
            sum -= tap * old;
        }
        past.copy_within(0..ORDER - 1, 1);
        past[0] = sum;
        *value = sum;
        made_energy += sum * sum;
    }
    // Louder than what was copied means the filter rang: quieter, or
    // nothing. (Written so that a not-a-number fails the test too.)
    let made = &mut memory[HISTORY - n..HISTORY - n + total];
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    if !(copied_energy > 0.2 * made_energy) {
        made.fill(0.0);
    } else if copied_energy < made_energy {
        let ratio = ((copied_energy + 1.0) / (made_energy + 1.0)).sqrt();
        for (at, value) in made.iter_mut().enumerate() {
            *value *= if at < OVERLAP {
                1.0 - t::WINDOW[at] * (1.0 - ratio)
            } else {
                ratio
            };
        }
    }
}
