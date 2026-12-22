//! The encoder's analysis in floating point: what it finds out about a
//! frame of speech, and how it weighs one pulse against another.
//! `analysis_fixed.rs` holds the same names in whole numbers.

use super::encode::{contour_offset, Pitch, FLOOR_Q7, LTP_TAPS, SUBFRAMES};
use super::nlsf::GRID;
use super::tables as t;
use super::{Band, MAX_FRAME, MAX_MEMORY, MAX_ORDER};

/// A sample of the input.
pub(super) type Sample = f32;
/// A sample of what the short-term filter leaves of the input.
pub(super) type Residual = f32;
/// A sum of squares.
pub(super) type Power = f32;
/// The base-2 log of the quantiser's step.
pub(super) type Step = f32;
/// Bits a frame of 20 ms takes in the mean.
pub(super) type Target = f32;
/// How far an output sample was from the input's.
pub(super) type Miss = f32;
/// What choices of pulses cost, in steps squared.
pub(super) type Cost = f32;
/// A coefficient of a predictor.
#[cfg(test)]
pub(super) type Tap = f64;
/// How much an error in a frequency counts, and errors so weighed.
pub(super) type Closeness = f32;
pub(super) type Distance = f32;

pub(super) const SILENCE: f32 = 0.0;
pub(super) const START: Step = 0.5;
pub(super) const DOUBLE: Step = 1.0;
/// How much coarser a frame's low-rate copy is quantised than the frame:
/// the base-2 log of the step's growth.
pub(super) const COPY_COARSER: Step = 1.5;
/// How much of the signal's shape the quantising noise takes: 0 leaves it
/// white, 1 gives it the shape whole. More of it brings the coded
/// spectrum nearer the input's and the waveform further from it.
const SHAPE: f32 = 0.9;
/// What a pulse must gain over the next smaller one, as a part of a step
/// squared, to be chosen: a smaller pulse costs fewer bits, which a finer
/// step uses better.
const DEAD_ZONE: f32 = 0.3;
/// How fast the quantiser's step follows the bits made: its logarithm
/// moves by this for a frame of twice the bits asked.
const FOLLOW: f32 = 0.05;
/// The part of a frame's residual that a repetition must explain for the
/// frame to be coded as voiced.
const VOICING: f32 = 0.2;
/// A choice not offered costs this.
pub(super) const NEVER: Cost = f32::INFINITY;
pub(super) const FREE: Cost = 0.0;
pub(super) const FARTHEST: Distance = f32::MAX;

pub(super) fn sample(value: i16) -> Sample {
    f32::from(value)
}
pub(super) fn power(x: &[Sample]) -> Power {
    x.iter().map(|&value| value * value).sum()
}
/// The power of what the filter left.
pub(super) fn left_power(x: &[Residual]) -> Power {
    x.iter().map(|&value| value * value).sum()
}
/// Whether there is anything in `samples` of this power: more than next to
/// nothing.
pub(super) fn is_active(power: Power, samples: usize) -> bool {
    power / samples as f32 > 100.0
}
/// Whether the filters foresaw most of a frame, of which they left `left`.
pub(super) fn is_foreseen(power: Power, samples: usize, left: &[Power; SUBFRAMES]) -> bool {
    power / samples as f32 * samples as f32 > FORESEEN * left.iter().sum::<f32>()
}

pub(super) fn target(bitrate: u32) -> Target {
    bitrate as f32 / 50.0
}
/// Whether the bits asked for are `least` a second or more.
pub(super) fn affords(target: Target, least: u32) -> bool {
    target * 50.0 >= least as f32
}
/// The step after a packet of `used` bytes for `milliseconds`: it moves by
/// how far the packet was from the bits asked. A packet weighs in as the
/// time it covers.
pub(super) fn follow(step: Step, used: usize, target: Target, milliseconds: u32) -> Step {
    let weight = milliseconds as f32 / 20.0;
    let over = (8 * used) as f32 / (target * weight) - 1.0;
    (step + FOLLOW * weight * over).clamp(-3.0, 4.0)
}

/// The index of the gain nearest to the size of what the filters leave of
/// a quarter, times two to the `step`.
pub(super) fn gain_index(left: Power, subframe: usize, step: Step) -> i32 {
    let rms = (left / subframe as f32).sqrt().max(1.0);
    let wanted_q16 = rms * step.exp2() * 65_536.0;
    // 64 steps over the logarithm.
    let log_q7 = 128.0 * wanted_q16.max(1.0).log2();
    ((log_q7 - FLOOR_Q7 as f32) * 63.0 / 1834.0).round() as i32
}

/// What the short-term filter leaves of the input, from the first sample
/// that has a whole filter's length before it.
pub(super) fn whiten(input: &[Sample], a_q12: &[i16], residual: &mut [Residual]) {
    for (at, left) in residual.iter_mut().enumerate().skip(a_q12.len()) {
        let mut predicted = 0.0;
        for (back, &coefficient) in a_q12.iter().enumerate() {
            predicted += f32::from(coefficient) * input[at - 1 - back];
        }
        *left = input[at] - predicted * (1.0 / 4096.0);
    }
}

/// How much an error counts in a frequency so far from the ones below and
/// above it: more where frequencies lie close together.
pub(super) fn closeness(below: i32, above: i32) -> Closeness {
    1.0 / below.max(1) as f32 + 1.0 / above.max(1) as f32
}
pub(super) fn distance(difference: i32, closeness: Closeness) -> Distance {
    let difference = difference as f32;
    closeness * difference * difference
}

/// What the quantiser weighs its choices with in one quarter of a frame.
///
/// The noise is given the signal's own shape, flattened: each sample's aim
/// is moved by what the filter, widened, makes of the errors before it.
/// Without this the errors come back through the filter as something more
/// to quantise, and at a low rate that feeds itself.
pub(super) struct Shaper {
    /// The decoder gives a sample as its state times the gain over 2^30;
    /// so this is the state each input sample asks for, and back.
    to_state: f64,
    from_state: f64,
    /// The newest error is the last to be known, so its term is added
    /// last: `newest` for it, and `older` for the 15 before it, which the
    /// processor sums while that one is still made.
    newest: f32,
    older: [f32; MAX_ORDER],
}

impl Shaper {
    pub(super) fn new(a_q12: &[i16], gain_q16: i32) -> Self {
        let to_state = (1u64 << 30) as f64 / f64::from(gain_q16);
        let mut shape = [0f32; MAX_ORDER];
        let mut widen = to_state as f32 / 4096.0;
        for (to, &coefficient) in shape.iter_mut().zip(a_q12) {
            widen *= SHAPE;
            *to = f32::from(coefficient) * widen;
        }
        let mut older = [0f32; MAX_ORDER];
        older[..MAX_ORDER - 1].copy_from_slice(&shape[1..]);
        Self {
            to_state,
            from_state: f64::from(gain_q16) / (1u64 << 30) as f64,
            newest: shape[0],
            older,
        }
    }
    /// Errors from the quarter before, as this quarter counts them: here
    /// they are always in steps of the output.
    pub(super) fn enter(&self, _errors: &mut [Miss], _first: bool, _rescale_q16: i32) {}
    /// The state that gives a sample of the input.
    #[inline(always)]
    pub(super) fn aim(&self, pcm: i16) -> f64 {
        f64::from(pcm) * self.to_state
    }
    /// The aim moved by the errors before it, the newest first; one more
    /// is read than counts. A filter shorter than `MAX_ORDER` ends in
    /// zeros here, which whole lanes of a wide processor do not notice.
    #[inline(always)]
    pub(super) fn wanted<const ORDER: usize>(&self, aim: f64, errors: &[Miss]) -> i64 {
        let shaped = dot(&self.older, &errors[1..1 + MAX_ORDER]) + self.newest * errors[0];
        aim as i64 + shaped as i64
    }
    #[inline(always)]
    pub(super) fn miss(&self, state: i32, pcm: i16, _aim: f64) -> Miss {
        (f64::from(state) * self.from_state) as f32 - f32::from(pcm)
    }
}

/// The cost of a way that goes on with a pulse whose level lies
/// `distance` (2^14 to a step) from what was wanted: the distance squared,
/// and the pulse's bits, which it must earn.
#[inline(always)]
pub(super) fn cost(before: Cost, distance: i32, pulse: i32) -> Cost {
    let distance = distance as f32 * (1.0 / 16_384.0);
    before + distance * distance + DEAD_ZONE * pulse.abs() as f32
}
/// The costs of the ways kept, as they are carried on.
#[inline(always)]
pub(super) fn carry_on(cost: Cost, _least: Cost) -> Cost {
    cost
}

/// What tells speech from the noise of the line: the power of the lower
/// and of the upper half of the band, each against a floor that follows
/// the noise.
///
/// A floor falls to a quieter frame within a few frames, and rises
/// slowly: by a twelfth of a dB a frame under what is taken for noise,
/// and by a tenth of that under what is taken for speech, so that noise
/// which grows louder is noise again after some seconds. Only in the
/// first half second does it rise fast, to find the line's noise. After
/// a frame that the filters foresaw most of, a floor does not rise under
/// speech at all: a tone or music, however steady, is not taken for
/// noise, since noise is what cannot be foreseen.
#[derive(Clone, Copy)]
pub(super) struct Ear {
    floor: [f32; 2],
    frames: u32,
}

impl Default for Ear {
    fn default() -> Self {
        Self {
            floor: [LEAST_FLOOR; 2],
            frames: 0,
        }
    }
}

/// A frame is foreseen if its power is this many times what the filters
/// leave of it.
const FORESEEN: f32 = 4.0;
/// How far over its floor a half of the band is speech, in power.
const OVER_FLOOR: f32 = 4.0;
/// The least a floor is: a frame under four times this in both halves
/// is a pause on any line.
const LEAST_FLOOR: f32 = 25.0;

impl Ear {
    pub(super) fn hears_speech(&mut self, frame: &[Sample], foreseen: bool) -> bool {
        // The two halves of the band, by sums and differences of pairs.
        let (mut low, mut high) = (0f32, 0f32);
        for pair in frame.chunks_exact(2) {
            let (sum, difference) = (pair[0] + pair[1], pair[0] - pair[1]);
            low += sum * sum;
            high += difference * difference;
        }
        let scale = 0.5 / frame.len() as f32;
        let power = [low * scale, high * scale];
        // In the first half second the floors rise fast, to find the
        // line's noise wherever it is.
        let rise = if self.frames < 25 { 2.0 } else { 1.002 };
        self.frames = self.frames.saturating_add(1);
        let mut speech = false;
        for (floor, power) in self.floor.iter_mut().zip(power) {
            if power < *floor {
                *floor += 0.25 * (power - *floor);
            } else if power < OVER_FLOOR * *floor {
                *floor *= 1.02;
            } else {
                if !foreseen {
                    *floor *= rise;
                }
                speech = true;
            }
            *floor = floor.max(LEAST_FLOOR);
        }
        speech
    }
}

/// The line spectral frequencies of a short-term filter for `signal`.
pub(super) fn frequencies(signal: &[Sample], order: usize) -> [i16; MAX_ORDER] {
    nlsf_of(&predictor(signal, order)[..order])
}

/// A predictor for `signal`: by the autocorrelation of its windowed
/// samples.
fn predictor(signal: &[Sample], order: usize) -> [f64; MAX_ORDER] {
    let n = signal.len();
    let mut windowed = [0f32; MAX_FRAME + MAX_FRAME / 4];
    let rise = n / 5;
    let fall = n / 10;
    for (at, (to, &from)) in windowed.iter_mut().zip(signal).enumerate() {
        let weight = if at < rise {
            (core::f32::consts::FRAC_PI_2 * (at as f32 + 0.5) / rise as f32).sin()
        } else if at >= n - fall {
            (core::f32::consts::FRAC_PI_2 * ((n - at) as f32 - 0.5) / fall as f32).sin()
        } else {
            1.0
        };
        *to = from * weight;
    }
    let mut wide = [0f64; MAX_FRAME + MAX_FRAME / 4];
    for (to, &from) in wide.iter_mut().zip(&windowed[..n]) {
        *to = f64::from(from);
    }
    let mut ac = [0f64; MAX_ORDER + 1];
    if order == 10 {
        ac[..11].copy_from_slice(&autocorrelation::<11>(&wide[..n]));
    } else {
        ac = autocorrelation::<{ MAX_ORDER + 1 }>(&wide[..n]);
    }
    // A noise floor, and a taper over the lags, keep the filter tame.
    ac[0] = ac[0] * 1.0001 + 1.0;
    for (lag, value) in ac[..=order].iter_mut().enumerate().skip(1) {
        *value *= 1.0 - 6e-5 * (lag * lag) as f64;
    }
    let mut a = [0f64; MAX_ORDER];
    let mut error = ac[0];
    for i in 0..order {
        let mut sum = ac[i + 1];
        for j in 0..i {
            sum -= a[j] * ac[i - j];
        }
        let reflection = sum / error;
        a[i] = reflection;
        for j in 0..(i + 1) >> 1 {
            let (low, high) = (a[j], a[i - 1 - j]);
            a[j] = low - reflection * high;
            if j != i - 1 - j {
                a[i - 1 - j] = high - reflection * low;
            }
        }
        error *= 1.0 - reflection * reflection;
        if error <= 1e-9 * ac[0] {
            break;
        }
    }
    a
}

/// The autocorrelation of `signal` at lags 0 to `LAGS - 1`, in one pass
/// over the samples: the sums of all lags go on side by side, and none
/// waits long on its own last addition. Each lag's products are added in
/// the order of the samples, starting from -0.0 as `Iterator::sum` does.
fn autocorrelation<const LAGS: usize>(signal: &[f64]) -> [f64; LAGS] {
    let mut ac = [-0.0f64; LAGS];
    let (first, rest) = signal.split_at((LAGS - 1).min(signal.len()));
    for (at, &newest) in first.iter().enumerate() {
        for (lag, sum) in ac[..=at].iter_mut().enumerate() {
            *sum += newest * signal[at - lag];
        }
    }
    for (at, &newest) in rest.iter().enumerate() {
        let past: &[f64; LAGS] = signal[at..at + LAGS].try_into().unwrap();
        for (lag, sum) in ac.iter_mut().enumerate() {
            *sum += newest * past[LAGS - 1 - lag];
        }
    }
    ac
}

/// The frequencies of a predictor; of a slightly widened one if its roots
/// are not found, and evenly spread ones if nothing helps.
fn nlsf_of(a: &[f64]) -> [i16; MAX_ORDER] {
    let order = a.len();
    let mut widened = [0f64; MAX_ORDER];
    widened[..order].copy_from_slice(a);
    for _ in 0..8 {
        if let Some(nlsf) = from_predictor(&widened[..order]) {
            return nlsf;
        }
        let mut chirp = 1.0;
        for value in &mut widened[..order] {
            chirp *= 0.98;
            *value *= chirp;
        }
    }
    let mut flat = [0i16; MAX_ORDER];
    for (at, value) in flat[..order].iter_mut().enumerate() {
        *value = ((at + 1) * 32_768 / (order + 1)) as i16;
    }
    flat
}

/// Steps of the grid on which the root search looks for a change of sign,
/// from frequency zero to half the rate, and the angle of one; and the
/// halvings of a step that holds a root before the line through its ends
/// gives the root. The result is Q15, 128 to a step.
const STEPS: usize = 256;
const STEP_ANGLE: f64 = core::f64::consts::PI / STEPS as f64;
const HALVINGS: usize = 4;

/// A coefficient from its value.
#[cfg(test)]
pub(super) fn tap(value: f64) -> Tap {
    value
}

/// The line spectral frequencies, in Q15, of a predictor `a` (a sample is
/// predicted as the sum of `a[j]` times the sample `j + 1` back). None if
/// the predictor's roots cannot all be found, as for an unstable one.
pub(super) fn from_predictor(a: &[f64]) -> Option<[i16; MAX_ORDER]> {
    const _: () = assert!(GRID.len() == STEPS + 1);
    let order = a.len();
    let half = order / 2;
    // The filter 1 - sum a z^-j, and its two mirror sums; a root at the
    // edge is divided out of each, which leaves two symmetric halves.
    let mut c = [0f64; MAX_ORDER + 2];
    c[0] = 1.0;
    for (to, &from) in c[1..=order].iter_mut().zip(a) {
        *to = -from;
    }
    let mut p = [0f64; MAX_ORDER + 1];
    let mut q = [0f64; MAX_ORDER + 1];
    for k in 0..=order {
        let sum = c[k] + c[order + 1 - k];
        let difference = c[k] - c[order + 1 - k];
        p[k] = if k == 0 { sum } else { sum - p[k - 1] };
        q[k] = if k == 0 {
            difference
        } else {
            difference + q[k - 1]
        };
    }
    // Each as a sum of Chebyshev polynomials in the cosine of the
    // frequency.
    let series = |poly: &[f64; MAX_ORDER + 1]| {
        let mut g = [0f64; MAX_ORDER / 2 + 1];
        g[0] = poly[half];
        for m in 1..=half {
            g[m] = 2.0 * poly[half - m];
        }
        g
    };
    let series = [series(&p), series(&q)];
    let value = |which: usize, x: f64| {
        let g = &series[which];
        let (mut b1, mut b2) = (0f64, 0f64);
        for m in (1..=half).rev() {
            let b0 = g[m] + 2.0 * x * b1 - b2;
            b2 = b1;
            b1 = b0;
        }
        g[0] + x * b1 - b2
    };

    // The roots of the two take turns from frequency zero up. Each is
    // found in the angle: at `angle` past the start of a step of the grid,
    // the cosine is the start's turned by that angle, whose own cosine and
    // sine short series give to the precision of f64 over a step.
    let mut nlsf = [0i16; MAX_ORDER];
    let mut found = 0;
    let mut which = 0;
    let mut low_angle = 0.0;
    let mut low_value = value(which, GRID[0]);
    let mut step = 1;
    while step <= STEPS && found < order {
        let high_value = value(which, GRID[step]);
        if low_value * high_value <= 0.0 && low_value != high_value {
            // A root in this step: halved a few times, by selects and not
            // by a branch on the sign, which the processor could not
            // foresee; then the line through what is left. The sine of
            // the step's start is the cosine a quarter turn away.
            let (start_cos, start_sin) = (GRID[step - 1], GRID[(step - 1).abs_diff(STEPS / 2)]);
            let turned = |angle: f64| {
                let square = angle * angle;
                let cos = 1.0 - square * (0.5 - square * (1.0 / 24.0));
                let sin = angle * (1.0 - square * (1.0 / 6.0 - square * (1.0 / 120.0)));
                start_cos * cos - start_sin * sin
            };
            let (mut a_angle, mut a_v) = (low_angle, low_value);
            let (mut b_angle, mut b_v) = (STEP_ANGLE, high_value);
            for _ in 0..HALVINGS {
                let middle = 0.5 * (a_angle + b_angle);
                let middle_value = value(which, turned(middle));
                let below = a_v * middle_value <= 0.0;
                b_angle = if below { middle } else { b_angle };
                b_v = if below { middle_value } else { b_v };
                a_angle = if below { a_angle } else { middle };
                a_v = if below { a_v } else { middle_value };
            }
            let angle = if a_v == b_v {
                0.5 * (a_angle + b_angle)
            } else {
                a_angle + (b_angle - a_angle) * a_v / (a_v - b_v)
            };
            // In Q15 of half the rate, a step of the grid is 128.
            let q15 = (step - 1) as f64 * 128.0 + angle * (32_768.0 / core::f64::consts::PI);
            nlsf[found] = q15.round().clamp(1.0, 32_767.0) as i16;
            found += 1;
            // The other polynomial's next root lies beyond this one,
            // maybe in the same step.
            which ^= 1;
            low_angle = angle;
            low_value = value(which, turned(angle));
        } else {
            low_angle = 0.0;
            low_value = high_value;
            step += 1;
        }
    }
    (found == order).then_some(nlsf)
}

/// The sum of the products of two runs of samples, in eight parts side
/// by side.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    let (a_wide, a_rest) = a.split_at(a.len() & !7);
    let (b_wide, b_rest) = b.split_at(a_wide.len());
    for (x, y) in a_wide.chunks_exact(8).zip(b_wide.chunks_exact(8)) {
        for lane in 0..8 {
            sums[lane] += x[lane] * y[lane];
        }
    }
    let mut sum = sums.iter().sum::<f32>();
    for (&x, &y) in a_rest.iter().zip(b_rest) {
        sum += x * y;
    }
    sum
}

/// How well the `len` samples at `from` repeat what lies `lag` before
/// them: the part of their power the repetition explains, times that
/// power.
fn repeats(signal: &[f32], from: usize, len: usize, lag: usize) -> f32 {
    let target = &signal[from..from + len];
    let past = &signal[from - lag..from - lag + len];
    let cross = dot(target, past);
    if cross <= 0.0 {
        0.0
    } else {
        cross * cross / (dot(past, past) + 1.0)
    }
}

/// Looks for a pitch in the frame's residual: the lag at which it repeats
/// best, how the lag drifts over the frame's quarters, and the long-term
/// filter for each quarter. None for a frame that does not repeat.
pub(super) fn pitch(
    residual: &[Residual],
    band: &Band,
    memory: usize,
    subframes: usize,
) -> Option<Pitch> {
    let subframe = 5 * band.khz;
    let frame = subframes * subframe;
    // The decoder keeps a lag within these; the long-term filter reads
    // two samples to either side of it.
    let (lowest, highest) = (2 * band.khz, 18 * band.khz);
    let energy = dot(
        &residual[memory..memory + frame],
        &residual[memory..memory + frame],
    ) + 1.0;

    // Coarsely first, for the frame as a whole, at 4 kHz: each sample the
    // mean of two or four.
    let thin = band.khz / 4;
    let mut thinned = [0f32; (MAX_MEMORY + MAX_FRAME) / 2];
    let count = (memory + frame) / thin;
    for (to, from) in thinned[..count].iter_mut().zip(residual.chunks_exact(thin)) {
        *to = from.iter().sum::<f32>();
    }
    let mut coarse = (0f32, lowest);
    for lag in lowest / thin..=highest / thin {
        let value = repeats(&thinned, memory / thin, frame / thin, lag);
        if value > coarse.0 {
            coarse = (value, lag * thin);
        }
    }

    // Around it, each quarter against each lag near by; then the lag and
    // contour under which the quarters together repeat best.
    const NEAR: usize = 12;
    let first = coarse.1.saturating_sub(NEAR).max(lowest);
    let last = (coarse.1 + NEAR).min(highest);
    let mut scores = [[0f32; 2 * NEAR + 1]; SUBFRAMES];
    let scores = &mut scores[..subframes];
    for (k, row) in scores.iter_mut().enumerate() {
        for (lag, value) in (first..=last).zip(row.iter_mut()) {
            *value = repeats(residual, memory + k * subframe, subframe, lag);
        }
    }
    let contours = match (band.khz == 8, subframes == SUBFRAMES) {
        (true, true) => 11,
        (true, false) => 3,
        (false, true) => 34,
        (false, false) => 12,
    };
    // The lag must fit its code: 32 coarse steps of half the rate in kHz.
    let most = lowest + 32 * (band.khz / 2) - 1;
    let mut best = (0f32, coarse.1.min(most), 0usize);
    for lag in first..=last.min(most) {
        'contour: for contour in 0..contours {
            let mut total = 0.0;
            for (k, row) in scores.iter().enumerate() {
                let at = lag as i32 + contour_offset(band, subframes, k, contour);
                if at < first as i32 || at > last as i32 {
                    continue 'contour;
                }
                total += row[at as usize - first];
            }
            // A flat contour wins a near tie: it costs fewest bits.
            if total > best.0 * 1.001 {
                best = (total, lag, contour);
            }
        }
    }
    let (found, lag, contour) = best;
    // How much of the frame the repetition explains.
    if found / energy < VOICING {
        return None;
    }

    // For each quarter, and each of the three books, the filter that
    // leaves least.
    let books: [&[[i8; LTP_TAPS]]; 3] = [
        &t::LTP_FILTER_0_Q7,
        &t::LTP_FILTER_1_Q7,
        &t::LTP_FILTER_2_Q7,
    ];
    let mut picks = [[0u8; SUBFRAMES]; 3];
    let mut lefts = [[0f32; SUBFRAMES]; 3];
    for k in 0..subframes {
        let from = memory + k * subframe;
        let lag = (lag as i32 + contour_offset(band, subframes, k, contour)) as usize;
        let target = &residual[from..from + subframe];
        // The five samples around one lag back, for every sample.
        let past = |tap: usize| &residual[from + 2 - lag - tap..][..subframe];
        let own = dot(target, target);
        let mut cross = [0f32; LTP_TAPS];
        let mut matrix = [[0f32; LTP_TAPS]; LTP_TAPS];
        #[allow(clippy::needless_range_loop)] // A matrix filled on both sides.
        for i in 0..LTP_TAPS {
            cross[i] = dot(target, past(i));
            for j in i..LTP_TAPS {
                let value = dot(past(i), past(j));
                matrix[i][j] = value;
                matrix[j][i] = value;
            }
        }
        for (book, filters) in books.iter().enumerate() {
            let mut least = f32::MAX;
            for (index, filter) in filters.iter().enumerate() {
                let b = filter.map(|tap| f32::from(tap) * (1.0 / 128.0));
                let mut left = own;
                for i in 0..LTP_TAPS {
                    left -= 2.0 * b[i] * cross[i];
                    for j in 0..LTP_TAPS {
                        left += b[i] * b[j] * matrix[i][j];
                    }
                }
                if left < least {
                    least = left;
                    picks[book][k] = index as u8;
                }
            }
            lefts[book][k] = least.max(0.0);
        }
    }
    let total = |book: usize| lefts[book].iter().sum::<f32>();
    let book = (0..3)
        .min_by(|&a, &b| total(a).total_cmp(&total(b)))
        .unwrap_or(0);
    Some(Pitch {
        lag,
        contour: contour as u8,
        book: book as u8,
        vectors: picks[book],
        left: lefts[book],
    })
}
