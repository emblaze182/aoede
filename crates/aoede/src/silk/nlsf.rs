//! The short-term filter of a frame: from the indices to normalised line
//! spectral frequencies and from those to prediction coefficients
//! (RFC 6716, sections 4.2.7.5.2 to 4.2.7.5.8).

use super::math::{inverse_q, mla_w16, mul_high, mul_w32, round_shift, round_shift64, saturate16};
use super::tables as t;
use super::MAX_ORDER;

/// A codebook for the line spectral frequencies of one filter order.
pub(crate) struct Book {
    pub order: usize,
    step_q16: i32,
    cb1_q8: &'static [u8],
    weight_q9: &'static [i16],
    pub cb1_icdf: &'static [u8],
    prediction_q8: &'static [u8],
    select: &'static [u8],
    pub cb2_icdf: &'static [u8],
    /// Least distance between neighbours, and to both ends.
    min_distance_q15: &'static [i16],
}

/// Narrow and medium band: ten coefficients.
pub(crate) static NARROW: Book = Book {
    order: 10,
    step_q16: 11_796,
    cb1_q8: &t::NLSF_CB1_NB_Q8,
    weight_q9: &t::NLSF_CB1_WEIGHT_NB_Q9,
    cb1_icdf: &t::NLSF_CB1_ICDF_NB,
    prediction_q8: &t::NLSF_PRED_NB_Q8,
    select: &t::NLSF_CB2_SELECT_NB,
    cb2_icdf: &t::NLSF_CB2_ICDF_NB,
    min_distance_q15: &t::NLSF_DELTA_MIN_NB_Q15,
};

/// Wide band: sixteen coefficients.
pub(crate) static WIDE: Book = Book {
    order: 16,
    step_q16: 9_830,
    cb1_q8: &t::NLSF_CB1_WB_Q8,
    weight_q9: &t::NLSF_CB1_WEIGHT_WB_Q9,
    cb1_icdf: &t::NLSF_CB1_ICDF_WB,
    prediction_q8: &t::NLSF_PRED_WB_Q8,
    select: &t::NLSF_CB2_SELECT_WB,
    cb2_icdf: &t::NLSF_CB2_ICDF_WB,
    min_distance_q15: &t::NLSF_DELTA_MIN_WB_Q15,
};

/// What a first-stage vector picks for each coefficient: where its
/// residual's table starts, and how much of the next residual it predicts.
pub(crate) struct Choice {
    pub tables: [u8; MAX_ORDER],
    pub prediction_q8: [u8; MAX_ORDER],
}

impl Book {
    pub(crate) fn choice(&self, first: usize) -> Choice {
        let mut choice = Choice {
            tables: [0; MAX_ORDER],
            prediction_q8: [0; MAX_ORDER],
        };
        let row = &self.select[first * self.order / 2..][..self.order / 2];
        for (pair, &entry) in row.iter().enumerate() {
            let at = 2 * pair;
            let entry = usize::from(entry);
            choice.tables[at] = (((entry >> 1) & 7) * 9) as u8;
            choice.tables[at + 1] = (((entry >> 5) & 7) * 9) as u8;
            choice.prediction_q8[at] = self.prediction_q8[at + (entry & 1) * (self.order - 1)];
            choice.prediction_q8[at + 1] =
                self.prediction_q8[at + ((entry >> 4) & 1) * (self.order - 1) + 1];
        }
        choice
    }

    /// The frequencies a frame's indices stand for, in Q15, in rising order
    /// and no closer than the book allows.
    pub(crate) fn frequencies(&self, indices: &[i8; MAX_ORDER + 1]) -> [i16; MAX_ORDER] {
        let first = indices[0] as usize;
        let choice = self.choice(first);

        // The residuals, each predicted in part from the one above it.
        let mut residual_q10 = [0i32; MAX_ORDER];
        let mut last = 0i32;
        for at in (0..self.order).rev() {
            let predicted = (i32::from(last as i16) * i32::from(choice.prediction_q8[at])) >> 8;
            let mut level = i32::from(indices[at + 1]) << 10;
            // A tenth of a step towards zero.
            level -= level.signum() * 102;
            last = mla_w16(predicted, level, self.step_q16);
            residual_q10[at] = i32::from(last as i16);
        }

        let mut nlsf = [0i16; MAX_ORDER];
        let base = &self.cb1_q8[first * self.order..][..self.order];
        let weight = &self.weight_q9[first * self.order..][..self.order];
        for at in 0..self.order {
            let value =
                (residual_q10[at] << 14) / i32::from(weight[at]) + (i32::from(base[at]) << 7);
            nlsf[at] = value.clamp(0, 32_767) as i16;
        }
        stabilize(&mut nlsf[..self.order], self.min_distance_q15);
        nlsf
    }
}

/// Moves frequencies apart until each keeps its least distance from its
/// neighbours and from the two ends. `min_distance` has one entry more
/// than `nlsf`.
fn stabilize(nlsf: &mut [i16], min_distance: &[i16]) {
    let order = nlsf.len();
    let distance = |at: usize| i32::from(min_distance[at]);
    for _ in 0..20 {
        // The place that is most too close.
        let mut worst = i32::from(nlsf[0]) - distance(0);
        let mut place = 0;
        for at in 1..order {
            let gap = i32::from(nlsf[at]) - (i32::from(nlsf[at - 1]) + distance(at));
            if gap < worst {
                worst = gap;
                place = at;
            }
        }
        let gap = (1 << 15) - (i32::from(nlsf[order - 1]) + distance(order));
        if gap < worst {
            worst = gap;
            place = order;
        }
        if worst >= 0 {
            return;
        }
        if place == 0 {
            nlsf[0] = min_distance[0];
        } else if place == order {
            nlsf[order - 1] = ((1 << 15) - distance(order)) as i16;
        } else {
            // Move the pair apart around its centre, kept where the
            // frequencies below and above still have room.
            let below: i32 = (0..place).map(distance).sum();
            let above: i32 = (place + 1..=order).map(distance).sum();
            let half = distance(place) >> 1;
            let lowest = below + half;
            let highest = (1 << 15) - above - half;
            let middle = round_shift(i32::from(nlsf[place - 1]) + i32::from(nlsf[place]), 1);
            // The reference's limit, which also takes bounds that cross.
            let centre = if lowest > highest {
                middle.clamp(highest, lowest)
            } else {
                middle.clamp(lowest, highest)
            };
            nlsf[place - 1] = (centre as i16).wrapping_sub(half as i16);
            nlsf[place] = nlsf[place - 1].wrapping_add(min_distance[place]);
        }
    }
    // Still not apart: sort, then push up from below and down from above.
    nlsf.sort_unstable();
    nlsf[0] = nlsf[0].max(min_distance[0]);
    for at in 1..order {
        nlsf[at] = nlsf[at].max(nlsf[at - 1].saturating_add(min_distance[at]));
    }
    nlsf[order - 1] = (i32::from(nlsf[order - 1])).min((1 << 15) - distance(order)) as i16;
    for at in (0..order - 1).rev() {
        nlsf[at] = (i32::from(nlsf[at])).min(i32::from(nlsf[at + 1]) - distance(at + 1)) as i16;
    }
}

/// The order the cosines are fed to the polynomials in, which keeps the
/// arithmetic most exact.
const ORDER_10: [u8; 10] = [0, 9, 6, 3, 4, 5, 8, 1, 2, 7];
const ORDER_16: [u8; 16] = [0, 15, 8, 7, 4, 11, 12, 3, 2, 13, 10, 5, 6, 9, 14, 1];

/// One of the two polynomials whose roots are every other frequency, from
/// twice the cosines of those frequencies in Q16.
fn polynomial(out: &mut [i32], cosines: &[i32], offset: usize) {
    let half = out.len() - 1;
    out[0] = 1 << 16;
    out[1] = -cosines[offset];
    for k in 1..half {
        let cosine = i64::from(cosines[2 * k + offset]);
        let product = |value: i32| round_shift64(cosine * i64::from(value), 16) as i32;
        out[k + 1] = (out[k - 1] << 1).wrapping_sub(product(out[k]));
        for n in (2..=k).rev() {
            out[n] = out[n].wrapping_add(out[n - 2].wrapping_sub(product(out[n - 1])));
        }
        out[1] = out[1].wrapping_sub(cosine as i32);
    }
}

/// Prediction coefficients in Q12 from frequencies in Q15. The result is
/// always a stable filter.
pub(crate) fn coefficients(nlsf: &[i16], out: &mut [i16; MAX_ORDER]) {
    let order = nlsf.len();
    let places: &[u8] = if order == 16 { &ORDER_16 } else { &ORDER_10 };

    // Twice the cosine of each frequency, between the table's steps.
    let mut cosines = [0i32; MAX_ORDER];
    for (&value, &place) in nlsf.iter().zip(places) {
        let value = i32::from(value);
        let step = (value >> 8) as usize;
        let fraction = value & 0xFF;
        let low = i32::from(t::LSF_COS_Q12[step]);
        let rise = i32::from(t::LSF_COS_Q12[step + 1]) - low;
        cosines[usize::from(place)] = round_shift((low << 8) + rise * fraction, 4);
    }

    let half = order / 2;
    let mut p = [0i32; MAX_ORDER / 2 + 1];
    let mut q = [0i32; MAX_ORDER / 2 + 1];
    polynomial(&mut p[..=half], &cosines, 0);
    polynomial(&mut q[..=half], &cosines, 1);

    // The filter is half the sum of the two, one of them mirrored: Q17.
    let mut wide = [0i32; MAX_ORDER];
    for k in 0..half {
        let sum = p[k + 1].wrapping_add(p[k]);
        let difference = q[k + 1].wrapping_sub(q[k]);
        wide[k] = difference.wrapping_neg().wrapping_sub(sum);
        wide[order - k - 1] = difference.wrapping_sub(sum);
    }

    fit(&mut out[..order], &mut wide[..order]);
    // Widen the bandwidth a little more each time until the filter's
    // prediction gain is bounded.
    let mut round = 0;
    while round < 16 && !stable(&out[..order]) {
        widen(&mut wide[..order], 65_536 - (2 << round));
        for (short, &long) in out.iter_mut().zip(&wide[..order]) {
            *short = round_shift(long, 5) as i16;
        }
        round += 1;
    }
}

/// Multiplies coefficient `k` by `chirp` to the power `k + 1`.
fn widen(coefficients: &mut [i32], mut chirp_q16: i32) {
    let step = chirp_q16 - 65_536;
    let last = coefficients.len() - 1;
    for value in &mut coefficients[..last] {
        *value = mul_w32(chirp_q16, *value);
        chirp_q16 += round_shift(chirp_q16.wrapping_mul(step), 16);
    }
    coefficients[last] = mul_w32(chirp_q16, coefficients[last]);
}

/// The same on 16-bit coefficients: after a loss, and for concealment.
pub(crate) fn widen16(coefficients: &mut [i16], mut chirp_q16: i32) {
    let step = chirp_q16 - 65_536;
    let Some((last, rest)) = coefficients.split_last_mut() else {
        return;
    };
    for value in rest {
        *value = round_shift(chirp_q16.wrapping_mul(i32::from(*value)), 16) as i16;
        chirp_q16 += round_shift(chirp_q16.wrapping_mul(step), 16);
    }
    *last = round_shift(chirp_q16.wrapping_mul(i32::from(*last)), 16) as i16;
}

/// Brings Q17 coefficients into 16 bits of Q12, widening the bandwidth
/// while the largest does not fit.
fn fit(out: &mut [i16], wide: &mut [i32]) {
    for _ in 0..10 {
        let mut largest = 0;
        let mut place = 0;
        for (at, &value) in wide.iter().enumerate() {
            let magnitude = value.wrapping_abs();
            if magnitude > largest {
                largest = magnitude;
                place = at as i32;
            }
        }
        largest = round_shift(largest, 5);
        if largest <= i32::from(i16::MAX) {
            for (short, &long) in out.iter_mut().zip(wide.iter()) {
                *short = round_shift(long, 5) as i16;
            }
            return;
        }
        largest = largest.min(163_838);
        let chirp = 65_470 - ((largest - 32_767) << 14) / ((largest * (place + 1)) >> 2);
        widen(wide, chirp);
    }
    // Ten rounds were not enough: cut, and keep the cut values.
    for (short, long) in out.iter_mut().zip(wide.iter_mut()) {
        *short = saturate16(round_shift(*long, 5));
        *long = i32::from(*short) << 5;
    }
}

/// Whether a filter is stable with a prediction gain of at most 10,000.
fn stable(coefficients_q12: &[i16]) -> bool {
    inverse_gain_q30(coefficients_q12) != 0
}

/// One over a filter's prediction gain, in Q30, or zero for a filter that
/// is unstable or whose gain is above 10,000: its reflection coefficients,
/// found by stepping the order down, must all stay inside the unit circle.
pub(crate) fn inverse_gain_q30(coefficients_q12: &[i16]) -> i32 {
    const LIMIT_Q24: i32 = 16_773_022;
    const MIN_INVERSE_GAIN_Q30: i32 = 107_374;
    let order = coefficients_q12.len();
    let mut a = [0i32; MAX_ORDER];
    let mut sum = 0i32;
    for (wide, &short) in a.iter_mut().zip(coefficients_q12) {
        sum += i32::from(short);
        *wide = i32::from(short) << 12;
    }
    // A response of one or more at zero frequency is unstable at once.
    if sum >= 4096 {
        return 0;
    }
    let mut inverse_gain_q30 = 1i32 << 30;
    for k in (0..order).rev() {
        if a[k] > LIMIT_Q24 || a[k] < -LIMIT_Q24 {
            return 0;
        }
        let reflection_q31 = -(a[k] << 7);
        let rest_q30 = (1i32 << 30) - mul_high(reflection_q31, reflection_q31);
        inverse_gain_q30 = mul_high(inverse_gain_q30, rest_q30) << 2;
        if inverse_gain_q30 < MIN_INVERSE_GAIN_Q30 {
            return 0;
        }
        if k == 0 {
            break;
        }
        // The filter of one order less.
        let bits = 32 - rest_q30.wrapping_abs().leading_zeros();
        let scale = inverse_q(rest_q30, bits as i32 + 30);
        for n in 0..(k + 1) >> 1 {
            let low = a[n];
            let high = a[k - n - 1];
            let step = |keep: i32, other: i32| -> Option<i32> {
                let cross = round_shift64(i64::from(other) * i64::from(reflection_q31), 31) as i32;
                let value = round_shift64(
                    i64::from(keep.saturating_sub(cross)) * i64::from(scale),
                    bits,
                );
                i32::try_from(value).ok()
            };
            let (Some(new_low), Some(new_high)) = (step(low, high), step(high, low)) else {
                return 0;
            };
            a[n] = new_low;
            a[k - n - 1] = new_high;
        }
    }
    inverse_gain_q30
}

// ---- The encoder's side ----

/// The line spectral frequencies, in Q15, of a predictor `a` (a sample is
/// predicted as the sum of `a[j]` times the sample `j + 1` back). None if
/// the predictor's roots cannot all be found, as for an unstable one.
pub(crate) fn from_predictor(a: &[f64]) -> Option<[i16; MAX_ORDER]> {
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

    // The roots of the two take turns from frequency zero up.
    let mut nlsf = [0i16; MAX_ORDER];
    let mut found = 0;
    let mut which = 0;
    const STEPS: usize = 256;
    let cosine = |step: usize| (core::f64::consts::PI * step as f64 / STEPS as f64).cos();
    let mut low = cosine(0);
    let mut low_value = value(which, low);
    let mut step = 1;
    while step <= STEPS && found < order {
        let high = cosine(step);
        let high_value = value(which, high);
        if low_value * high_value <= 0.0 && low_value != high_value {
            // A root between the two: halved down to it.
            let (mut a_x, mut a_v, mut b_x) = (low, low_value, high);
            for _ in 0..24 {
                let middle = 0.5 * (a_x + b_x);
                let middle_value = value(which, middle);
                if a_v * middle_value <= 0.0 {
                    b_x = middle;
                } else {
                    a_x = middle;
                    a_v = middle_value;
                }
            }
            let root = 0.5 * (a_x + b_x);
            let frequency = root.clamp(-1.0, 1.0).acos() / core::f64::consts::PI;
            nlsf[found] = (frequency * 32_768.0).round().clamp(1.0, 32_767.0) as i16;
            found += 1;
            // The other polynomial's next root lies beyond this one,
            // maybe in the same step.
            which ^= 1;
            low = root;
            low_value = value(which, low);
        } else {
            low = high;
            low_value = high_value;
            step += 1;
        }
    }
    (found == order).then_some(nlsf)
}

impl Book {
    /// The indices that stand for frequencies nearest to `target`: the
    /// best few vectors of the first book are tried, each with the
    /// residuals that bring it closest, and the nearest result is kept.
    pub(crate) fn quantise(&self, target: &[i16], tried: usize) -> [i8; MAX_ORDER + 1] {
        let order = self.order;
        // An error counts more where frequencies lie close together.
        let mut weight = [0f32; MAX_ORDER];
        for at in 0..order {
            let below = if at == 0 {
                0
            } else {
                i32::from(target[at - 1])
            };
            let above = if at + 1 == order {
                32_768
            } else {
                i32::from(target[at + 1])
            };
            let here = i32::from(target[at]);
            weight[at] = 1.0 / (here - below).max(1) as f32 + 1.0 / (above - here).max(1) as f32;
        }
        let error = |nlsf: &[i16]| -> f32 {
            let mut sum = 0.0;
            for at in 0..order {
                let difference = f32::from(nlsf[at]) - f32::from(target[at]);
                sum += weight[at] * difference * difference;
            }
            sum
        };

        // The first book's vectors by their own distance.
        let mut best = [(f32::MAX, 0usize); 16];
        let best = &mut best[..tried.clamp(1, 16)];
        for first in 0..32 {
            let vector = &self.cb1_q8[first * order..][..order];
            let mut sum = 0.0;
            for at in 0..order {
                let difference = f32::from(vector[at]) * 128.0 - f32::from(target[at]);
                sum += weight[at] * difference * difference;
            }
            let mut entry = (sum, first);
            for slot in best.iter_mut() {
                if entry.0 < slot.0 {
                    core::mem::swap(slot, &mut entry);
                }
            }
        }

        let mut chosen = [0i8; MAX_ORDER + 1];
        let mut least = f32::MAX;
        for &(_, first) in best.iter() {
            let mut indices = [0i8; MAX_ORDER + 1];
            indices[0] = first as i8;
            let choice = self.choice(first);
            let vector = &self.cb1_q8[first * order..][..order];
            let scale = &self.weight_q9[first * order..][..order];
            // From the top down, as each residual is predicted from the
            // one above it.
            let mut last = 0i32;
            for at in (0..order).rev() {
                let wanted = ((i32::from(target[at]) - (i32::from(vector[at]) << 7))
                    * i32::from(scale[at]))
                    >> 14;
                let predicted = (i32::from(last as i16) * i32::from(choice.prediction_q8[at])) >> 8;
                let value = |index: i32| {
                    let mut level = index << 10;
                    level -= level.signum() * 102;
                    mla_w16(predicted, level, self.step_q16)
                };
                let step = (self.step_q16 >> 6).max(1);
                let guess = ((wanted - predicted) / step).clamp(-10, 10);
                let mut index = guess;
                let mut nearest = (wanted - value(guess)).abs();
                for candidate in [guess - 1, guess + 1] {
                    if (-10..=10).contains(&candidate) {
                        let distance = (wanted - value(candidate)).abs();
                        if distance < nearest {
                            nearest = distance;
                            index = candidate;
                        }
                    }
                }
                indices[at + 1] = index as i8;
                last = value(index);
            }
            let result = error(&self.frequencies(&indices));
            if result < least {
                least = result;
                chosen = indices;
            }
        }
        chosen
    }
}
