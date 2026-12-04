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

/// Steps of the grid on which the root search looks for a change of sign,
/// from frequency zero to half the rate, and the angle of one; and the
/// halvings of a step that holds a root before the line through its ends
/// gives the root. The result is Q15, 128 to a step.
const STEPS: usize = 256;
const STEP_ANGLE: f64 = core::f64::consts::PI / STEPS as f64;
const HALVINGS: usize = 4;

/// The cosine of each step of the grid, `cos(pi k / 256)`, as the build
/// image's maths library gives it.
#[allow(clippy::approx_constant)] // Values of the grid, not constants used.
#[rustfmt::skip]
const GRID: [f64; STEPS + 1] = [
    1.0, 0.9999247018391445, 0.9996988186962042, 0.9993223845883495, 0.9987954562051724,
    0.9981181129001492, 0.9972904566786902, 0.996312612182778, 0.9951847266721969,
    0.9939069700023561, 0.99247953459871, 0.99090263542778, 0.989176509964781, 0.9873014181578584,
    0.9852776423889412, 0.9831054874312163, 0.9807852804032304, 0.9783173707196277,
    0.9757021300385286, 0.9729399522055602, 0.970031253194544, 0.9669764710448521,
    0.9637760657954398, 0.9604305194155658, 0.9569403357322088, 0.9533060403541939,
    0.9495281805930367, 0.9456073253805213, 0.9415440651830208, 0.937339011912575,
    0.932992798834739, 0.9285060804732156, 0.9238795325112867, 0.9191138516900578,
    0.9142097557035307, 0.9091679830905224, 0.9039892931234433, 0.8986744656939538,
    0.8932243011955153, 0.8876396204028539, 0.881921264348355, 0.8760700941954066,
    0.8700869911087115, 0.8639728561215868, 0.8577286100002721, 0.8513551931052652,
    0.8448535652497071, 0.8382247055548381, 0.8314696123025452, 0.8245893027850253,
    0.8175848131515837, 0.8104571982525948, 0.8032075314806449, 0.7958369046088836,
    0.7883464276266063, 0.7807372285720945, 0.773010453362737, 0.765167265622459,
    0.7572088465064846, 0.7491363945234594, 0.7409511253549591, 0.7326542716724128,
    0.724247082951467, 0.7157308252838186, 0.7071067811865476, 0.6983762494089729,
    0.6895405447370669, 0.6806009977954531, 0.6715589548470183, 0.6624157775901718,
    0.6531728429537768, 0.6438315428897915, 0.6343932841636455, 0.6248594881423865,
    0.6152315905806268, 0.6055110414043255, 0.5956993044924335, 0.5857978574564389,
    0.5758081914178453, 0.5657318107836132, 0.5555702330196023, 0.5453249884220465,
    0.5349976198870973, 0.5245896826784688, 0.5141027441932217, 0.5035383837257176,
    0.4928981922297841, 0.48218377207912283, 0.4713967368259978, 0.46053871095824,
    0.4496113296546066, 0.4386162385385277, 0.4275550934302822, 0.4164295600976373,
    0.40524131400498986, 0.3939920400610481, 0.38268343236508984, 0.3713171939518376,
    0.3598950365349883, 0.3484186802494345, 0.33688985339222005, 0.325310292162263,
    0.3136817403988916, 0.3020059493192282, 0.29028467725446233, 0.27851968938505306,
    0.2667127574748984, 0.2548656596045146, 0.24298017990326398, 0.23105810828067128,
    0.21910124015686977, 0.20711137619221856, 0.19509032201612833, 0.18303988795514106,
    0.17096188876030136, 0.1588581433338614, 0.14673047445536175, 0.13458070850712622,
    0.12241067519921628, 0.11022220729388318, 0.09801714032956077, 0.08579731234443988,
    0.07356456359966745, 0.06132073630220865, 0.049067674327418126, 0.03680722294135899,
    0.024541228522912264, 0.012271538285719944, 6.123233995736766e-17, -0.012271538285719823,
    -0.024541228522912142, -0.036807222941358866, -0.04906767432741801, -0.06132073630220853,
    -0.07356456359966733, -0.08579731234443976, -0.09801714032956065, -0.11022220729388306,
    -0.12241067519921615, -0.1345807085071261, -0.14673047445536164, -0.15885814333386128,
    -0.17096188876030124, -0.18303988795514092, -0.1950903220161282, -0.20711137619221845,
    -0.21910124015686966, -0.23105810828067114, -0.24298017990326387, -0.2548656596045145,
    -0.2667127574748983, -0.27851968938505295, -0.29028467725446216, -0.3020059493192281,
    -0.3136817403988914, -0.32531029216226287, -0.33688985339221994, -0.3484186802494344,
    -0.35989503653498817, -0.3713171939518375, -0.3826834323650897, -0.393992040061048,
    -0.40524131400498975, -0.416429560097637, -0.42755509343028186, -0.4386162385385274,
    -0.4496113296546067, -0.46053871095824006, -0.4713967368259977, -0.4821837720791227,
    -0.492898192229784, -0.5035383837257175, -0.5141027441932217, -0.5245896826784687,
    -0.534997619887097, -0.5453249884220462, -0.555570233019602, -0.5657318107836132,
    -0.5758081914178453, -0.5857978574564389, -0.5956993044924334, -0.6055110414043254,
    -0.6152315905806267, -0.6248594881423862, -0.6343932841636454, -0.6438315428897913,
    -0.6531728429537765, -0.6624157775901719, -0.6715589548470184, -0.680600997795453,
    -0.6895405447370669, -0.6983762494089728, -0.7071067811865475, -0.7157308252838186,
    -0.7242470829514668, -0.7326542716724127, -0.7409511253549589, -0.7491363945234591,
    -0.7572088465064846, -0.765167265622459, -0.773010453362737, -0.7807372285720945,
    -0.7883464276266062, -0.7958369046088835, -0.8032075314806448, -0.8104571982525947,
    -0.8175848131515836, -0.8245893027850251, -0.8314696123025453, -0.8382247055548381,
    -0.8448535652497071, -0.8513551931052652, -0.857728610000272, -0.8639728561215867,
    -0.8700869911087113, -0.8760700941954065, -0.8819212643483549, -0.8876396204028538,
    -0.8932243011955152, -0.8986744656939539, -0.9039892931234433, -0.9091679830905224,
    -0.9142097557035307, -0.9191138516900578, -0.9238795325112867, -0.9285060804732155,
    -0.9329927988347388, -0.9373390119125748, -0.9415440651830207, -0.9456073253805212,
    -0.9495281805930367, -0.9533060403541939, -0.9569403357322088, -0.9604305194155658,
    -0.9637760657954398, -0.9669764710448521, -0.970031253194544, -0.9729399522055601,
    -0.9757021300385285, -0.9783173707196275, -0.9807852804032304, -0.9831054874312163,
    -0.9852776423889412, -0.9873014181578584, -0.989176509964781, -0.99090263542778,
    -0.99247953459871, -0.9939069700023561, -0.9951847266721968, -0.996312612182778,
    -0.9972904566786902, -0.9981181129001492, -0.9987954562051724, -0.9993223845883495,
    -0.9996988186962042, -0.9999247018391445, -1.0,
];

/// The line spectral frequencies, in Q15, of a predictor `a` (a sample is
/// predicted as the sum of `a[j]` times the sample `j + 1` back). None if
/// the predictor's roots cannot all be found, as for an unstable one.
pub(crate) fn from_predictor(a: &[f64]) -> Option<[i16; MAX_ORDER]> {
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The roots as exactly as f64 finds them: the same polynomials,
    /// a grid four times finer, and halving until the bracket no longer
    /// shrinks.
    fn exact_roots(a: &[f64]) -> Vec<f64> {
        let order = a.len();
        let mut c = [0f64; MAX_ORDER + 2];
        c[0] = 1.0;
        for (to, &from) in c[1..=order].iter_mut().zip(a) {
            *to = -from;
        }
        let (mut p, mut q) = ([0f64; MAX_ORDER + 1], [0f64; MAX_ORDER + 1]);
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
        // Each polynomial straight from its coefficients, in z on the
        // unit circle: the real part of z^-half times it, as a sum of
        // cosines.
        let half = order / 2;
        let value = |poly: &[f64; MAX_ORDER + 1], angle: f64| {
            let mut sum = poly[half];
            for m in 1..=half {
                sum += 2.0 * poly[half - m] * (m as f64 * angle).cos();
            }
            sum
        };
        let mut roots = Vec::new();
        for poly in [&p, &q] {
            const STEPS: usize = 1_024;
            let at = |step: usize| core::f64::consts::PI * step as f64 / STEPS as f64;
            for step in 0..STEPS {
                let (mut low, mut high) = (at(step), at(step + 1));
                let mut low_value = value(poly, low);
                if low_value * value(poly, high) > 0.0 {
                    continue;
                }
                loop {
                    let middle = 0.5 * (low + high);
                    if middle <= low || middle >= high {
                        break;
                    }
                    let middle_value = value(poly, middle);
                    if low_value * middle_value <= 0.0 {
                        high = middle;
                    } else {
                        low = middle;
                        low_value = middle_value;
                    }
                }
                roots.push(0.5 * (low + high) / core::f64::consts::PI);
            }
        }
        roots.sort_by(f64::total_cmp);
        roots
    }

    /// Filters made from frequencies spread at random over the band,
    /// none nearer its neighbour than about 100 Hz at 8 kHz, as the
    /// decoder makes them; the search finds each frequency to a step of
    /// Q15 of the exact one.
    #[test]
    fn the_roots_are_found_to_a_step_of_q15() {
        let mut seed = 3u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let (mut roots, mut off) = (0, 0);
        for order in [10, 16] {
            for _ in 0..2_000 {
                let mut nlsf = [0i16; MAX_ORDER];
                let room = 32_768 - (order as u32 + 1) * 800;
                let mut cuts: Vec<u32> = (0..order).map(|_| next() % room).collect();
                cuts.sort_unstable();
                for (at, cut) in cuts.iter().enumerate() {
                    nlsf[at] = (cut + (at as u32 + 1) * 800) as i16;
                }
                let mut a_q12 = [0i16; MAX_ORDER];
                coefficients(&nlsf[..order], &mut a_q12);
                let a: Vec<f64> = a_q12[..order]
                    .iter()
                    .map(|&value| f64::from(value) / 4096.0)
                    .collect();
                let found = from_predictor(&a).expect("every root found");
                let exact = exact_roots(&a);
                assert_eq!(exact.len(), order);
                for (&got, &want) in found[..order].iter().zip(&exact) {
                    let want = (want * 32_768.0).round().clamp(1.0, 32_767.0) as i16;
                    assert!((got - want).abs() <= 1, "order {order}: {got} for {want}");
                    roots += 1;
                    off += usize::from(got != want);
                }
            }
        }
        println!("{off} of {roots} roots a step off");
    }
}
