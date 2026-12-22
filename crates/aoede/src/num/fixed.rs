//! The arithmetic of CELT and of the decoder's output in whole numbers,
//! for a processor without floating point. `float.rs` holds the same names
//! in floating point.
//!
//! Every value is 32 bits, products are taken in 64. A type's name says
//! where its point lies:
//!
//! | Type | Bits below the point | Largest |
//! |---|---|---|
//! | `Sound` | 12 | 524,288, sixteen times full scale |
//! | `Shape` | 25 | 64 |
//! | `Weight` | 31 | 1 |
//! | `Energy` | 23 | 128, held to it |
//! | `Wave` | the frame's `Exponent` | what the frame can hold |
//!
//! A spectrum's point is set for each frame: from the energies of its
//! bands follows the most its samples can come to, and with it how many
//! bits may lie below the point. So the transform never overflows, whatever
//! the packet says, and a quiet frame keeps as many bits as a loud one.

pub type Sound = i32;
pub(crate) type Shape = i32;
pub(crate) type Wave = i32;
pub(crate) type Weight = i32;
pub(crate) type Energy = i32;
/// The sum of squares of a shape: twice a shape's bits below the point.
pub(crate) type Power = i64;
/// A factor of any size: `x` times it is `x * mantissa >> shift`.
#[derive(Clone, Copy)]
pub(crate) struct Scale {
    mantissa: i32,
    shift: u32,
}
/// The bits below the point of a frame's spectrum; below zero when it is
/// very loud.
#[derive(Clone, Copy)]
pub(crate) struct Exponent(i32);

const SOUND_BITS: u32 = 12;
const SHAPE_BITS: u32 = 25;
const ENERGY_BITS: u32 = 23;
/// Samples are held to this, four times full scale, so that the sum of
/// two still fits.
const LOUDEST: i64 = 1 << 29;
const HIGHEST: i32 = (1 << 30) - 1;

pub(crate) const ZERO: i32 = 0;
pub(crate) const ONE: Weight = i32::MAX;
pub(crate) const UNIT: Shape = 1 << SHAPE_BITS;
pub(crate) const FULL: Sound = 1 << (15 + SOUND_BITS);
pub(crate) const TINY: Sound = 0;

/// `x` with `bits` below the point, rounded: for the tables, which the
/// compiler works out.
const fn point(x: f64, bits: u32) -> i32 {
    let wide = x * (1u64 << bits) as f64;
    // A cast stops at the ends of the type.
    (if wide < 0.0 { wide - 0.5 } else { wide + 0.5 }) as i32
}
const fn points<const N: usize>(table: &[f32; N], bits: u32) -> [i32; N] {
    let mut out = [0; N];
    let mut at = 0;
    while at < N {
        out[at] = point(table[at] as f64, bits);
        at += 1;
    }
    out
}
pub(crate) const fn weight(x: f64) -> Weight {
    point(x, 31)
}
pub(crate) const fn weights<const N: usize>(table: &[f32; N]) -> [Weight; N] {
    points(table, 31)
}
pub(crate) const fn energy(x: f64) -> Energy {
    point(x, ENERGY_BITS)
}
pub(crate) const fn energies<const N: usize>(table: &[f32; N]) -> [Energy; N] {
    points(table, ENERGY_BITS)
}
pub(crate) const fn power(x: f64) -> Power {
    (x * (1u64 << (2 * SHAPE_BITS)) as f64) as i64
}

#[inline(always)]
pub(crate) fn mul(x: i32, w: Weight) -> i32 {
    ((i64::from(x) * i64::from(w)) >> 31) as i32
}
#[inline(always)]
fn mul_rounded(x: i32, w: Weight) -> i32 {
    ((i64::from(x) * i64::from(w) + (1 << 30)) >> 31) as i32
}
#[inline(always)]
pub(crate) fn mul2(a: i32, wa: Weight, b: i32, wb: Weight) -> i32 {
    ((i64::from(a) * i64::from(wa) + i64::from(b) * i64::from(wb)) >> 31) as i32
}
#[inline(always)]
pub(crate) fn mul2_sub(a: i32, wa: Weight, b: i32, wb: Weight) -> i32 {
    ((i64::from(a) * i64::from(wa) - i64::from(b) * i64::from(wb)) >> 31) as i32
}
#[inline(always)]
pub(crate) fn half(x: i32) -> i32 {
    x >> 1
}
#[inline(always)]
pub(crate) fn add3(x: Sound, w: &[Weight; 3], a: Sound, b: Sound, c: Sound) -> Sound {
    let sum = i64::from(w[0]) * i64::from(a)
        + i64::from(w[1]) * i64::from(b)
        + i64::from(w[2]) * i64::from(c);
    (i64::from(x) + (sum >> 31)).clamp(-LOUDEST, LOUDEST) as i32
}
#[inline(always)]
pub(crate) fn add(a: Sound, b: Sound) -> Sound {
    a.saturating_add(b)
}

// ---- Shapes ----

#[inline(always)]
pub(crate) fn weight_q15(value: i32) -> Weight {
    value << 16
}
#[inline(always)]
pub(crate) fn noise(seed: u32) -> Shape {
    (seed as i32) >> 20
}
pub(crate) const DITHER: Shape = UNIT >> 8;

pub(crate) fn power_of(x: &[Shape]) -> Power {
    1 + x
        .iter()
        .map(|&value| i64::from(value) * i64::from(value))
        .sum::<i64>()
}
#[inline(always)]
pub(crate) fn product(a: Shape, b: Shape) -> Power {
    i64::from(a) * i64::from(b)
}
pub(crate) fn power_times(x: Power, w: Weight) -> Power {
    ((x >> 20) * i64::from(w)) >> 11
}
pub(crate) fn square(w: Weight) -> Power {
    (i64::from(w) * i64::from(w)) >> (62 - 2 * SHAPE_BITS)
}
pub(crate) fn whole_power(x: i32) -> Power {
    i64::from(x)
}

/// One over the root of `power`, which is above zero: a factor between 1
/// and 2 with 30 bits below the point, and the halvings to follow it.
pub(crate) fn inverse_root(power: u64) -> (i32, u32) {
    // power = v 2^(64 - room), with v from a quarter to one, 31 bits.
    let room = power.leading_zeros() & !1;
    let v = ((power << room) >> 33) as u32;
    // A parabola gives the root to 3 %, and each round of Newton's squares
    // the error: 1.5e-3, 3.4e-6, 1.7e-11.
    const Q30: f64 = (1u64 << 30) as f64;
    const C: [u32; 3] = [(2.6 * Q30) as u32, (3.0 * Q30) as u32, (1.4 * Q30) as u32];
    let mul = |a: u32, b: u32, shift: u32| ((u64::from(a) * u64::from(b)) >> shift) as u32;
    let mut r = C[0] - mul(C[1] - mul(C[2], v, 31), v, 31);
    for _ in 0..3 {
        // The square has 29 bits below the point: it may pass 4.
        r = mul(r, (3 << 30) - mul(mul(r, r, 31), v, 30), 31);
    }
    (r.min(i32::MAX as u32) as i32, 32 - room / 2)
}

pub(crate) fn to_length(power: Power, gain: Weight) -> Scale {
    let (root, halvings) = inverse_root(power.max(1) as u64);
    Scale {
        mantissa: mul(root, gain),
        shift: 30 + halvings - SHAPE_BITS,
    }
}
pub(crate) fn root(n: usize) -> Scale {
    let (root, halvings) = inverse_root(n as u64);
    // Shifted down by as many bits as n has, the product fits.
    let bits = n.ilog2() + 1;
    Scale {
        mantissa: ((i64::from(root) * n as i64) >> bits) as i32,
        shift: 30 + halvings - bits,
    }
}
/// `x` over the root of `n`.
pub(crate) fn over_root(x: Shape, n: usize) -> Shape {
    let (mantissa, halvings) = inverse_root(n as u64);
    let shift = 30 + halvings;
    scale(x, Scale { mantissa, shift })
}
#[inline(always)]
pub(crate) fn scale(x: i32, by: Scale) -> i32 {
    ((i64::from(x) * i64::from(by.mantissa)) >> by.shift) as i32
}
#[inline(always)]
pub(crate) fn scale_pulse(pulse: i32, by: Scale) -> Shape {
    scale(pulse, by)
}

const EIGHTH_TURN: Weight = weight(core::f64::consts::FRAC_PI_4);

/// The cosine and sine of `x`, up to an eighth of a turn, by their series.
fn cos_sin(x: Weight) -> (Weight, Weight) {
    const fn one_over(x: u32) -> Weight {
        weight(1.0 / x as f64)
    }
    let z = mul(x, x);
    let step = |rest: Weight, over: Weight| ONE - mul(mul(z, over), rest);
    const COS: [Weight; 5] = [
        one_over(90),
        one_over(56),
        one_over(30),
        one_over(12),
        one_over(2),
    ];
    const SIN: [Weight; 4] = [one_over(72), one_over(42), one_over(20), one_over(6)];
    (
        COS.iter().fold(ONE, |rest, &over| step(rest, over)),
        mul(x, SIN.iter().fold(ONE, |rest, &over| step(rest, over))),
    )
}
/// The sine of `x` quarter turns, `x` from 0 to 1.
pub(crate) fn sine(x: Weight) -> Weight {
    // The angle halved, so that it fits: a quarter turn is 1.57.
    let angle = |x: Weight| mul(x, EIGHTH_TURN) << 1;
    if x <= 1 << 30 {
        cos_sin(angle(x)).1
    } else {
        cos_sin(angle(ONE - x)).0
    }
}
pub(crate) fn spread_turn(len: usize, weight_of_pulses: usize) -> (Weight, Weight) {
    // len is at most 176.
    let gain = i64::from(((len as u32) << 23) / (len + weight_of_pulses) as u32);
    // Half the square of the gain, times a quarter turn.
    let square = ((gain * gain) >> 15) as i32;
    cos_sin(mul(square, EIGHTH_TURN))
}

// ---- Energies ----

#[inline(always)]
pub(crate) fn steps(count: i32) -> Energy {
    count.clamp(-120, 120) << ENERGY_BITS
}
#[inline(always)]
pub(crate) fn bound(x: Energy) -> Energy {
    x.clamp(-HIGHEST, HIGHEST)
}
#[inline(always)]
pub(crate) fn energy_times(x: Energy, count: u32) -> Energy {
    let wide = i64::from(x) * i64::from(count);
    wide.clamp(-i64::from(HIGHEST), i64::from(HIGHEST)) as i32
}
pub(crate) fn fine_step(code: u32, bits: i32) -> Energy {
    ((2 * code as i32 + 1) << (ENERGY_BITS as i32 - 1 - bits)) - (1 << (ENERGY_BITS - 1))
}
pub(crate) fn last_step(code: u32, bits: i32) -> Energy {
    (2 * code as i32 - 1) << (ENERGY_BITS as i32 - 2 - bits)
}

/// Two to the power of `x`: a factor from 1 to 2 with 30 bits below the
/// point, and the doublings to follow it. The curve is the reference's.
fn exp2_parts(x: Energy) -> (i32, i32) {
    const CURVE: [i32; 4] = [
        point(0.999_925_2, 30),
        point(0.695_833_54, 30),
        point(0.226_067_16, 30),
        point(0.078_024_52, 30),
    ];
    let fraction = (x & ((1 << ENERGY_BITS) - 1)) << (31 - ENERGY_BITS);
    let mut curve = CURVE[2] + mul(CURVE[3], fraction);
    curve = CURVE[1] + mul(curve, fraction);
    curve = CURVE[0] + mul(curve, fraction);
    (curve, x >> ENERGY_BITS)
}
pub(crate) fn exp2(x: Energy) -> Shape {
    let (curve, whole) = exp2_parts(x);
    curve >> (30 - SHAPE_BITS as i32 - whole).clamp(0, 31)
}

pub(crate) fn exponent(bands: impl Iterator<Item = (Energy, usize)>) -> Exponent {
    // A shape of unit length on n bins sums to at most the root of n, and
    // no sample comes to more than the sum of the whole spectrum.
    let mut most = 1u64;
    for (energy, bins) in bands {
        let root = (bins.max(1).ilog2() as i32 + 2) / 2;
        let whole = (energy.min(32 << ENERGY_BITS) >> ENERGY_BITS) + 1 + root;
        most += 1 << whole.max(0);
    }
    Exponent((29 - most.ilog2() as i32).min(24))
}
pub(crate) fn loudness(x: Energy, exponent: Exponent) -> Scale {
    let (curve, whole) = exp2_parts(x.min(32 << ENERGY_BITS));
    // At least 26: `exponent` left room for this band.
    let shift = 30 + SHAPE_BITS as i32 - whole - exponent.0;
    if shift > 62 {
        return Scale {
            mantissa: 0,
            shift: 0,
        };
    }
    Scale {
        mantissa: curve,
        shift: shift as u32,
    }
}
#[inline(always)]
pub(crate) fn sound2(a: Wave, wa: Weight, b: Wave, wb: Weight, exponent: Exponent) -> Sound {
    let sum = i64::from(a) * i64::from(wa) + i64::from(b) * i64::from(wb);
    // The exponent is at least -13.
    let shift = (31 + exponent.0 - SOUND_BITS as i32) as u32;
    (sum >> shift).clamp(-LOUDEST / 2, LOUDEST / 2) as i32
}

// ---- Samples given out ----

#[inline(always)]
pub(crate) fn from_i16(sample: i16) -> Sound {
    i32::from(sample) << SOUND_BITS
}
#[inline(always)]
pub(crate) fn to_i16(x: Sound) -> i16 {
    // Half to even, as the floating point does it: plain SILK samples are
    // whole and unchanged by either.
    let odd = (x >> SOUND_BITS) & 1;
    let rounded = (x.saturating_add((1 << (SOUND_BITS - 1)) - 1 + odd)) >> SOUND_BITS;
    rounded.clamp(-32_768, 32_767) as i16
}
#[inline(always)]
pub(crate) fn to_unit(x: Sound) -> Sound {
    x.clamp(-2 * FULL, 2 * FULL)
}
#[inline(always)]
pub(crate) fn from_unit(x: Sound) -> Sound {
    x
}
#[inline(always)]
pub(crate) fn same_side(a: i32, b: i32) -> bool {
    (a ^ b) >= 0 || a == 0 || b == 0
}
#[inline(always)]
pub(crate) fn bend(x: Sound, a: Weight) -> Sound {
    let square = (i64::from(x) * i64::from(x)) >> (15 + SOUND_BITS);
    x + ((square * i64::from(a)) >> 31) as i32
}
pub(crate) fn bend_for(peak: Sound) -> Weight {
    let square = (i64::from(peak) * i64::from(peak)) >> (15 + SOUND_BITS);
    // One up, so that rounding cannot leave the peak beyond full scale.
    ((i64::from(peak - FULL) << 31) / square) as i32 + 1
}
pub(crate) fn part(x: Sound, count: usize) -> Sound {
    x / count as i32
}

// ---- Predictors: for CELT's concealment and the speech encoder ----

/// Bits below the point of a predictor's coefficients. They stay under 128:
/// every autocorrelation here has a noise floor of a ten-thousandth of its
/// power, which holds the sum of their squares under ten thousand.
pub(crate) const TAP_BITS: u32 = 24;

/// The autocorrelation of `x` at lags 0 up, all shifted alike so that the
/// first lies between 2^29 and 2^30; `floor` is added to it before. The
/// sum of the squares of `x` must stay under 2^62.
pub(crate) fn autocorrelation(x: &[i32], floor: i64, out: &mut [i32]) {
    let sum = |lag: usize| -> i64 {
        x[lag..]
            .iter()
            .zip(x)
            .map(|(&a, &b)| i64::from(a) * i64::from(b))
            .sum()
    };
    let power = sum(0) + floor;
    let room = power.max(1).leading_zeros() as i32 - 34;
    let fit = |value: i64| {
        (if room >= 0 {
            value << room
        } else {
            value >> -room
        }) as i32
    };
    for (lag, to) in out.iter_mut().enumerate() {
        *to = fit(if lag == 0 { power } else { sum(lag) });
    }
}

/// The predictor of a sample from those before it, the nearest first, from
/// an autocorrelation as `autocorrelation` leaves it: by the
/// Levinson-Durbin recursion, which ends early once no more than `least`
/// of the power is left.
pub(crate) fn predictor(ac: &[i32], a: &mut [i32], least: Weight) {
    a.fill(0);
    if ac[0] <= 0 {
        return;
    }
    // Powers here have 30 + TAP_BITS bits below the point.
    let mut left = i64::from(ac[0]) << TAP_BITS;
    let enough = (i64::from(ac[0]) * i64::from(least)) >> (31 - TAP_BITS);
    for i in 0..a.len() {
        // Wrapping: a sum on the way may leave the type, the last does not.
        let mut sum = i64::from(ac[i + 1]) << TAP_BITS;
        for (&tap, &value) in a[..i].iter().zip(ac[1..=i].iter().rev()) {
            sum = sum.wrapping_sub(i64::from(tap) * i64::from(value));
        }
        let down = 33 - left.leading_zeros().min(33);
        let reflection =
            (((sum >> down) << 31) / (left >> down)).clamp(-i64::from(ONE), i64::from(ONE)) as i32;
        a[i] = reflection >> (31 - TAP_BITS);
        for j in 0..i.div_ceil(2) {
            let (low, high) = (a[j], a[i - 1 - j]);
            a[j] = low.saturating_sub(mul_rounded(high, reflection));
            if j != i - 1 - j {
                a[i - 1 - j] = high.saturating_sub(mul_rounded(low, reflection));
            }
        }
        let square = i64::from(mul(reflection, reflection));
        left -= (((left >> 30) * square) >> 1) + (((left & 0x3FFF_FFFF) * square) >> 31);
        if left <= enough {
            break;
        }
    }
}

/// What a predictor makes of the samples before `at`, rounded: a filter
/// that feeds itself would add up what is always cut off.
#[inline(always)]
pub(crate) fn predicted(a: &[i32], x: &[i32], at: usize) -> i64 {
    let sum = a
        .iter()
        .zip(x[at - a.len()..at].iter().rev())
        .fold(1i64 << (TAP_BITS - 1), |sum, (&tap, &old)| {
            sum.wrapping_add(i64::from(tap) * i64::from(old))
        });
    sum >> TAP_BITS
}

/// A sample held within its bounds.
#[inline(always)]
pub(crate) fn hold(x: i64) -> Sound {
    x.clamp(-LOUDEST, LOUDEST) as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real(by: Scale) -> f64 {
        f64::from(by.mantissa) / 2f64.powi(by.shift as i32)
    }

    #[test]
    fn roots_are_exact_to_eight_digits() {
        let mut power = 1u64;
        while power < 1 << 62 {
            for p in [power, power + power / 3, 2 * power - 1] {
                let (r, halvings) = inverse_root(p);
                let got = f64::from(r) / 2f64.powi(30 + halvings as i32);
                let error = got * (p as f64).sqrt() - 1.0;
                assert!(error.abs() < 1e-8, "{p}: {error}");
            }
            power *= 2;
        }
        for n in 1..=176usize {
            assert!((real(root(n)) / (n as f64).sqrt() - 1.0).abs() < 1e-7);
        }
    }

    #[test]
    fn turns_are_exact_to_eight_digits() {
        for step in 0..=1_000 {
            let x = f64::from(step) / 1_000.0;
            let got = f64::from(sine(weight(x))) / 2f64.powi(31);
            let want = (x * core::f64::consts::FRAC_PI_2).sin();
            assert!((got - want).abs() < 1e-8, "{x}: {got} for {want}");
        }
        for (len, weight) in [(4, 5), (176, 5), (16, 150), (100, 15)] {
            let gain = len as f64 / (len + weight) as f64;
            let angle = core::f64::consts::FRAC_PI_4 * gain * gain;
            let (c, s) = spread_turn(len, weight);
            assert!((f64::from(c) / 2f64.powi(31) - angle.cos()).abs() < 1e-6);
            assert!((f64::from(s) / 2f64.powi(31) - angle.sin()).abs() < 1e-6);
        }
    }

    /// The curve the reference has in place of a power of two, which the
    /// floating point follows too.
    #[test]
    fn powers_of_two_follow_the_references_curve() {
        for step in -2_000..2_000 {
            let x = f64::from(step) / 100.0;
            let f = x - x.floor();
            let want = (0.999_925_2 + f * (0.695_833_54 + f * (0.226_067_16 + 0.078_024_52 * f)))
                * x.floor().exp2();
            let (curve, whole) = exp2_parts(energy(x));
            let got = f64::from(curve) / 2f64.powi(30) * f64::from(whole).exp2();
            assert!((got / want - 1.0).abs() < 1e-6, "{x}: {got} for {want}");
        }
    }

    /// The loudest and the quietest frames a packet can ask for: a band's
    /// whole energy on one bin must fit the spectrum, in every band at once.
    #[test]
    fn no_energy_overflows_the_spectrum() {
        for whole in -127..=127 {
            let bands = [(whole << ENERGY_BITS, 176usize); 21];
            let ex = exponent(bands.iter().copied());
            let one = scale(UNIT, loudness(bands[0].0, ex));
            let sum = 21.0 * 176f64.sqrt() * f64::from(one);
            assert!(sum < 2f64.powi(31), "{whole}: {sum}");
            assert!((-13..=24).contains(&ex.0), "{whole}: {}", ex.0);
        }
    }

    #[test]
    fn samples_round_half_to_even() {
        for (x, want) in [
            (0.5, 0),
            (1.5, 2),
            (2.5, 2),
            (-0.5, 0),
            (-1.5, -2),
            (0.51, 1),
        ] {
            assert_eq!(to_i16(point(x, SOUND_BITS)), want, "{x}");
        }
        assert_eq!(to_i16(i32::MAX), i16::MAX);
        assert_eq!(to_i16(i32::MIN), i16::MIN);
        for sample in [i16::MIN, -1, 0, 1, i16::MAX] {
            assert_eq!(to_i16(from_i16(sample)), sample);
        }
    }

    #[test]
    fn a_peak_is_bent_to_full_scale() {
        for over in [1i32, 1_000, 1 << 20, 1 << 26, 1 << 27] {
            let peak = FULL + over;
            let bent = bend(peak, -bend_for(peak));
            assert!(bent <= FULL && bent > FULL - 16, "{over}: {bent}");
        }
    }
}
