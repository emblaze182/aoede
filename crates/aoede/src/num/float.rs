//! The arithmetic of CELT and of the decoder's output, in floating point.
//! `fixed.rs` holds the same names in whole numbers, for a processor
//! without floating point; the feature `fixed` picks it.

/// A sample, in the scale of 16 bits.
pub type Sound = f32;
/// A value of a band's shape, a vector of unit length.
pub(crate) type Shape = f32;
/// A value of a frame's spectrum.
pub(crate) type Wave = f32;
/// A factor of at most one in size.
pub(crate) type Weight = f32;
/// A band's energy, a base-2 log.
pub(crate) type Energy = f32;
/// A sum of squares of a shape.
pub(crate) type Power = f32;
/// A factor of any size.
pub(crate) type Scale = f32;
/// The exponent a frame's spectrum shares: none is needed here.
#[derive(Clone, Copy)]
pub(crate) struct Exponent;

/// Nothing, in every type above.
pub(crate) const ZERO: f32 = 0.0;
pub(crate) const ONE: Weight = 1.0;
/// The length of a shape.
pub(crate) const UNIT: Shape = 1.0;
/// Full scale as `to_unit` gives it.
pub(crate) const FULL: Sound = 1.0;
/// Keeps an energy off zero, and a filter that dies away off the numbers
/// that are slow to compute with.
const LEAST_POWER: Power = 1e-15;
pub(crate) const TINY: Sound = 1e-30;

pub(crate) const fn weight(x: f64) -> Weight {
    x as f32
}
pub(crate) const fn weights<const N: usize>(table: &[f32; N]) -> [Weight; N] {
    *table
}
pub(crate) const fn energy(x: f64) -> Energy {
    x as f32
}
pub(crate) const fn energies<const N: usize>(table: &[f32; N]) -> [Energy; N] {
    *table
}
pub(crate) const fn power(x: f64) -> Power {
    x as f32
}

#[inline(always)]
pub(crate) fn mul(x: f32, w: Weight) -> f32 {
    x * w
}
#[inline(always)]
pub(crate) fn mul2(a: f32, wa: Weight, b: f32, wb: Weight) -> f32 {
    a * wa + b * wb
}
#[inline(always)]
pub(crate) fn mul2_sub(a: f32, wa: Weight, b: f32, wb: Weight) -> f32 {
    a * wa - b * wb
}
#[inline(always)]
pub(crate) fn half(x: f32) -> f32 {
    0.5 * x
}
/// `x` and three weighted samples on top.
#[inline(always)]
pub(crate) fn add3(x: Sound, w: &[Weight; 3], a: Sound, b: Sound, c: Sound) -> Sound {
    x + w[0] * a + w[1] * b + w[2] * c
}
/// A sum that stays within the type.
#[inline(always)]
pub(crate) fn add(a: Sound, b: Sound) -> Sound {
    a + b
}

// ---- Shapes ----

/// `value` of 32,768.
#[inline(always)]
pub(crate) fn weight_q15(value: i32) -> Weight {
    value as f32 * (1.0 / 32_768.0)
}
/// Noise from the generator's state, to be brought to length later.
#[inline(always)]
pub(crate) fn noise(seed: u32) -> Shape {
    ((seed as i32) >> 20) as f32
}
/// A 256th.
pub(crate) const DITHER: Shape = 1.0 / 256.0;

pub(crate) fn power_of(x: &[Shape]) -> Power {
    LEAST_POWER + x.iter().map(|&value| value * value).sum::<f32>()
}
#[inline(always)]
pub(crate) fn product(a: Shape, b: Shape) -> Power {
    a * b
}
pub(crate) fn power_times(x: Power, w: Weight) -> Power {
    x * w
}
pub(crate) fn square(w: Weight) -> Power {
    w * w
}
/// A sum of squares of whole numbers.
pub(crate) fn whole_power(x: i32) -> Power {
    x as f32
}
/// What brings a vector of this power to length `gain`.
pub(crate) fn to_length(power: Power, gain: Weight) -> Scale {
    (1.0 / power.sqrt()) * gain
}
pub(crate) fn root(n: usize) -> Scale {
    (n as f32).sqrt()
}
/// `x` over the root of `n`.
pub(crate) fn over_root(x: Shape, n: usize) -> Shape {
    x * (1.0 / (n as f32).sqrt())
}
#[inline(always)]
pub(crate) fn scale(x: f32, by: Scale) -> f32 {
    by * x
}
#[inline(always)]
pub(crate) fn scale_pulse(pulse: i32, by: Scale) -> Shape {
    by * pulse as f32
}
/// The cosine and sine by which a vector of `len` samples was spread;
/// `weight` is how much, times its pulses.
pub(crate) fn spread_turn(len: usize, weight: usize) -> (Weight, Weight) {
    let gain = len as f32 / (len + weight) as f32;
    let theta = 0.5 * gain * gain;
    let quarter_turn = 0.5 * core::f32::consts::PI;
    (
        (quarter_turn * theta).cos(),
        (quarter_turn * (1.0 - theta)).cos(),
    )
}

// ---- Energies ----

#[inline(always)]
pub(crate) fn steps(count: i32) -> Energy {
    count as f32
}
/// Keeps an energy within its type.
#[inline(always)]
pub(crate) fn bound(x: Energy) -> Energy {
    x
}
#[inline(always)]
pub(crate) fn energy_times(x: Energy, count: u32) -> Energy {
    count as f32 * x
}
/// What `bits` fine bits that read `code` move an energy by.
pub(crate) fn fine_step(code: u32, bits: i32) -> Energy {
    (code as f32 + 0.5) * (1 << (14 - bits)) as f32 * (1.0 / 16_384.0) - 0.5
}
/// What one bit more after `bits` fine bits moves an energy by.
pub(crate) fn last_step(code: u32, bits: i32) -> Energy {
    (code as f32 - 0.5) * (1 << (14 - bits - 1)) as f32 * (1.0 / 16_384.0)
}

/// Two to the power of `x`, as the reference approximates it.
pub(crate) fn exp2(x: Energy) -> Shape {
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

/// The exponent for a spectrum of bands with these energies and widths.
pub(crate) fn exponent(_bands: impl Iterator<Item = (Energy, usize)>) -> Exponent {
    Exponent
}
/// What turns a shape into a spectrum of energy `x`.
pub(crate) fn loudness(x: Energy, _exponent: Exponent) -> Scale {
    exp2(x.min(32.0))
}
/// `a wa + b wb` of a spectrum, as a sample.
#[inline(always)]
pub(crate) fn sound2(a: Wave, wa: Weight, b: Wave, wb: Weight, _exponent: Exponent) -> Sound {
    a * wa + b * wb
}

// ---- Samples given out ----

#[inline(always)]
pub(crate) fn from_i16(sample: i16) -> Sound {
    f32::from(sample)
}
/// Rounded and cut to 16 bits.
#[inline(always)]
pub(crate) fn to_i16(x: Sound) -> i16 {
    x.clamp(-32_768.0, 32_767.0).round_ties_even() as i16
}
/// A sample against full scale, cut at twice that.
#[inline(always)]
pub(crate) fn to_unit(x: Sound) -> Sound {
    (x * (1.0 / 32_768.0)).clamp(-2.0, 2.0)
}
#[inline(always)]
pub(crate) fn from_unit(x: Sound) -> Sound {
    x * 32_768.0
}
/// Whether two values are not on opposite sides of zero.
#[inline(always)]
pub(crate) fn same_side(a: f32, b: f32) -> bool {
    a * b >= 0.0
}
/// `x + a x^2`, on samples against full scale.
#[inline(always)]
pub(crate) fn bend(x: Sound, a: Weight) -> Sound {
    x + a * x * x
}
/// The `a` that bends `peak`, beyond full scale, to just under it.
pub(crate) fn bend_for(peak: Sound) -> Weight {
    let a = (peak - 1.0) / (peak * peak);
    a + a * 2.4e-7
}
pub(crate) fn part(x: Sound, count: usize) -> Sound {
    x / count as f32
}
