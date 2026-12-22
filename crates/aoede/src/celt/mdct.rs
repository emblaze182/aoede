//! From a frame's spectrum back to samples: the inverse of the lapped
//! transform (RFC 6716, section 4.3.7), through a complex Fourier
//! transform of a quarter of its size.
//!
//! Frames of 2.5 to 20 ms at 48 kHz have 120 to 960 coefficients, so the
//! Fourier transform has 60, 120, 240 or 480 points: factors of 2, 3, 4
//! and 5.

use super::tables as t;
use crate::num::{half, mul, mul2, mul2_sub, sound2, weight, Exponent, Sound, Wave, Weight, ZERO};

/// The largest transform: 960 coefficients.
pub(crate) const MAX_N2: usize = 960;
const MAX_POINTS: usize = MAX_N2 / 2;

#[derive(Clone, Copy)]
struct Complex {
    re: Wave,
    im: Wave,
}

/// A root of unity.
struct Turn {
    re: Weight,
    im: Weight,
}

impl Complex {
    fn times(self, by: Turn) -> Complex {
        Complex {
            re: mul2_sub(self.re, by.re, self.im, by.im),
            im: mul2(self.re, by.im, self.im, by.re),
        }
    }
}

/// The `at`-th of 480 roots of unity, turning backwards.
fn root(at: usize) -> Turn {
    Turn {
        re: t::FFT_TWIDDLES[2 * at],
        im: t::FFT_TWIDDLES[2 * at + 1],
    }
}

/// The factors of a transform of `points`, outermost step first: fours,
/// then 2, 3, 5.
const fn factors(mut points: usize) -> ([usize; 6], usize) {
    let mut list = [0; 6];
    let mut count = 0;
    let order = [4, 2, 3, 5];
    let mut at = 0;
    while at < order.len() {
        while points.is_multiple_of(order[at]) && count < list.len() {
            list[count] = order[at];
            count += 1;
            points /= order[at];
        }
        at += 1;
    }
    (list, count)
}

/// Where each input point goes before the steps run: the first factor
/// splits the points by their index modulo that factor, each part is
/// split by the next factor, and so on.
const fn order<const N: usize>() -> [u16; N] {
    let (list, count) = factors(N);
    let mut places = [0u16; N];
    let mut index = 0;
    while index < N {
        let mut rest = index;
        let mut size = N;
        let mut place = 0;
        let mut level = 0;
        while level < count {
            let factor = list[level];
            size /= factor;
            place += (rest % factor) * size;
            rest /= factor;
            level += 1;
        }
        places[index] = place as u16;
        index += 1;
    }
    places
}

static ORDER_60: [u16; 60] = order();
static ORDER_120: [u16; 120] = order();
static ORDER_240: [u16; 240] = order();
static ORDER_480: [u16; 480] = order();

/// The place of each input point of a transform of `points`.
fn places(points: usize) -> &'static [u16] {
    match points {
        60 => &ORDER_60,
        120 => &ORDER_120,
        240 => &ORDER_240,
        _ => &ORDER_480,
    }
}

fn add(a: Complex, b: Complex) -> Complex {
    Complex {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}

fn sub(a: Complex, b: Complex) -> Complex {
    Complex {
        re: a.re - b.re,
        im: a.im - b.im,
    }
}

/// The transform of `points`, which lie in the order `places` gives, in
/// place: step by step from the innermost factor out, each step joining
/// `factor` transforms of `m` points into one.
fn transform(points: &mut [Complex]) {
    let n = points.len();
    let (list, count) = factors(n);
    let mut m = 1;
    for &factor in list[..count].iter().rev() {
        let stride = MAX_POINTS / (factor * m);
        for group in points.chunks_exact_mut(factor * m) {
            match factor {
                2 => {
                    let (low, high) = group.split_at_mut(m);
                    for (at, (a, b)) in low.iter_mut().zip(high).enumerate() {
                        let turned = b.times(root(at * stride));
                        *b = sub(*a, turned);
                        *a = add(*a, turned);
                    }
                }
                4 => {
                    let (first, rest) = group.split_at_mut(m);
                    let (second, rest) = rest.split_at_mut(m);
                    let (third, fourth) = rest.split_at_mut(m);
                    let parts = first
                        .iter_mut()
                        .zip(second)
                        .zip(third.iter_mut().zip(fourth));
                    for (at, ((p0, p1), (p2, p3))) in parts.enumerate() {
                        let a = *p0;
                        let b = p1.times(root(at * stride));
                        let c = p2.times(root(2 * at * stride));
                        let d = p3.times(root(3 * at * stride));
                        let (ac_sum, ac_dif) = (add(a, c), sub(a, c));
                        let (bd_sum, bd_dif) = (add(b, d), sub(b, d));
                        *p0 = add(ac_sum, bd_sum);
                        *p2 = sub(ac_sum, bd_sum);
                        // Plus and minus a quarter turn of the difference.
                        *p1 = Complex {
                            re: ac_dif.re + bd_dif.im,
                            im: ac_dif.im - bd_dif.re,
                        };
                        *p3 = Complex {
                            re: ac_dif.re - bd_dif.im,
                            im: ac_dif.im + bd_dif.re,
                        };
                    }
                }
                3 => {
                    const HALF_ROOT_3: Weight = weight(0.866_025_4);
                    let (first, rest) = group.split_at_mut(m);
                    let (second, third) = rest.split_at_mut(m);
                    let parts = first.iter_mut().zip(second).zip(third);
                    for (at, ((p0, p1), p2)) in parts.enumerate() {
                        let a = *p0;
                        let b = p1.times(root(at * stride));
                        let c = p2.times(root(2 * at * stride));
                        let (sum, dif) = (add(b, c), sub(b, c));
                        let base = Complex {
                            re: a.re - half(sum.re),
                            im: a.im - half(sum.im),
                        };
                        *p0 = add(a, sum);
                        *p1 = Complex {
                            re: base.re + mul(dif.im, HALF_ROOT_3),
                            im: base.im - mul(dif.re, HALF_ROOT_3),
                        };
                        *p2 = Complex {
                            re: base.re - mul(dif.im, HALF_ROOT_3),
                            im: base.im + mul(dif.re, HALF_ROOT_3),
                        };
                    }
                }
                _ => {
                    // Five: the cosines and sines of a fifth and of two
                    // fifths of a turn.
                    const C1: Weight = weight(0.309_017);
                    const C2: Weight = weight(-0.809_017);
                    const S1: Weight = weight(0.951_056_5);
                    const S2: Weight = weight(0.587_785_25);
                    let (first, rest) = group.split_at_mut(m);
                    let (second, rest) = rest.split_at_mut(m);
                    let (third, rest) = rest.split_at_mut(m);
                    let (fourth, fifth) = rest.split_at_mut(m);
                    for at in 0..m {
                        let a = first[at];
                        let t1 = second[at].times(root(at * stride));
                        let t2 = third[at].times(root(2 * at * stride));
                        let t3 = fourth[at].times(root(3 * at * stride));
                        let t4 = fifth[at].times(root(4 * at * stride));
                        let (s14, d14) = (add(t1, t4), sub(t1, t4));
                        let (s23, d23) = (add(t2, t3), sub(t2, t3));
                        first[at] = add(a, add(s14, s23));
                        let near = Complex {
                            re: a.re + mul(s14.re, C1) + mul(s23.re, C2),
                            im: a.im + mul(s14.im, C1) + mul(s23.im, C2),
                        };
                        let near_turn = Complex {
                            re: mul(d14.re, S1) + mul(d23.re, S2),
                            im: mul(d14.im, S1) + mul(d23.im, S2),
                        };
                        let far = Complex {
                            re: a.re + mul(s14.re, C2) + mul(s23.re, C1),
                            im: a.im + mul(s14.im, C2) + mul(s23.im, C1),
                        };
                        let far_turn = Complex {
                            re: mul(d14.re, S2) - mul(d23.re, S1),
                            im: mul(d14.im, S2) - mul(d23.im, S1),
                        };
                        // Minus and plus a quarter turn of the turned part.
                        second[at] = Complex {
                            re: near.re + near_turn.im,
                            im: near.im - near_turn.re,
                        };
                        fifth[at] = Complex {
                            re: near.re - near_turn.im,
                            im: near.im + near_turn.re,
                        };
                        third[at] = Complex {
                            re: far.re + far_turn.im,
                            im: far.im - far_turn.re,
                        };
                        fourth[at] = Complex {
                            re: far.re - far_turn.im,
                            im: far.im + far_turn.re,
                        };
                    }
                }
            }
        }
        m *= factor;
    }
}

/// The inverse transform of one block. `spectrum` holds the block's
/// coefficients `stride` apart, `exponent` says where their point lies;
/// `out` gets the block's samples, lapped onto what the block before left
/// in its first 120 places. `shift` is 0 for 960 coefficients, up to 3 for
/// 120.
pub(crate) fn inverse(
    spectrum: &[Wave],
    stride: usize,
    out: &mut [Sound],
    shift: usize,
    exponent: Exponent,
) {
    const OVERLAP: usize = 120;
    let n2 = MAX_N2 >> shift;
    let n4 = n2 / 2;
    // Each size's rotations follow the larger sizes' in the table.
    let trig = &t::MDCT_TWIDDLES[2 * MAX_N2 - ((2 * MAX_N2) >> shift)..][..n2];

    // Coefficients from both ends pair up into the points of the Fourier
    // transform, each turned a little.
    let mut moved = [Complex { re: ZERO, im: ZERO }; MAX_POINTS];
    let moved = &mut moved[..n4];
    for (at, &place) in places(n4).iter().enumerate() {
        let low = spectrum[2 * at * stride];
        let high = spectrum[(n2 - 1 - 2 * at) * stride];
        moved[usize::from(place)] = Complex {
            re: mul2_sub(low, trig[at], high, trig[n4 + at]),
            im: mul2(high, trig[at], low, trig[n4 + at]),
        };
    }
    transform(moved);

    // Turned again, the points spread out to the block's samples, from
    // both ends towards the middle.
    let body = &mut out[OVERLAP / 2..OVERLAP / 2 + n2];
    for at in 0..(n4 + 1) >> 1 {
        let front = moved[at];
        let back = moved[n4 - 1 - at];
        let (t0, t1) = (trig[at], trig[n4 + at]);
        body[2 * at] = sound2(front.im, t0, front.re, t1, exponent);
        body[n2 - 1 - 2 * at] = sound2(front.im, t1, -front.re, t0, exponent);
        let (t0, t1) = (trig[n4 - at - 1], trig[n2 - at - 1]);
        body[n2 - 2 - 2 * at] = sound2(back.im, t0, back.re, t1, exponent);
        body[2 * at + 1] = sound2(back.im, t1, -back.re, t0, exponent);
    }

    // The lap: the end of the block before and the start of this one,
    // through the window.
    for at in 0..OVERLAP / 2 {
        let new = out[OVERLAP - 1 - at];
        let old = out[at];
        let (rising, falling) = (t::WINDOW[at], t::WINDOW[OVERLAP - 1 - at]);
        out[at] = mul2_sub(old, falling, new, rising);
        out[OVERLAP - 1 - at] = mul2(old, rising, new, falling);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The transform against the sum it stands for, at every size.
    #[test]
    fn the_fourier_transform_is_the_sum_it_stands_for() {
        // Values up to 2^20: small enough that no sum of 480 overflows
        // whole numbers.
        const SIZE: f64 = 1_048_576.0;
        let wave = |x: f64| (x * SIZE) as Wave;
        for n in [60usize, 120, 240, 480] {
            let input: Vec<Complex> = (0..n)
                .map(|at| Complex {
                    re: wave(((at * 37 % 101) as f64 - 50.0) / 50.0),
                    im: wave(((at * 53 % 89) as f64 - 44.0) / 44.0),
                })
                .collect();
            let mut out = vec![Complex { re: ZERO, im: ZERO }; n];
            for (value, &place) in input.iter().zip(places(n)) {
                out[usize::from(place)] = *value;
            }
            transform(&mut out);
            for k in (0..n).step_by(7).chain([1, n / 2, n - 1]) {
                let (mut re, mut im) = (0f64, 0f64);
                for (at, value) in input.iter().enumerate() {
                    let angle = -2.0 * std::f64::consts::PI * (at * k % n) as f64 / n as f64;
                    let (x, y) = (value.re as f64, value.im as f64);
                    re += x * angle.cos() - y * angle.sin();
                    im += x * angle.sin() + y * angle.cos();
                }
                let (x, y) = (out[k].re as f64, out[k].im as f64);
                assert!((re - x).abs() < 2e-3 * SIZE, "size {n}, bin {k}");
                assert!((im - y).abs() < 2e-3 * SIZE, "size {n}, bin {k}");
            }
        }
    }
}
