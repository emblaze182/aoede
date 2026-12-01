//! Fixed-point arithmetic of the SILK layer.
//!
//! The format fixes the decoder's arithmetic to the bit (RFC 6716, section
//! 4.2.7), so these few operations are the reference's: 32-bit values in a
//! named Q format, products taken in 64 bits and shifted back.

/// `a` times the low 16 bits of `b`, shifted down 16.
#[inline(always)]
pub(crate) fn mul_w16(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b as i16)) >> 16) as i32
}

/// `sum + ((a * low16(b)) >> 16)`, wrapping.
#[inline(always)]
pub(crate) fn mla_w16(sum: i32, a: i32, b: i32) -> i32 {
    sum.wrapping_add(mul_w16(a, b))
}

/// `(a * b) >> 16`.
#[inline(always)]
pub(crate) fn mul_w32(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 16) as i32
}

/// `(a * b) >> 32`.
#[inline(always)]
pub(crate) fn mul_high(a: i32, b: i32) -> i32 {
    ((i64::from(a) * i64::from(b)) >> 32) as i32
}

/// A shift down that rounds to nearest. `shift` is at least 1.
#[inline(always)]
pub(crate) fn round_shift(value: i32, shift: u32) -> i32 {
    if shift == 1 {
        (value >> 1) + (value & 1)
    } else {
        ((value >> (shift - 1)) + 1) >> 1
    }
}

/// The same in 64 bits.
#[inline(always)]
pub(crate) fn round_shift64(value: i64, shift: u32) -> i64 {
    if shift == 1 {
        (value >> 1) + (value & 1)
    } else {
        ((value >> (shift - 1)) + 1) >> 1
    }
}

/// A shift up that stops at the ends of 32 bits.
#[inline(always)]
pub(crate) fn shift_up_saturating(value: i32, shift: u32) -> i32 {
    value.clamp(i32::MIN >> shift, i32::MAX >> shift) << shift
}

/// To 16 bits, stopping at the ends.
#[inline(always)]
pub(crate) fn saturate16(value: i32) -> i16 {
    value.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16
}

/// The spare bits above a value's magnitude, less the sign bit.
#[inline(always)]
fn headroom(value: i32) -> u32 {
    value.wrapping_abs().leading_zeros().wrapping_sub(1)
}

/// The result of a division in the Q format asked for, from its value in
/// the format the two steps left it in.
#[inline(always)]
fn to_q(result: i32, shift: i32) -> i32 {
    if shift <= 0 {
        shift_up_saturating(result, shift.unsigned_abs())
    } else if shift < 32 {
        result >> shift
    } else {
        0
    }
}

/// About `(numerator << q) / denominator`: one estimate from the top 16
/// bits of the denominator and one correction. `denominator` is not zero.
pub(crate) fn divide_q(numerator: i32, denominator: i32, q: i32) -> i32 {
    let numerator_room = headroom(numerator);
    let denominator_room = headroom(denominator);
    let mut scaled = numerator.wrapping_shl(numerator_room);
    let divisor = denominator.wrapping_shl(denominator_room);
    let inverse = (i32::MAX >> 2) / (divisor >> 16);
    let mut result = mul_w16(scaled, inverse);
    scaled = scaled.wrapping_sub(mul_high(divisor, result).wrapping_shl(3));
    result = mla_w16(result, scaled, inverse);
    to_q(
        result,
        29 + numerator_room as i32 - denominator_room as i32 - q,
    )
}

/// About `(1 << q) / value`. `value` is not zero and `q` is above zero.
pub(crate) fn inverse_q(value: i32, q: i32) -> i32 {
    let room = headroom(value);
    let divisor = value.wrapping_shl(room);
    let inverse = (i32::MAX >> 2) / (divisor >> 16);
    let mut result = inverse << 16;
    let error = ((1 << 29) - mul_w16(divisor, inverse)).wrapping_shl(3);
    result = result.wrapping_add(mul_w32(error, inverse));
    to_q(result, 61 - room as i32 - q)
}

/// Two to the power of `log_q7 / 128`, by a parabola between the whole
/// powers.
pub(crate) fn exp2_q7(log_q7: i32) -> i32 {
    if log_q7 < 0 {
        return 0;
    }
    if log_q7 >= 3967 {
        return i32::MAX;
    }
    let whole = 1i32 << (log_q7 >> 7);
    let fraction = log_q7 & 0x7F;
    let curve = mla_w16(fraction, fraction * (128 - fraction), -174);
    if log_q7 < 2048 {
        whole + ((whole * curve) >> 7)
    } else {
        whole + (whole >> 7) * curve
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_shift_rounds_half_up() {
        assert_eq!(round_shift(5, 1), 3);
        assert_eq!(round_shift(-5, 1), -2);
        assert_eq!(round_shift(6, 2), 2);
        assert_eq!(round_shift(-6, 2), -1);
    }

    #[test]
    fn division_is_close() {
        for (a, b, q) in [(1, 3, 16), (1000, 7, 16), (-65536, 12345, 16), (5, 5, 16)] {
            let exact = (i64::from(a) << q) / i64::from(b);
            let got = i64::from(divide_q(a, b, q));
            assert!((exact - got).abs() <= (exact.abs() >> 12) + 1, "{a}/{b}");
        }
        let one = i64::from(inverse_q(65536, 47));
        assert!((i64::from(i32::MAX) - one).abs() <= 2);
        let got = i64::from(inverse_q(3 << 16, 47));
        let exact = (1i64 << 47) / (3 << 16);
        assert!((exact - got).abs() <= (exact >> 12) + 1);
    }

    #[test]
    fn exp2_hits_the_whole_powers() {
        assert_eq!(exp2_q7(0), 1);
        assert_eq!(exp2_q7(128 * 16), 65536);
        assert_eq!(exp2_q7(128 * 10), 1024);
        assert_eq!(exp2_q7(-1), 0);
        assert_eq!(exp2_q7(4000), i32::MAX);
    }
}
