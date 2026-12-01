//! From SILK's rate to the rate the decoder gives out.
//!
//! This part of a decoder is not fixed by the format. Ours is the
//! reference decoder's, to the bit, so that the whole decoder can be
//! checked against it sample for sample at any rate, and because it is
//! good and cheap: an all-pass pair to double the rate, a short filter to
//! interpolate between samples, and a small recursive filter before a
//! decimation. Each pair of rates also has the reference's delay, which
//! makes all pairs equally late and a change of rate seamless.

use super::math::{mla_w16, mul_w16, round_shift, saturate16};

/// The all-pass coefficients of the doubling, for the even and for the
/// odd output samples.
const DOUBLE_EVEN: [i32; 3] = [1_746, 14_986, 39_083 - 65_536];
const DOUBLE_ODD: [i32; 3] = [6_854, 25_769, 55_542 - 65_536];

/// Interpolation between the samples of a doubled signal, at twelve
/// positions from 1/24 to 23/24: half of each filter, the other half is
/// the mirrored position's.
#[rustfmt::skip]
static BETWEEN: [[i16; 4]; 12] = [
    [189, -600, 617, 30567], [117, -159, -1070, 29704], [52, 221, -2392, 28276],
    [-4, 529, -3350, 26341], [-48, 758, -3956, 23973], [-80, 905, -4235, 21254],
    [-99, 972, -4222, 18278], [-107, 967, -3957, 15143], [-103, 896, -3487, 11950],
    [-91, 773, -2865, 8798], [-71, 611, -2143, 5784], [-46, 425, -1375, 2996],
];

/// A decimation: two coefficients of the recursive filter, then half of
/// the interpolating filter for each of its positions.
struct Decimation {
    recursive: [i16; 2],
    positions: usize,
    /// Taps of the whole filter.
    order: usize,
    filter: &'static [i16],
}

#[rustfmt::skip]
static THREE_QUARTERS: Decimation = Decimation {
    recursive: [-20694, -13867], positions: 3, order: 18,
    filter: &[
        -49, 64, 17, -157, 353, -496, 163, 11047, 22205,
        -39, 6, 91, -170, 186, 23, -896, 6336, 19928,
        -19, -36, 102, -89, -24, 328, -951, 2568, 15909,
    ],
};
#[rustfmt::skip]
static TWO_THIRDS: Decimation = Decimation {
    recursive: [-14457, -14019], positions: 2, order: 18,
    filter: &[
        64, 128, -122, 36, 310, -768, 584, 9267, 17733,
        12, 128, 18, -142, 288, -117, -865, 4123, 14459,
    ],
};
#[rustfmt::skip]
static HALF: Decimation = Decimation {
    recursive: [616, -14323], positions: 1, order: 24,
    filter: &[-10, 39, 58, -46, -84, 120, 184, -315, -541, 1284, 5380, 9024],
};

#[derive(Clone)]
enum Way {
    /// The same rate: only the delay.
    Copy,
    /// Twice the rate.
    Double,
    /// Up by another ratio: doubled, then interpolated.
    Up,
    Down(&'static Decimation),
}

/// The longest stretch worked on at once: 10 ms at 16 kHz. A stretch is
/// 10 ms at any rate, so that it is whole steps of every ratio.
const BATCH: usize = 160;
const MAX_ORDER: usize = 24;

#[derive(Clone)]
pub(crate) struct Resampler {
    way: Way,
    /// Samples in a millisecond of input.
    unit: usize,
    /// Input samples to an output sample, in Q16; of the doubled signal
    /// when going up.
    step_q16: i32,
    /// The newest input samples, held back.
    held: [i16; 16],
    delay: usize,
    recursive: [i32; 6],
    tail_q8: [i32; MAX_ORDER],
    tail: [i16; 8],
}

impl Resampler {
    /// From `from` to `to`, in kHz: 8, 12 or 16 to 8, 12, 16, 24 or 48.
    pub(crate) fn new(from: usize, to: usize) -> Self {
        // The reference's delays, by input (rows) and output rate.
        const DELAY: [[u8; 5]; 3] = [[4, 0, 2, 0, 0], [0, 9, 4, 7, 4], [0, 3, 12, 7, 7]];
        let row = from / 4 - 2;
        let column = match to {
            8 => 0,
            12 => 1,
            16 => 2,
            24 => 3,
            _ => 4,
        };
        let way = if to == from {
            Way::Copy
        } else if to == 2 * from {
            Way::Double
        } else if to > from {
            Way::Up
        } else if 4 * to == 3 * from {
            Way::Down(&THREE_QUARTERS)
        } else if 3 * to == 2 * from {
            Way::Down(&TWO_THIRDS)
        } else {
            Way::Down(&HALF)
        };
        // The ratio, rounded up.
        let doubled = u32::from(matches!(way, Way::Up));
        let (from_hz, to_hz) = (from as i32 * 1000, to as i32 * 1000);
        let mut step_q16 = ((from_hz << (14 + doubled)) / to_hz) << 2;
        while ((i64::from(step_q16) * i64::from(to_hz)) >> 16) < i64::from(from_hz << doubled) {
            step_q16 += 1;
        }
        Self {
            way,
            unit: from,
            step_q16,
            held: [0; 16],
            delay: usize::from(DELAY[row.min(2)][column]),
            recursive: [0; 6],
            tail_q8: [0; MAX_ORDER],
            tail: [0; 8],
        }
    }

    /// Converts `input`, whole milliseconds and at least one, into `out`
    /// and returns the samples written.
    pub(crate) fn process(&mut self, input: &[i16], out: &mut [i16]) -> usize {
        let (unit, delay) = (self.unit, self.delay);
        if input.len() < unit {
            return 0;
        }
        // The first millisecond starts with what was held back.
        let fresh = unit - delay;
        let mut first = self.held;
        first[delay..unit].copy_from_slice(&input[..fresh]);
        let mut written = self.convert(&first[..unit], out);
        written += self.convert(&input[fresh..input.len() - delay], &mut out[written..]);
        self.held[..delay].copy_from_slice(&input[input.len() - delay..]);
        written
    }

    fn convert(&mut self, input: &[i16], out: &mut [i16]) -> usize {
        match self.way {
            Way::Copy => {
                out[..input.len()].copy_from_slice(input);
                input.len()
            }
            Way::Double => {
                double(&mut self.recursive, input, &mut out[..2 * input.len()]);
                2 * input.len()
            }
            Way::Up => self.up(input, out),
            Way::Down(decimation) => self.down(decimation, input, out),
        }
    }

    /// Doubles, then picks output samples between the doubled ones.
    fn up(&mut self, input: &[i16], out: &mut [i16]) -> usize {
        const TAPS: usize = 8;
        let mut doubled = [0i16; 2 * BATCH + TAPS];
        doubled[..TAPS].copy_from_slice(&self.tail);
        let mut written = 0;
        for batch in input.chunks(10 * self.unit) {
            let fresh = 2 * batch.len();
            double(&mut self.recursive, batch, &mut doubled[TAPS..TAPS + fresh]);
            let end = (fresh as i32) << 16;
            let mut at_q16 = 0;
            while at_q16 < end {
                let position = mul_w16(at_q16 & 0xFFFF, 12) as usize;
                let window = &doubled[(at_q16 >> 16) as usize..][..TAPS];
                let (rising, falling) = (&BETWEEN[position], &BETWEEN[11 - position]);
                let mut sum = 0i32;
                for tap in 0..4 {
                    sum = sum
                        .wrapping_add(i32::from(window[tap]) * i32::from(rising[tap]))
                        .wrapping_add(i32::from(window[7 - tap]) * i32::from(falling[tap]));
                }
                out[written] = saturate16(round_shift(sum, 15));
                written += 1;
                at_q16 += self.step_q16;
            }
            doubled.copy_within(fresh..fresh + TAPS, 0);
        }
        self.tail.copy_from_slice(&doubled[..TAPS]);
        written
    }

    /// Filters, then picks output samples from the filtered ones.
    fn down(&mut self, decimation: &Decimation, input: &[i16], out: &mut [i16]) -> usize {
        let order = decimation.order;
        let mut filtered = [0i32; BATCH + MAX_ORDER];
        filtered[..order].copy_from_slice(&self.tail_q8[..order]);
        let mut written = 0;
        for batch in input.chunks(10 * self.unit) {
            two_poles(
                &mut self.recursive,
                decimation.recursive,
                batch,
                &mut filtered[order..],
            );

            let end = (batch.len() as i32) << 16;
            let out = &mut out[written..];
            written += if decimation.positions == 1 {
                pick_half(&filtered, decimation.filter, end, self.step_q16, out)
            } else {
                pick_between(&filtered, decimation, end, self.step_q16, out)
            };
            filtered.copy_within(batch.len()..batch.len() + order, 0);
        }
        self.tail_q8[..order].copy_from_slice(&filtered[..order]);
        written
    }
}

/// Twice the rate: each input sample through two chains of three
/// all-pass sections, one for the even and one for the odd output sample.
fn double(state: &mut [i32; 6], input: &[i16], out: &mut [i16]) {
    let chain = |state: &mut [i32], coefficients: &[i32; 3], input_q10: i32| -> i16 {
        let mut value = input_q10;
        for (at, (kept, &coefficient)) in state.iter_mut().zip(coefficients).enumerate() {
            let difference = value.wrapping_sub(*kept);
            let scaled = if at == 2 {
                mla_w16(difference, difference, coefficient)
            } else {
                mul_w16(difference, coefficient)
            };
            let next = kept.wrapping_add(scaled);
            *kept = value.wrapping_add(scaled);
            value = next;
        }
        saturate16(round_shift(value, 10))
    };
    let (even, odd) = state.split_at_mut(3);
    for (pair, &sample) in out.chunks_exact_mut(2).zip(input) {
        let input_q10 = i32::from(sample) << 10;
        pair[0] = chain(even, &DOUBLE_EVEN, input_q10);
        pair[1] = chain(odd, &DOUBLE_ODD, input_q10);
    }
}

/// Output samples from a filtered signal at half its rate: a symmetric
/// filter of 24 taps, whose two ends share a coefficient.
fn pick_half(filtered: &[i32], filter: &[i16], end: i32, step_q16: i32, out: &mut [i16]) -> usize {
    let Some(filter) = filter.first_chunk::<12>() else {
        return 0;
    };
    let filter = filter.map(i64::from);
    let mut written = 0;
    let mut at_q16 = 0;
    while at_q16 < end {
        let start = (at_q16 >> 16) as usize;
        let (Some(window), Some(out)) = (
            filtered
                .get(start..)
                .and_then(|rest| rest.first_chunk::<24>()),
            out.get_mut(written),
        ) else {
            break;
        };
        let mut sum = 0i32;
        for tap in 0..12 {
            let pair = i64::from(window[tap].wrapping_add(window[23 - tap]));
            sum = sum.wrapping_add(((pair * filter[tap]) >> 16) as i32);
        }
        *out = saturate16(round_shift(sum, 6));
        written += 1;
        at_q16 += step_q16;
    }
    written
}

/// Output samples from a filtered signal at two thirds or three quarters
/// of its rate: a filter of 18 taps for each position between two
/// samples, half of it the mirrored position's.
fn pick_between(
    filtered: &[i32],
    decimation: &Decimation,
    end: i32,
    step_q16: i32,
    out: &mut [i16],
) -> usize {
    let positions = decimation.positions;
    let mut written = 0;
    let mut at_q16 = 0;
    while at_q16 < end {
        let start = (at_q16 >> 16) as usize;
        let position = mul_w16(at_q16 & 0xFFFF, positions as i32) as usize;
        let (Some(window), Some(rising), Some(falling), Some(out)) = (
            filtered
                .get(start..)
                .and_then(|rest| rest.first_chunk::<18>()),
            decimation
                .filter
                .get(9 * position..)
                .and_then(|rest| rest.first_chunk::<9>()),
            decimation
                .filter
                .get(9 * (positions - 1 - position)..)
                .and_then(|rest| rest.first_chunk::<9>()),
            out.get_mut(written),
        ) else {
            break;
        };
        let mut sum = 0i32;
        for tap in 0..9 {
            sum = mla_w16(sum, window[tap], i32::from(rising[tap]));
        }
        for tap in 0..9 {
            sum = mla_w16(sum, window[17 - tap], i32::from(falling[tap]));
        }
        *out = saturate16(round_shift(sum, 6));
        written += 1;
        at_q16 += step_q16;
    }
    written
}

/// A recursive filter of two poles before a decimation, its output in Q8.
///
/// Each sample waits for the one before it through a multiplication. What
/// a sample takes from the sample two back, and its own input, are added
/// a step ahead, so that from sample to sample the multiplication and one
/// addition are left. Sums are kept in 64 bits and cut to 32 where the
/// format's own arithmetic wraps, which gives the same values.
fn two_poles(state: &mut [i32; 6], coefficients: [i16; 2], input: &[i16], out: &mut [i32]) {
    let Some(&first) = input.first() else {
        return;
    };
    // Shifted up so that the high half of the product is the product
    // shifted down by 16.
    let [a0, a1] = coefficients.map(|coefficient| i128::from(i64::from(coefficient) << 48));
    let high = |value: i64, coefficient: i128| ((i128::from(value) * coefficient) >> 64) as i64;
    let mut carried = i64::from(state[1]);
    let mut sum = i64::from(state[0]) + (i64::from(first) << 8);
    let mut last = (0, 0);
    let following = input[1..].iter().map(|&sample| i64::from(sample) << 8);
    for (value, next) in out.iter_mut().zip(following.chain([0])) {
        *value = sum as i32;
        let scaled = i64::from((sum as i32).wrapping_shl(2));
        let ahead = carried + next;
        let share = high(scaled, a0);
        last = (carried, share);
        carried = high(scaled, a1);
        sum = ahead + share;
    }
    state[0] = (last.0 + last.1) as i32;
    state[1] = carried as i32;
}
