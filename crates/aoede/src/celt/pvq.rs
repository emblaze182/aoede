//! A band's shape: `k` unit pulses, signed, placed on `n` samples, sent as
//! one number among all such placings (RFC 6716, section 4.3.4.2).

use crate::range::RangeDecoder;

/// The most samples a band is split down to, and so the widest vector.
pub(crate) const MAX_SIZE: usize = 176;
const ROWS: usize = 15;
const COLUMNS: usize = MAX_SIZE + 2;

/// `U(n, k)`, which counts placings as the format defines it:
/// `U(n, k) = U(n-1, k) + U(n, k-1) + U(n-1, k-1)`, from `U(0, 0) = 1` and
/// zero along the rest of both edges. The number of placings of `k` pulses
/// on `n` samples is `U(n, k) + U(n, k+1)`. `U` is the same with `n` and
/// `k` swapped, so only the half with `k >= n` is kept, and the smaller of
/// the two picks the row. Entries that do not fit in 32 bits wrap; no band
/// the format allows reads them.
static U: [[u32; COLUMNS]; ROWS] = {
    let mut table = [[0u32; COLUMNS]; ROWS];
    table[0][0] = 1;
    let mut row = 1;
    while row < ROWS {
        let mut column = row;
        while column < COLUMNS {
            // U(row - 1, column), U(row, column - 1), U(row - 1, column - 1),
            // each read from the kept half.
            let above = table[row - 1][column];
            let left = if column > row {
                table[row][column - 1]
            } else {
                table[column - 1][row]
            };
            let diagonal = table[row - 1][column - 1];
            table[row][column] = above.wrapping_add(left).wrapping_add(diagonal);
            column += 1;
        }
        row += 1;
    }
    table
};

fn u(n: usize, k: usize) -> u32 {
    U[n.min(k).min(ROWS - 1)][n.max(k).min(COLUMNS - 1)]
}

/// Reads past the placing of `k` pulses on `n` samples.
pub(crate) fn skip(range: &mut RangeDecoder<'_>, n: usize, k: usize) {
    range.decode_uint(u(n, k).wrapping_add(u(n, k + 1)));
}

/// Reads the placing of `k` pulses on the samples of `out`, and returns
/// the sum of their squares.
pub(crate) fn decode(range: &mut RangeDecoder<'_>, out: &mut [i32], k: usize) -> f32 {
    let mut n = out.len();
    let mut k = k;
    let mut index = range.decode_uint(u(n, k).wrapping_add(u(n, k + 1)));
    let mut energy = 0i32;
    let mut at = 0;
    let mut place = |value: i32, at: &mut usize| {
        out[*at] = value;
        *at += 1;
        energy += value * value;
    };
    while n > 2 {
        if k >= n {
            // More pulses than samples: this sample's sign first, then
            // how many pulses the rest keeps. `n` is the smaller of the
            // two, so one row serves.
            let row = &U[n.min(ROWS - 1)];
            let entry = |k: usize| row[k.min(COLUMNS - 1)];
            let mut p = entry(k + 1);
            let negative = index >= p;
            if negative {
                index -= p;
            }
            let before = k;
            if entry(n) > index {
                k = n;
                loop {
                    k -= 1;
                    p = U[k.min(ROWS - 1)][n.min(COLUMNS - 1)];
                    if p <= index {
                        break;
                    }
                }
            } else {
                loop {
                    p = entry(k);
                    if p <= index {
                        break;
                    }
                    k -= 1;
                }
            }
            index -= p;
            let value = (before - k) as i32;
            place(if negative { -value } else { value }, &mut at);
        } else {
            // More samples than pulses: most samples have none. `k` is the
            // smaller, so it picks the row.
            let column = n.min(COLUMNS - 1);
            let p = U[k.min(ROWS - 1)][column];
            let q = U[(k + 1).min(ROWS - 1)][column];
            if p <= index && index < q {
                index -= p;
                place(0, &mut at);
            } else {
                let negative = index >= q;
                if negative {
                    index -= q;
                }
                let before = k;
                let mut p;
                loop {
                    k -= 1;
                    p = U[k.min(ROWS - 1)][column];
                    if p <= index {
                        break;
                    }
                }
                index -= p;
                let value = (before - k) as i32;
                place(if negative { -value } else { value }, &mut at);
            }
        }
        n -= 1;
    }
    // Two samples left, then one.
    let p = 2 * k as u32 + 1;
    let negative = index >= p;
    if negative {
        index -= p;
    }
    let before = k;
    k = ((index + 1) >> 1) as usize;
    if k > 0 {
        index -= 2 * k as u32 - 1;
    }
    let value = (before - k) as i32;
    place(if negative { -value } else { value }, &mut at);
    let value = k as i32;
    place(if index > 0 { -value } else { value }, &mut at);
    energy as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_counts_placings() {
        // One pulse on n samples can sit on any of them, with either
        // sign: V(n, 1) = U(n, 1) + U(n, 2) = 2n.
        for n in 1..=MAX_SIZE {
            assert_eq!(u(n, 1) + u(n, 2), 2 * n as u32);
        }
        // Two samples and k pulses: 4k placings.
        for k in 1..=128 {
            assert_eq!(u(2, k) + u(2, k + 1), 4 * k as u32);
        }
        assert_eq!(u(14, 14), 1_409_933_619);
        assert_eq!(u(13, 16), 2_653_649_025);
    }
}
