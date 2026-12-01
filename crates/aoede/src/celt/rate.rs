//! How a frame's bits are shared among its bands (RFC 6716, section
//! 4.3.3). Encoder and decoder work this out alike from what both know,
//! so only a few choices are sent: a boost for single bands, a tilt, where
//! the coded bands end, and for two channels where they are coded as one.
//!
//! Bits are counted in eighths.

use super::energy::MAX_FINE_BITS;
use super::tables as t;
use super::BANDS;
use crate::range::RangeDecoder;

/// Eighths of a bit.
pub(crate) const BITRES: u32 = 3;
const STEPS: u32 = 6;
const FINE_OFFSET: i32 = 21;

/// The base-2 log of 1 to 24 in eighths, rounded up: the cost of choosing
/// one of that many.
const LOG2_FRAC: [u8; 24] = [
    0, 8, 13, 16, 19, 21, 23, 24, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37,
];

/// What the allocation gives.
pub(crate) struct Allocation {
    /// Bits for each band's pulses, in eighths.
    pub pulses: [i32; BANDS],
    /// Whole bits for each band's fine energy, for each channel.
    pub fine: [i32; BANDS],
    /// Whether a band's fine energy was rounded down, so that it comes
    /// first for spare bits.
    pub fine_priority: [bool; BANDS],
    /// Bits no band could take, handed on band by band.
    pub balance: i32,
    /// One past the last band that is coded.
    pub coded: usize,
    /// From this band up two channels share one shape.
    pub intensity: usize,
    /// Two channels are coded as left and right, not as mid and side.
    pub dual_stereo: bool,
}

/// A band's width in bins of a 2.5 ms frame.
fn width(band: usize) -> i32 {
    i32::from(t::BANDS[band + 1] - t::BANDS[band])
}

/// The most bits each band can use.
pub(crate) fn caps(lm: usize, channels: usize) -> [i32; BANDS] {
    let mut caps = [0; BANDS];
    let row = &t::CACHE_CAPS[BANDS * (2 * lm + channels - 1)..][..BANDS];
    for (band, cap) in caps.iter_mut().enumerate() {
        let size = width(band) << lm;
        *cap = ((i32::from(row[band]) + 64) * channels as i32 * size) >> 2;
    }
    caps
}

/// Shares `total` eighths of a bit among bands `start..end`.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub(crate) fn allocate(
    range: &mut RangeDecoder<'_>,
    start: usize,
    end: usize,
    boosts: &[i32; BANDS],
    caps: &[i32; BANDS],
    trim: i32,
    total: i32,
    channels: usize,
    lm: usize,
) -> Allocation {
    let c = channels as i32;
    let stereo = u32::from(channels > 1);
    let lm_i = lm as i32;
    let mut total = total.max(0);
    let skip_reserve = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
    total -= skip_reserve;
    let (mut intensity_reserve, mut dual_reserve) = (0, 0);
    if channels == 2 {
        intensity_reserve = i32::from(LOG2_FRAC[end - start]);
        if intensity_reserve > total {
            intensity_reserve = 0;
        } else {
            total -= intensity_reserve;
            dual_reserve = if total >= 1 << BITRES { 1 << BITRES } else { 0 };
            total -= dual_reserve;
        }
    }

    // What a band must reach to be coded at all, and the tilt.
    let mut threshold = [0i32; BANDS];
    let mut tilt = [0i32; BANDS];
    for band in start..end {
        let n = width(band);
        threshold[band] = (c << BITRES).max(((3 * n) << lm << BITRES) >> 4);
        tilt[band] =
            (c * n * (trim - 5 - lm_i) * (end - band - 1) as i32 * (1 << (lm + BITRES as usize)))
                >> 6;
        if n << lm == 1 {
            tilt[band] -= c << BITRES;
        }
    }
    let level = |row: usize, band: usize| -> i32 {
        let bits = ((c * width(band) * i32::from(t::ALLOCATION[row * BANDS + band])) << lm) >> 2;
        if bits > 0 {
            (bits + tilt[band]).max(0)
        } else {
            bits
        }
    };

    // The two quality levels the frame's bits lie between.
    let rows = t::ALLOCATION.len() / BANDS;
    let (mut low, mut high) = (1usize, rows - 1);
    while low <= high {
        let middle = (low + high) >> 1;
        let mut sum = 0;
        let mut done = false;
        for band in (start..end).rev() {
            let bits = level(middle, band) + boosts[band];
            if bits >= threshold[band] || done {
                done = true;
                sum += bits.min(caps[band]);
            } else if bits >= c << BITRES {
                sum += c << BITRES;
            }
        }
        if sum > total {
            high = middle - 1;
        } else {
            low = middle + 1;
        }
    }
    let high = low;
    let low = low - 1;
    let mut bits1 = [0i32; BANDS];
    let mut bits2 = [0i32; BANDS];
    let mut skip_start = start;
    for band in start..end {
        let mut lower = level(low, band);
        let mut upper = if high >= rows {
            caps[band]
        } else {
            ((c * width(band) * i32::from(t::ALLOCATION[high * BANDS + band])) << lm) >> 2
        };
        if upper > 0 {
            upper = (upper + tilt[band]).max(0);
        }
        if low > 0 {
            lower += boosts[band];
        }
        upper += boosts[band];
        if boosts[band] > 0 {
            skip_start = band;
        }
        bits1[band] = lower;
        bits2[band] = (upper - lower).max(0);
    }

    // Between the two levels, in 64 steps.
    let floor = c << BITRES;
    let (mut low, mut high) = (0i32, 1i32 << STEPS);
    for _ in 0..STEPS {
        let middle = (low + high) >> 1;
        let mut sum = 0;
        let mut done = false;
        for band in (start..end).rev() {
            let bits = bits1[band] + ((middle * bits2[band]) >> STEPS);
            if bits >= threshold[band] || done {
                done = true;
                sum += bits.min(caps[band]);
            } else if bits >= floor {
                sum += floor;
            }
        }
        if sum > total {
            high = middle;
        } else {
            low = middle;
        }
    }
    let mut bits = [0i32; BANDS];
    let mut sum = 0;
    let mut done = false;
    for band in (start..end).rev() {
        let mut value = bits1[band] + ((low * bits2[band]) >> STEPS);
        if value < threshold[band] && !done {
            value = if value >= floor { floor } else { 0 };
        } else {
            done = true;
        }
        value = value.min(caps[band]);
        bits[band] = value;
        sum += value;
    }

    // From the top down, bands are dropped until one says it stays.
    let first = i32::from(t::BANDS[start]);
    let mut coded = end;
    loop {
        let band = coded - 1;
        if band <= skip_start {
            total += skip_reserve;
            break;
        }
        let mut left = total - sum;
        let span = i32::from(t::BANDS[coded]) - first;
        let each = left / span;
        left -= span * each;
        let rest = (left - (i32::from(t::BANDS[band]) - first)).max(0);
        let band_width = width(band);
        let mut band_bits = bits[band] + each * band_width + rest;
        if band_bits >= threshold[band].max(floor + (1 << BITRES)) {
            if range.decode_bit_logp(1) {
                break;
            }
            sum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        sum -= bits[band] + intensity_reserve;
        if intensity_reserve > 0 {
            intensity_reserve = i32::from(LOG2_FRAC[band - start]);
        }
        sum += intensity_reserve;
        if band_bits >= floor {
            sum += floor;
            bits[band] = floor;
        } else {
            bits[band] = 0;
        }
        coded -= 1;
    }

    let intensity = if intensity_reserve > 0 {
        start + range.decode_uint((coded + 1 - start) as u32) as usize
    } else {
        0
    };
    if intensity <= start {
        total += dual_reserve;
        dual_reserve = 0;
    }
    let dual_stereo = dual_reserve > 0 && range.decode_bit_logp(1);

    // What is left goes to the coded bands by their width.
    let mut left = total - sum;
    let span = i32::from(t::BANDS[coded]) - first;
    let each = left / span;
    left -= span * each;
    for band in start..coded {
        bits[band] += each * width(band);
    }
    for band in start..coded {
        let more = left.min(width(band));
        bits[band] += more;
        left -= more;
    }

    // Each band's bits are split between its fine energy and its pulses.
    let mut out = Allocation {
        pulses: [0; BANDS],
        fine: [0; BANDS],
        fine_priority: [false; BANDS],
        balance: 0,
        coded,
        intensity,
        dual_stereo,
    };
    let mut balance = 0i32;
    for band in start..coded {
        let n0 = width(band);
        let n = n0 << lm;
        let bit = bits[band] + balance;
        let mut excess;
        if n > 1 {
            excess = (bit - caps[band]).max(0);
            bits[band] = bit - excess;
            let shared = channels == 2 && n > 2 && !dual_stereo && band < intensity;
            let den = c * n + i32::from(shared);
            let nc_log_n = den * (i32::from(t::LOG_N[band]) + (lm_i << BITRES));
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += den << BITRES >> 2;
            }
            if bits[band] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[band] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            let mut fine = (bits[band] + offset + (den << (BITRES - 1))).max(0);
            fine = (fine / den) >> BITRES;
            if c * fine > bits[band] >> BITRES {
                fine = bits[band] >> stereo >> BITRES;
            }
            fine = fine.min(MAX_FINE_BITS);
            out.fine[band] = fine;
            out.fine_priority[band] = fine * (den << BITRES) >= bits[band] + offset;
            bits[band] -= (c * fine) << BITRES;
        } else {
            excess = (bit - (c << BITRES)).max(0);
            bits[band] = bit - excess;
            out.fine[band] = 0;
            out.fine_priority[band] = true;
        }
        // Bits over a band's cap become fine energy bits where they can.
        if excess > 0 {
            let more = (excess >> (stereo + BITRES)).min(MAX_FINE_BITS - out.fine[band]);
            out.fine[band] += more;
            let used = (more * c) << BITRES;
            out.fine_priority[band] = used >= excess - balance;
            excess -= used;
        }
        balance = excess;
        out.pulses[band] = bits[band];
    }
    out.balance = balance;
    // Bands that are not coded keep only fine energy.
    for band in coded..end {
        out.fine[band] = bits[band] >> stereo >> BITRES;
        out.pulses[band] = 0;
        out.fine_priority[band] = out.fine[band] < 1;
    }
    out
}
