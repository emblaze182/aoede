//! What one SILK frame carries, as read from the range decoder: the side
//! information (RFC 6716, sections 4.2.7.3 to 4.2.7.7) and the excitation's
//! pulses (4.2.7.8). Nothing here is turned into filters or sound yet.

use super::tables as t;
use super::{Band, MAX_FRAME, MAX_ORDER, MAX_SUBFRAMES};
use crate::range::RangeDecoder;

/// Blocks of 16 samples the pulses are coded in.
const BLOCK: usize = 16;
const MAX_BLOCKS: usize = MAX_FRAME / BLOCK;
/// The count that says "a low bit follows for every sample of the block".
const MORE_BITS: usize = 17;
/// Largest step a filter residual has in its own table.
const NLSF_STEPS: i32 = 4;

/// How a frame's first values are coded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Coding {
    /// On its own: the first frame of a packet.
    Independent,
    /// On its own, and without long-term scaling: a side channel coming
    /// back within a packet.
    IndependentNoScaling,
    /// As a step from the frame before in the same packet.
    Conditional,
}

/// A frame's kind of signal is 0 for no voice activity, 1 for unvoiced and
/// 2 for voiced speech.
pub(crate) const VOICED: u8 = 2;

/// The side information of one frame, still as indices.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Indices {
    pub signal: u8,
    pub offset: u8,
    pub gains: [u8; MAX_SUBFRAMES],
    /// The first-stage vector, then one residual for each coefficient.
    pub nlsf: [i8; MAX_ORDER + 1],
    /// Quarters; 4 is "no interpolation".
    pub interpolation: u8,
    pub lag: i16,
    pub contour: u8,
    pub periodicity: u8,
    pub ltp: [u8; MAX_SUBFRAMES],
    pub ltp_scale: u8,
    pub seed: u8,
}

/// What reading a frame's indices needs from the frames before it.
#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Carry {
    pub signal: u8,
    pub lag: i16,
}

/// Reads a frame's side information. `active` is the frame's voice
/// activity flag, or true for a low-rate copy.
pub(crate) fn read_indices(
    range: &mut RangeDecoder<'_>,
    band: &Band,
    subframes: usize,
    active: bool,
    coding: Coding,
    carry: &mut Carry,
) -> Indices {
    let mut frame = Indices::default();
    let kind = if active {
        range.decode_icdf(&t::TYPE_OFFSET_ACTIVE_ICDF, 8) + 2
    } else {
        range.decode_icdf(&t::TYPE_OFFSET_INACTIVE_ICDF, 8)
    };
    frame.signal = (kind >> 1) as u8;
    frame.offset = (kind & 1) as u8;

    // Gains: the first on its own in two parts, or as a step; the rest
    // always as steps.
    frame.gains[0] = if coding == Coding::Conditional {
        range.decode_icdf(&t::DELTA_GAIN_ICDF, 8) as u8
    } else {
        let high = range.decode_icdf(&t::GAIN_ICDF[usize::from(frame.signal)], 8);
        (high << 3) as u8 + range.decode_icdf(&t::UNIFORM8_ICDF, 8) as u8
    };
    for gain in &mut frame.gains[1..subframes] {
        *gain = range.decode_icdf(&t::DELTA_GAIN_ICDF, 8) as u8;
    }

    // The short-term filter: a vector of the first book, then a residual
    // for each coefficient with a table the vector picks.
    let voiced_half = usize::from(frame.signal >> 1) * 32;
    let first = range.decode_icdf(&band.book.cb1_icdf[voiced_half..], 8);
    frame.nlsf[0] = first as i8;
    let choice = band.book.choice(first);
    for at in 0..band.order {
        let table = &band.book.cb2_icdf[usize::from(choice.tables[at])..];
        let mut step = range.decode_icdf(table, 8) as i32;
        if step == 0 {
            step -= range.decode_icdf(&t::NLSF_EXT_ICDF, 8) as i32;
        } else if step == 2 * NLSF_STEPS {
            step += range.decode_icdf(&t::NLSF_EXT_ICDF, 8) as i32;
        }
        frame.nlsf[at + 1] = (step - NLSF_STEPS) as i8;
    }
    frame.interpolation = if subframes == MAX_SUBFRAMES {
        range.decode_icdf(&t::NLSF_INTERPOLATION_ICDF, 8) as u8
    } else {
        4
    };

    if frame.signal == VOICED {
        // The pitch lag: a step from the last frame's, or in full.
        let mut absolute = true;
        if coding == Coding::Conditional && carry.signal == VOICED {
            let step = range.decode_icdf(&t::PITCH_DELTA_ICDF, 8) as i16;
            if step > 0 {
                frame.lag = carry.lag.wrapping_add(step - 9);
                absolute = false;
            }
        }
        if absolute {
            let coarse = range.decode_icdf(&t::PITCH_LAG_ICDF, 8) as i16;
            let fine = range.decode_icdf(band.lag_low_icdf, 8) as i16;
            frame.lag = coarse * (band.khz as i16 >> 1) + fine;
        }
        carry.lag = frame.lag;
        let contours = if subframes == MAX_SUBFRAMES {
            band.contour_icdf
        } else {
            band.contour_10ms_icdf
        };
        frame.contour = range.decode_icdf(contours, 8) as u8;

        // The long-term filter: a book for the frame, a vector for each
        // subframe.
        frame.periodicity = range.decode_icdf(&t::LTP_PERIODICITY_ICDF, 8) as u8;
        let gains: &[u8] = match frame.periodicity {
            0 => &t::LTP_GAIN_ICDF_0,
            1 => &t::LTP_GAIN_ICDF_1,
            _ => &t::LTP_GAIN_ICDF_2,
        };
        for index in &mut frame.ltp[..subframes] {
            *index = range.decode_icdf(gains, 8) as u8;
        }
        if coding == Coding::Independent {
            frame.ltp_scale = range.decode_icdf(&t::LTP_SCALE_ICDF, 8) as u8;
        }
    }
    carry.signal = frame.signal;
    frame.seed = range.decode_icdf(&t::UNIFORM4_ICDF, 8) as u8;
    frame
}

/// Reads a frame's pulses into `pulses`, signed, one for each sample.
/// `pulses` holds whole blocks: `length` rounded up to 16.
pub(crate) fn read_pulses(
    range: &mut RangeDecoder<'_>,
    pulses: &mut [i16],
    signal: u8,
    offset: u8,
    length: usize,
) {
    let level = range.decode_icdf(&t::RATE_LEVELS_ICDF[usize::from(signal >> 1)], 8);
    let blocks = length.div_ceil(BLOCK);
    debug_assert!(pulses.len() >= blocks * BLOCK);

    // How many pulses each block has, and for how many low bits its
    // samples are extended.
    let mut counts = [0u8; MAX_BLOCKS];
    let mut low_bits = [0u8; MAX_BLOCKS];
    let table = &t::PULSES_PER_BLOCK_ICDF[level];
    for (count, bits) in counts.iter_mut().zip(&mut low_bits).take(blocks) {
        let mut pulses_here = range.decode_icdf(table, 8);
        while pulses_here == MORE_BITS {
            *bits += 1;
            // After ten low bits the escape is no longer on offer.
            let last = &t::PULSES_PER_BLOCK_ICDF[9][usize::from(*bits == 10)..];
            pulses_here = range.decode_icdf(last, 8);
        }
        *count = pulses_here as u8;
    }

    // Where in each block the pulses lie.
    for (block, &count) in pulses.chunks_exact_mut(BLOCK).zip(&counts).take(blocks) {
        if count > 0 {
            read_block(range, block, count);
        } else {
            block.fill(0);
        }
    }

    // The low bits of large pulses.
    for (block, &bits) in pulses.chunks_exact_mut(BLOCK).zip(&low_bits).take(blocks) {
        if bits > 0 {
            for pulse in block {
                let mut magnitude = i32::from(*pulse);
                for _ in 0..bits {
                    magnitude = (magnitude << 1) + range.decode_icdf_pair(t::LSB_ICDF[0], 8) as i32;
                }
                *pulse = magnitude as i16;
            }
        }
    }

    // The signs, with a chance that depends on the frame's kind and on how
    // many pulses the block has.
    let row = 7 * (usize::from(offset) + (usize::from(signal) << 1));
    let signs = &t::SIGN_ICDF[row..row + 7];
    let signed_blocks = (length + BLOCK / 2) / BLOCK;
    for ((block, &count), &bits) in pulses
        .chunks_exact_mut(BLOCK)
        .zip(&counts)
        .zip(&low_bits)
        .take(signed_blocks)
    {
        if count == 0 && bits == 0 {
            continue;
        }
        // Where the block's pulses are, gathered without a branch on any
        // of them; then a sign for each. Symbol 0 is "negative".
        let negative = signs[usize::from(count.min(6))];
        let mut places = [0u8; BLOCK];
        let mut found = 0;
        for (at, &pulse) in block.iter().enumerate() {
            places[found] = at as u8;
            found += usize::from(pulse > 0);
        }
        for &place in &places[..found] {
            let sign = range.decode_icdf_pair(negative, 8) as i16;
            block[usize::from(place)] *= 2 * sign - 1;
        }
    }
}

/// Places `count` pulses in a block of 16 by halving: how many fall in the
/// first half of the block, of each half, and so on down to single samples.
fn read_block(range: &mut RangeDecoder<'_>, block: &mut [i16], count: u8) {
    #[inline(always)]
    fn split(range: &mut RangeDecoder<'_>, total: u8, table: &[u8; 152]) -> (u8, u8) {
        // A row has one entry more than there are pulses to split, the
        // last of them zero. Most splits are of a few pulses and close to
        // even, which a branch on the symbol would guess badly; and a
        // split of no pulses reads nothing, with no branch for it either.
        if total == 0 {
            return (0, 0);
        }
        let row = usize::from(t::SHELL_OFFSETS[usize::from(total)]);
        let first = if total <= 3 {
            let entries = [
                if total > 0 { table[row] } else { 0 },
                if total > 1 { table[row + 1] } else { 0 },
                if total > 2 { table[row + 2] } else { 0 },
            ];
            range.decode_icdf_short(entries, 8)
        } else {
            range.decode_icdf(&table[row..], 8)
        } as u8;
        (first, total.wrapping_sub(first))
    }
    let eights = split(range, count, &t::SHELL_TABLE_3);
    for (half, eight) in [eights.0, eights.1].into_iter().enumerate() {
        let fours = split(range, eight, &t::SHELL_TABLE_2);
        for (quarter, four) in [fours.0, fours.1].into_iter().enumerate() {
            let pairs = split(range, four, &t::SHELL_TABLE_1);
            for (eighth, pair) in [pairs.0, pairs.1].into_iter().enumerate() {
                let ones = split(range, pair, &t::SHELL_TABLE_0);
                let at = 8 * half + 4 * quarter + 2 * eighth;
                block[at] = i16::from(ones.0);
                block[at + 1] = i16::from(ones.1);
            }
        }
    }
}
