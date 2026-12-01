//! Writing one SILK frame: its side information and its pulses, the
//! counterpart of `frame` (RFC 6716, sections 4.2.7.3 to 4.2.7.8).
//!
//! What is written is fixed by the indices and pulses, with one choice
//! left to the encoder: the rate level, the table by which the blocks'
//! pulse counts are coded. The cheapest is taken.

use super::frame::{Carry, Coding, Indices, VOICED};
use super::tables as t;
use super::{Band, MAX_FRAME, MAX_SUBFRAMES};
use crate::range_encoder::RangeEncoder;

const BLOCK: usize = 16;
const MAX_BLOCKS: usize = MAX_FRAME / BLOCK;
/// The most pulses each level of a block's halving may hold: pairs,
/// fours, eights, the block.
const MOST: [i32; 4] = [8, 10, 12, 16];
const NLSF_STEPS: i32 = 4;

/// Writes a frame's side information. `copy` says the frame is a low-rate
/// copy, which is always coded as active.
pub(crate) fn write_indices(
    range: &mut RangeEncoder<'_>,
    band: &Band,
    subframes: usize,
    frame: &Indices,
    copy: bool,
    coding: Coding,
    carry: &mut Carry,
) {
    let kind = 2 * usize::from(frame.signal) + usize::from(frame.offset);
    if copy || kind >= 2 {
        range.encode_icdf(kind - 2, &t::TYPE_OFFSET_ACTIVE_ICDF, 8);
    } else {
        range.encode_icdf(kind, &t::TYPE_OFFSET_INACTIVE_ICDF, 8);
    }

    if coding == Coding::Conditional {
        range.encode_icdf(usize::from(frame.gains[0]), &t::DELTA_GAIN_ICDF, 8);
    } else {
        let table = &t::GAIN_ICDF[usize::from(frame.signal)];
        range.encode_icdf(usize::from(frame.gains[0] >> 3), table, 8);
        range.encode_icdf(usize::from(frame.gains[0] & 7), &t::UNIFORM8_ICDF, 8);
    }
    for &gain in &frame.gains[1..subframes] {
        range.encode_icdf(usize::from(gain), &t::DELTA_GAIN_ICDF, 8);
    }

    let first = frame.nlsf[0] as usize;
    let voiced_half = usize::from(frame.signal >> 1) * 32;
    range.encode_icdf(first, &band.book.cb1_icdf[voiced_half..], 8);
    let choice = band.book.choice(first);
    for at in 0..band.order {
        let table = &band.book.cb2_icdf[usize::from(choice.tables[at])..];
        let step = i32::from(frame.nlsf[at + 1]);
        if step >= NLSF_STEPS {
            range.encode_icdf(2 * NLSF_STEPS as usize, table, 8);
            range.encode_icdf((step - NLSF_STEPS) as usize, &t::NLSF_EXT_ICDF, 8);
        } else if step <= -NLSF_STEPS {
            range.encode_icdf(0, table, 8);
            range.encode_icdf((-step - NLSF_STEPS) as usize, &t::NLSF_EXT_ICDF, 8);
        } else {
            range.encode_icdf((step + NLSF_STEPS) as usize, table, 8);
        }
    }
    if subframes == MAX_SUBFRAMES {
        range.encode_icdf(
            usize::from(frame.interpolation),
            &t::NLSF_INTERPOLATION_ICDF,
            8,
        );
    }

    if frame.signal == VOICED {
        // The lag as a step from the last frame's where that is small.
        let mut absolute = true;
        if coding == Coding::Conditional && carry.signal == VOICED {
            let step = i32::from(frame.lag) - i32::from(carry.lag);
            if (-8..=11).contains(&step) {
                range.encode_icdf((step + 9) as usize, &t::PITCH_DELTA_ICDF, 8);
                absolute = false;
            } else {
                range.encode_icdf(0, &t::PITCH_DELTA_ICDF, 8);
            }
        }
        if absolute {
            let unit = (band.khz >> 1) as i32;
            let coarse = i32::from(frame.lag) / unit;
            let fine = i32::from(frame.lag) - coarse * unit;
            range.encode_icdf(coarse as usize, &t::PITCH_LAG_ICDF, 8);
            range.encode_icdf(fine as usize, band.lag_low_icdf, 8);
        }
        carry.lag = frame.lag;
        let contours = if subframes == MAX_SUBFRAMES {
            band.contour_icdf
        } else {
            band.contour_10ms_icdf
        };
        range.encode_icdf(usize::from(frame.contour), contours, 8);

        range.encode_icdf(usize::from(frame.periodicity), &t::LTP_PERIODICITY_ICDF, 8);
        let gains: &[u8] = match frame.periodicity {
            0 => &t::LTP_GAIN_ICDF_0,
            1 => &t::LTP_GAIN_ICDF_1,
            _ => &t::LTP_GAIN_ICDF_2,
        };
        for &index in &frame.ltp[..subframes] {
            range.encode_icdf(usize::from(index), gains, 8);
        }
        if coding == Coding::Independent {
            range.encode_icdf(usize::from(frame.ltp_scale), &t::LTP_SCALE_ICDF, 8);
        }
    }
    carry.signal = frame.signal;
    range.encode_icdf(usize::from(frame.seed), &t::UNIFORM4_ICDF, 8);
}

/// Writes a frame's pulses: `length` of them, each within 8 bits.
pub(crate) fn write_pulses(
    range: &mut RangeEncoder<'_>,
    pulses: &[i8],
    signal: u8,
    offset: u8,
    length: usize,
) {
    let blocks = length.div_ceil(BLOCK);
    let mut magnitudes = [0i32; MAX_FRAME];
    for (magnitude, &pulse) in magnitudes[..length].iter_mut().zip(pulses) {
        *magnitude = i32::from(pulse).abs();
    }

    // A block whose pulses are too many at some level of its halving is
    // coded with its low bits apart, as often as it takes.
    let mut counts = [0i32; MAX_BLOCKS];
    let mut shifts = [0u32; MAX_BLOCKS];
    for ((block, count), shift) in magnitudes
        .chunks_exact_mut(BLOCK)
        .zip(&mut counts)
        .zip(&mut shifts)
        .take(blocks)
    {
        loop {
            match block_sum(block) {
                Some(sum) => {
                    *count = sum;
                    break;
                }
                None => {
                    *shift += 1;
                    for magnitude in block.iter_mut() {
                        *magnitude >>= 1;
                    }
                }
            }
        }
    }

    // The rate level that codes the counts in the fewest bits.
    let voiced = usize::from(signal >> 1);
    let mut level = 0;
    let mut least = i32::MAX;
    for (candidate, costs) in t::PULSES_PER_BLOCK_BITS_Q5.iter().enumerate() {
        let mut bits = i32::from(t::RATE_LEVELS_BITS_Q5[voiced][candidate]);
        for (&count, &shift) in counts.iter().zip(&shifts).take(blocks) {
            bits += i32::from(costs[if shift > 0 { 17 } else { count as usize }]);
        }
        if bits < least {
            least = bits;
            level = candidate;
        }
    }
    range.encode_icdf(level, &t::RATE_LEVELS_ICDF[voiced], 8);
    let table = &t::PULSES_PER_BLOCK_ICDF[level];
    let last = &t::PULSES_PER_BLOCK_ICDF[9];
    for (&count, &shift) in counts.iter().zip(&shifts).take(blocks) {
        if shift == 0 {
            range.encode_icdf(count as usize, table, 8);
        } else {
            range.encode_icdf(17, table, 8);
            for _ in 0..shift - 1 {
                range.encode_icdf(17, last, 8);
            }
            // After ten low bits the escape is no longer on offer, and
            // the table is read from its second entry.
            let from = usize::from(shift == 10);
            range.encode_icdf(count as usize, &last[from..], 8);
        }
    }

    // Where in each block the pulses lie.
    for (block, &count) in magnitudes.chunks_exact(BLOCK).zip(&counts).take(blocks) {
        if count > 0 {
            write_block(range, block);
        }
    }

    // The low bits that were set apart, highest first.
    for (block, &shift) in pulses.chunks(BLOCK).zip(&shifts).take(blocks) {
        if shift == 0 {
            continue;
        }
        for k in 0..BLOCK {
            let magnitude = block.get(k).map_or(0, |&pulse| i32::from(pulse).abs());
            for bit in (0..shift).rev() {
                range.encode_icdf(((magnitude >> bit) & 1) as usize, &t::LSB_ICDF, 8);
            }
        }
    }

    // The signs.
    let row = 7 * (usize::from(offset) + (usize::from(signal) << 1));
    let signs = &t::SIGN_ICDF[row..row + 7];
    let signed_blocks = (length + BLOCK / 2) / BLOCK;
    for (block, &count) in pulses.chunks(BLOCK).zip(&counts).take(signed_blocks) {
        if count <= 0 {
            continue;
        }
        let table = [signs[(count & 0x1F).min(6) as usize], 0];
        for &pulse in block {
            if pulse != 0 {
                range.encode_icdf(usize::from(pulse > 0), &table, 8);
            }
        }
    }
}

/// A block's pulse count, or none if at some level of its halving a part
/// holds more than that level may.
fn block_sum(block: &[i32]) -> Option<i32> {
    let mut sums = [0i32; BLOCK];
    sums.copy_from_slice(block);
    let mut len = BLOCK;
    for most in MOST {
        len /= 2;
        for at in 0..len {
            let sum = sums[2 * at] + sums[2 * at + 1];
            if sum > most {
                return None;
            }
            sums[at] = sum;
        }
    }
    Some(sums[0])
}

/// Writes where a block's pulses lie, by halving: how many of each part's
/// pulses fall in its first half.
fn write_block(range: &mut RangeEncoder<'_>, block: &[i32]) {
    let mut pairs = [0i32; 8];
    let mut fours = [0i32; 4];
    let mut eights = [0i32; 2];
    for at in 0..8 {
        pairs[at] = block[2 * at] + block[2 * at + 1];
    }
    for at in 0..4 {
        fours[at] = pairs[2 * at] + pairs[2 * at + 1];
    }
    for at in 0..2 {
        eights[at] = fours[2 * at] + fours[2 * at + 1];
    }
    let total = eights[0] + eights[1];
    let mut split = |first: i32, total: i32, table: &[u8; 152]| {
        if total > 0 {
            let row = usize::from(t::SHELL_OFFSETS[total as usize]);
            range.encode_icdf(first as usize, &table[row..], 8);
        }
    };
    split(eights[0], total, &t::SHELL_TABLE_3);
    for half in 0..2 {
        split(fours[2 * half], eights[half], &t::SHELL_TABLE_2);
        for quarter in 2 * half..2 * half + 2 {
            split(pairs[2 * quarter], fours[quarter], &t::SHELL_TABLE_1);
            for eighth in 2 * quarter..2 * quarter + 2 {
                split(block[2 * eighth], pairs[eighth], &t::SHELL_TABLE_0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame::{read_indices, read_pulses};
    use super::super::Rate;
    use super::*;
    use crate::packet;
    use crate::range::RangeDecoder;

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len() / 2)
            .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
            .collect()
    }

    /// Every packet of a fixture is read into indices and pulses and
    /// written again: the bytes must be the reference encoder's.
    fn rewrite(fixture: &str) -> usize {
        let mut carry_read = Carry::default();
        let mut carry_write = Carry::default();
        let mut packets = 0;
        for line in fixture.lines().skip(1) {
            let bytes = hex(line.split(' ').next().unwrap());
            if bytes.len() <= 2 {
                continue;
            }
            let frames = packet::parse(&bytes).unwrap();
            let data = frames.frames()[0];
            let rate = match frames.toc.bandwidth {
                crate::Bandwidth::Narrow => Rate::Hz8000,
                crate::Bandwidth::Medium => Rate::Hz12000,
                _ => Rate::Hz16000,
            };
            let band = rate.band();
            let (count, subframes) = match frames.toc.frame_samples {
                480 => (1, 2),
                960 => (1, 4),
                1_920 => (2, 4),
                _ => (3, 4),
            };
            let length = subframes * 5 * band.khz;
            let mut reader = RangeDecoder::new(data);
            let mut buffer = [0u8; 1_275];
            let mut writer = RangeEncoder::new(&mut buffer);

            let mut active = [false; 3];
            for flag in &mut active[..count] {
                *flag = reader.decode_bit_logp(1);
                writer.encode_bit_logp(*flag, 1);
            }
            let has_copies = reader.decode_bit_logp(1);
            writer.encode_bit_logp(has_copies, 1);
            let mut copies = [false; 3];
            if has_copies {
                let table: &[u8] = match count {
                    1 => &[],
                    2 => &t::LBRR_FLAGS_2_ICDF,
                    _ => &t::LBRR_FLAGS_3_ICDF,
                };
                let bits = if count == 1 {
                    1
                } else {
                    let symbol = reader.decode_icdf(table, 8);
                    writer.encode_icdf(symbol, table, 8);
                    symbol + 1
                };
                for (at, copy) in copies[..count].iter_mut().enumerate() {
                    *copy = (bits >> at) & 1 == 1;
                }
            }
            let mut pulses = [0i16; MAX_FRAME];
            let mut small = [0i8; MAX_FRAME];
            let mut both = |reader: &mut RangeDecoder<'_>,
                            writer: &mut RangeEncoder<'_>,
                            active: bool,
                            copy: bool,
                            coding: Coding| {
                let indices =
                    read_indices(reader, band, subframes, active, coding, &mut carry_read);
                read_pulses(reader, &mut pulses, indices.signal, indices.offset, length);
                for (to, &from) in small.iter_mut().zip(&pulses) {
                    *to = from as i8;
                }
                write_indices(
                    writer,
                    band,
                    subframes,
                    &indices,
                    copy,
                    coding,
                    &mut carry_write,
                );
                write_pulses(
                    writer,
                    &small[..length],
                    indices.signal,
                    indices.offset,
                    length,
                );
            };
            for at in 0..count {
                if copies[at] {
                    let coding = if at > 0 && copies[at - 1] {
                        Coding::Conditional
                    } else {
                        Coding::Independent
                    };
                    both(&mut reader, &mut writer, true, true, coding);
                }
            }
            for (at, &active) in active[..count].iter().enumerate() {
                let coding = if at == 0 {
                    Coding::Independent
                } else {
                    Coding::Conditional
                };
                both(&mut reader, &mut writer, active, false, coding);
            }
            assert_eq!(writer.tell(), reader.tell(), "packet {packets}: bits");
            let used = (writer.tell() as usize + 7) >> 3;
            writer.finish();
            assert_eq!(writer.range(), reader.range(), "packet {packets}: range");
            // The reference leaves off the zero bytes at a frame's end.
            let mut written = &buffer[..used];
            while written.len() > 2 && written.last() == Some(&0) {
                written = &written[..written.len() - 1];
            }
            let mut wanted = data;
            while wanted.len() > 2 && wanted.last() == Some(&0) {
                wanted = &wanted[..wanted.len() - 1];
            }
            assert_eq!(written, wanted, "packet {packets}: bytes");
            packets += 1;
        }
        packets
    }

    #[test]
    fn frames_are_written_as_the_reference_wrote_them() {
        for (fixture, least) in [
            (include_str!("../../tests/fixtures/silk-nb-20.txt"), 190),
            (include_str!("../../tests/fixtures/silk-wb-20.txt"), 190),
            (include_str!("../../tests/fixtures/silk-mb-20.txt"), 140),
            (include_str!("../../tests/fixtures/silk-nb-10.txt"), 190),
            (include_str!("../../tests/fixtures/silk-wb-10.txt"), 190),
            (include_str!("../../tests/fixtures/silk-mb-10.txt"), 190),
            (include_str!("../../tests/fixtures/silk-nb-40.txt"), 95),
            (include_str!("../../tests/fixtures/silk-wb-60.txt"), 60),
            (include_str!("../../tests/fixtures/silk-nb-20-fec.txt"), 140),
            (include_str!("../../tests/fixtures/silk-wb-60-fec.txt"), 60),
            (
                include_str!("../../tests/fixtures/silk-nb-20-high.txt"),
                140,
            ),
            (include_str!("../../tests/fixtures/silk-wb-20-low.txt"), 140),
        ] {
            let packets = rewrite(fixture);
            assert!(packets >= least, "{packets} packets rewritten");
        }
    }
}
