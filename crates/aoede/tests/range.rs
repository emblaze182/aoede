//! The range decoder against the reference library's: fixtures made in the
//! rig with libopus's own encoder and decoder (`docker/opus-ref/ec_fixture.c`),
//! replayed here symbol by symbol.

use aoede::{RangeDecoder, RangeEncoder};

fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
        .collect()
}

/// Replays a fixture: every symbol, and after each the bits used, whole and
/// in eighths, must be the reference decoder's; at the end its range and
/// whether it saw an error. Returns the symbols read, and whether the
/// encoder had run out of room.
fn replay(fixture: &str) -> (usize, bool) {
    let mut lines = fixture.lines();
    let bytes = hex(lines.next().unwrap().strip_prefix("bytes ").unwrap());
    let mut decoder = RangeDecoder::new(&bytes);
    assert_eq!(decoder.tell(), 1, "one bit is used before any symbol");
    for (number, line) in lines.enumerate() {
        let fields: Vec<&str> = line.split(' ').collect();
        let numbers = |from: usize| -> Vec<u32> {
            fields[from..]
                .iter()
                .filter(|field| **field != "=")
                .map(|field| field.parse().unwrap())
                .collect()
        };
        if fields[0] == "final" {
            // The range, the decoder's error and the encoder's, which is
            // -1 when it ran out of room.
            assert_eq!(
                decoder.range(),
                fields[1].parse::<u32>().unwrap(),
                "final range"
            );
            assert_eq!(decoder.error(), fields[2] != "0", "error flag");
            return (number, fields[3] != "0");
        }
        let at = fields.iter().position(|field| *field == "=").unwrap();
        let arguments: Vec<u32> = fields[1..at].iter().map(|f| f.parse().unwrap()).collect();
        let wanted = numbers(at + 1);
        let (value, tells) = match fields[0] {
            "icdf" => {
                let table: Vec<u8> = arguments[1..].iter().map(|&entry| entry as u8).collect();
                let value = decoder.decode_icdf(&table, arguments[0]) as u32;
                (value, &wanted[1..])
            }
            "logp" => (
                u32::from(decoder.decode_bit_logp(arguments[0])),
                &wanted[1..],
            ),
            "uint" => (decoder.decode_uint(arguments[0]), &wanted[1..]),
            "bits" => (decoder.decode_bits(arguments[0]), &wanted[1..]),
            "split" => {
                let value = decoder.decode(arguments[0]);
                decoder.update(wanted[1], wanted[2], arguments[0]);
                (value, &wanted[3..])
            }
            other => panic!("{other}"),
        };
        assert_eq!(value, wanted[0], "line {}: {line}", number + 2);
        assert_eq!(
            (decoder.tell(), decoder.tell_frac()),
            (tells[0], tells[1]),
            "bits used after line {}: {line}",
            number + 2
        );
    }
    panic!("no final line");
}

/// 3,000 symbols of every kind in a buffer with room to spare.
#[test]
fn every_kind_of_symbol_is_read_as_the_reference_reads_it() {
    assert_eq!(replay(include_str!("fixtures/range-1.txt")), (3_000, false));
}

/// 400 symbols where the encoder had room for far fewer: the range coder
/// and the raw bits run into each other and past the ends. What comes out
/// is no longer what went in, but it is exactly what the reference reads,
/// zeros past the end included.
#[test]
fn a_stream_that_overran_is_read_as_the_reference_reads_it() {
    assert_eq!(replay(include_str!("fixtures/range-2.txt")), (400, true));
}

/// An empty frame reads as zeros and never fails.
#[test]
fn an_empty_frame_reads_as_zeros() {
    let mut decoder = RangeDecoder::new(&[]);
    assert!(decoder.is_empty());
    for _ in 0..100 {
        decoder.decode_icdf(&[128, 0], 8);
        decoder.decode_bits(7);
        decoder.decode_uint(1000);
    }
    assert!(decoder.tell() > 100);
}

/// The readers without a branch on the symbol read what the general one
/// reads: two decoders over the same made-up bytes, one with `decode_icdf`
/// and one with `decode_icdf_pair` or `decode_icdf_short`, stay in step
/// through tables of one to four symbols.
#[test]
fn the_readers_without_a_branch_read_as_the_general_one() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 33) as u32
    };
    let mut symbols = 0;
    for _ in 0..200 {
        let bytes: Vec<u8> = (0..next() % 120).map(|_| next() as u8).collect();
        let mut general = RangeDecoder::new(&bytes);
        let mut direct = RangeDecoder::new(&bytes);
        for _ in 0..400 {
            // A falling table of one to four symbols, ending in zero.
            let length = 1 + next() as usize % 4;
            let first = 3 + next() % 253;
            let second = 2 + next() % (first - 2);
            let third = 1 + next() % (second - 1);
            let mut table = [0u8; 4];
            for (entry, value) in table[..length - 1].iter_mut().zip([first, second, third]) {
                *entry = value as u8;
            }
            let wanted = general.decode_icdf(&table[..length], 8);
            let got = if length == 2 && next() % 2 == 0 {
                direct.decode_icdf_pair(table[0], 8)
            } else {
                direct.decode_icdf_short([table[0], table[1], table[2]], 8)
            };
            assert_eq!(got, wanted, "symbol of {:?}", &table[..length]);
            assert_eq!(direct.range(), general.range());
            assert_eq!(direct.tell_frac(), general.tell_frac());
            symbols += 1;
        }
    }
    assert_eq!(symbols, 80_000);
}

/// The encoder writes the fixture's symbols into the fixture's bytes: the
/// reference encoder made those bytes from these symbols.
#[test]
fn the_encoder_writes_the_bytes_the_reference_wrote() {
    let fixture = include_str!("fixtures/range-1.txt");
    let mut lines = fixture.lines();
    let wanted = hex(lines.next().unwrap().strip_prefix("bytes ").unwrap());
    let mut bytes = vec![0xAAu8; wanted.len()];
    let mut encoder = RangeEncoder::new(&mut bytes);
    let mut symbols = 0;
    for line in lines {
        let fields: Vec<&str> = line.split(' ').collect();
        if fields[0] == "final" {
            encoder.finish();
            assert!(!encoder.error());
            assert_eq!(encoder.range(), fields[1].parse::<u32>().unwrap());
            break;
        }
        let at = fields.iter().position(|field| *field == "=").unwrap();
        let arguments: Vec<u32> = fields[1..at].iter().map(|f| f.parse().unwrap()).collect();
        let results: Vec<u32> = fields[at + 1..]
            .iter()
            .map(|f| f.parse().unwrap())
            .collect();
        let tells = match fields[0] {
            "icdf" => {
                let table: Vec<u8> = arguments[1..].iter().map(|&entry| entry as u8).collect();
                encoder.encode_icdf(results[0] as usize, &table, arguments[0]);
                &results[1..]
            }
            "logp" => {
                encoder.encode_bit_logp(results[0] != 0, arguments[0]);
                &results[1..]
            }
            "uint" => {
                encoder.encode_uint(results[0], arguments[0]);
                &results[1..]
            }
            "bits" => {
                encoder.encode_bits(results[0], arguments[0]);
                &results[1..]
            }
            "split" => {
                encoder.encode(results[1], results[2], arguments[0]);
                &results[3..]
            }
            other => panic!("unknown symbol {other}"),
        };
        assert_eq!(encoder.tell(), tells[0], "bits used after symbol {symbols}");
        assert_eq!(
            encoder.tell_frac(),
            tells[1],
            "eighths after symbol {symbols}"
        );
        symbols += 1;
    }
    assert_eq!(symbols, 3_000);
    assert_eq!(bytes, wanted);
}
