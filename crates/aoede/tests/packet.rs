//! Packets taken apart: against the reference library's own parser on
//! made-up packets, valid and not (`docker/opus-ref/packet_fixture.c`), and
//! by hand for each of the standard's rules.

use aoede::packet::{parse, PacketError, MAX_FRAME_BYTES};
use aoede::{Bandwidth, Mode, Toc};

fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
        .collect()
}

/// 400 packets: refused where the reference refuses, and else the same
/// frames, frame length, channels and bandwidth.
#[test]
fn packets_are_taken_apart_as_the_reference_does() {
    let (mut valid, mut invalid) = (0, 0);
    for (number, line) in include_str!("fixtures/packets-1.txt").lines().enumerate() {
        let (packet, wanted) = line.split_once(" = ").unwrap();
        let packet = hex(packet);
        let parsed = parse(&packet);
        if wanted == "invalid" {
            assert!(parsed.is_err(), "line {}: taken, but invalid", number + 1);
            invalid += 1;
            continue;
        }
        let wanted: Vec<usize> = wanted.split(' ').map(|n| n.parse().unwrap()).collect();
        let frames = parsed.unwrap_or_else(|error| panic!("line {}: {error:?}", number + 1));
        assert_eq!(frames.len(), wanted[0], "line {}", number + 1);
        assert_eq!(
            usize::from(frames.toc.frame_samples),
            wanted[1],
            "line {}",
            number + 1
        );
        assert_eq!(
            usize::from(frames.toc.stereo) + 1,
            wanted[2],
            "line {}",
            number + 1
        );
        let audio = match frames.toc.bandwidth {
            Bandwidth::Narrow => 4_000,
            Bandwidth::Medium => 6_000,
            Bandwidth::Wide => 8_000,
            Bandwidth::SuperWide => 12_000,
            Bandwidth::Full => 20_000,
        };
        assert_eq!(audio, wanted[3], "line {}", number + 1);
        let sizes: Vec<usize> = frames.frames().iter().map(|frame| frame.len()).collect();
        assert_eq!(sizes, &wanted[4..], "line {}", number + 1);
        valid += 1;
    }
    assert!(
        valid > 100 && invalid > 100,
        "{valid} valid, {invalid} invalid"
    );
}

#[test]
fn the_first_byte_says_how_the_frames_are_coded() {
    // 20 ms of narrowband SILK, mono, one frame: what a phone sends.
    let toc = Toc::parse(0b0000_1000);
    assert_eq!((toc.mode, toc.bandwidth), (Mode::Silk, Bandwidth::Narrow));
    assert_eq!((toc.frame_samples, toc.stereo, toc.code), (960, false, 0));
    assert_eq!(toc.samples_at(8_000), 160);
    // 20 ms of wideband SILK.
    let toc = Toc::parse(9 << 3);
    assert_eq!((toc.mode, toc.bandwidth), (Mode::Silk, Bandwidth::Wide));
    assert_eq!(toc.samples_at(16_000), 320);
    // Hybrid, fullband, 10 ms, stereo.
    let toc = Toc::parse(14 << 3 | 0x04);
    assert_eq!((toc.mode, toc.bandwidth), (Mode::Hybrid, Bandwidth::Full));
    assert_eq!((toc.frame_samples, toc.stereo), (480, true));
    // CELT, fullband, 2.5 ms.
    let toc = Toc::parse(28 << 3);
    assert_eq!((toc.mode, toc.bandwidth), (Mode::Celt, Bandwidth::Full));
    assert_eq!(toc.frame_samples, 120);
    assert_eq!(Bandwidth::SuperWide.hertz(), 24_000);
}

#[test]
fn each_way_of_packing_frames() {
    // One frame: everything after the first byte.
    let one = parse(&[0x08, 1, 2, 3]).unwrap();
    assert_eq!(one.frames(), [&[1u8, 2, 3][..]]);
    assert_eq!(one.samples_at(8_000), 160);
    // A frame of no bytes was not sent.
    let none = parse(&[0x08]).unwrap();
    assert_eq!(none.frames(), [&[][..]]);
    // Two of equal size.
    let two = parse(&[0x09, 1, 2, 3, 4]).unwrap();
    assert_eq!(two.frames(), [&[1u8, 2][..], &[3, 4][..]]);
    // Two of different size: the first is 1 byte.
    let two = parse(&[0x0a, 1, 9, 8, 7]).unwrap();
    assert_eq!(two.frames(), [&[9u8][..], &[8, 7][..]]);
    // Three of equal size, with two bytes of padding.
    let three = parse(&[0x0b, 0x43, 2, 1, 2, 3, 0, 0]).unwrap();
    assert_eq!(three.frames(), [&[1u8][..], &[2][..], &[3][..]]);
    assert_eq!(three.samples_at(48_000), 2_880);
    // Three of different size: 2, 0 and the rest.
    let three = parse(&[0x0b, 0x83, 2, 0, 5, 6, 7]).unwrap();
    assert_eq!(three.frames(), [&[5u8, 6][..], &[][..], &[7][..]]);
}

#[test]
fn a_packet_that_breaks_a_rule_is_refused() {
    assert_eq!(parse(&[]).unwrap_err(), PacketError::Empty);
    // Two equal frames in an odd number of bytes.
    assert_eq!(parse(&[0x09, 1, 2, 3]).unwrap_err(), PacketError::Truncated);
    // A first frame longer than what is there.
    assert_eq!(parse(&[0x0a, 9, 1, 2]).unwrap_err(), PacketError::Truncated);
    // No frame count, a count of zero, and more than 120 ms.
    assert_eq!(parse(&[0x0b]).unwrap_err(), PacketError::Truncated);
    assert_eq!(parse(&[0x0b, 0]).unwrap_err(), PacketError::BadFrameCount);
    assert_eq!(
        parse(&[0x0b, 7, 0]).unwrap_err(),
        PacketError::BadFrameCount
    );
    // Six frames of 20 ms are exactly 120 ms.
    assert!(parse(&[0x0b, 6]).is_ok());
    // More padding than bytes.
    assert_eq!(
        parse(&[0x0b, 0x41, 5, 1]).unwrap_err(),
        PacketError::Truncated
    );
    // Equal frames that do not divide.
    assert_eq!(
        parse(&[0x0b, 2, 1, 2, 3]).unwrap_err(),
        PacketError::Truncated
    );
    // A frame of more than 1,275 bytes.
    let mut long = vec![0x08];
    long.resize(1 + MAX_FRAME_BYTES, 0);
    assert!(parse(&long).is_ok());
    long.push(0);
    assert_eq!(parse(&long).unwrap_err(), PacketError::FrameTooLong);
}
