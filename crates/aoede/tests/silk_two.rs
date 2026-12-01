//! SILK given out as two channels, against the reference library's decoder
//! (`docker/opus-ref/opus_fixture.c` with OUTS 2): the samples, left and
//! right in turn, must be the reference's to the bit, through streams of
//! two coded channels and of one, changes between them, lost packets and
//! packets recovered from the next one's low-rate copy.

use aoede::packet::{self, Bandwidth};
use aoede::silk::{Decoder, Output, Rate};
use aoede::RangeDecoder;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|at| u8::from_str_radix(&text[2 * at..2 * at + 2], 16).unwrap())
        .collect()
}

fn rate_of(bandwidth: Bandwidth) -> Rate {
    match bandwidth {
        Bandwidth::Narrow => Rate::Hz8000,
        Bandwidth::Medium => Rate::Hz12000,
        _ => Rate::Hz16000,
    }
}

/// Replays a fixture and returns its packets, and how many were lost and
/// how many recovered.
fn replay(fixture: &str) -> (usize, usize, usize) {
    let mut lines = fixture.lines();
    let head: Vec<&str> = lines.next().unwrap().split(' ').collect();
    assert_eq!((head[0], head[1], head[7]), ("opus", "silk", "2"));
    let hertz: usize = head[6].parse().unwrap();
    let mut decoder = Decoder::two_channels(match hertz {
        8_000 => Output::Hz8000,
        12_000 => Output::Hz12000,
        16_000 => Output::Hz16000,
        24_000 => Output::Hz24000,
        _ => Output::Hz48000,
    });
    let lines: Vec<&str> = lines.collect();
    let (mut lost, mut recovered) = (0, 0);
    for (number, line) in lines.iter().enumerate() {
        let fields: Vec<&str> = line.split(' ').collect();
        let wanted: Vec<i16> = hex(fields[3])
            .chunks_exact(2)
            .map(|pair| i16::from_be_bytes([pair[0], pair[1]]))
            .collect();
        let milliseconds = wanted.len() / 2 * 1000 / hertz;
        let mut out = vec![0i16; wanted.len()];
        let written = match fields[0] {
            "-" => {
                lost += 1;
                decoder.conceal(milliseconds, &mut out)
            }
            "+" => {
                recovered += 1;
                let next = hex(lines[number + 1].split(' ').next().unwrap());
                let frames = packet::parse(&next).unwrap();
                let mut range = RangeDecoder::new(frames.frames()[0]);
                decoder
                    .recover(
                        &mut range,
                        rate_of(frames.toc.bandwidth),
                        milliseconds,
                        frames.toc.stereo,
                        &mut out,
                    )
                    .unwrap()
            }
            packet => {
                let bytes = hex(packet);
                let frames = packet::parse(&bytes).unwrap();
                assert_eq!(frames.len(), 1);
                let mut range = RangeDecoder::new(frames.frames()[0]);
                let written = decoder
                    .decode(
                        &mut range,
                        rate_of(frames.toc.bandwidth),
                        milliseconds,
                        frames.toc.stereo,
                        &mut out,
                    )
                    .unwrap();
                let wanted_range: u32 = fields[1].parse().unwrap();
                assert_eq!(range.range(), wanted_range, "packet {number}: range");
                written
            }
        };
        assert_eq!(written, wanted.len(), "packet {number}: samples");
        if out != wanted {
            let at = out.iter().zip(&wanted).position(|(a, b)| a != b).unwrap();
            panic!(
                "packet {number} ({}): sample {at} of {} is {}, the reference's {}",
                &fields[0][..1],
                wanted.len(),
                out[at],
                wanted[at]
            );
        }
    }
    (lines.len(), lost, recovered)
}

macro_rules! fixture {
    ($name:literal) => {
        ($name, include_str!(concat!("fixtures/", $name, ".txt")))
    };
}

#[test]
fn two_coded_channels_are_given_out_as_left_and_right() {
    for (name, fixture, packets) in [
        (fixture!("silk-wb-20-two-to-16-two"), 100),
        (fixture!("silk-nb-60-two-to-8-two"), 50),
        (fixture!("silk-mb-10-two-to-48-two"), 100),
    ]
    .map(|((name, fixture), packets)| (name, fixture, packets))
    {
        assert_eq!(replay(fixture), (packets, 0, 0), "{name}");
    }
}

#[test]
fn one_coded_channel_is_given_out_twice() {
    assert_eq!(
        replay(include_str!("fixtures/silk-wb-20-one-to-16-two.txt")),
        (50, 0, 0)
    );
}

#[test]
fn changes_between_one_coded_channel_and_two_are_followed() {
    assert_eq!(
        replay(include_str!("fixtures/silk-wb-20-flip-to-16-two.txt")),
        (150, 0, 0)
    );
    assert_eq!(
        replay(include_str!("fixtures/silk-wb-20-flip-loss-to-24-two.txt")),
        (150, 14, 0)
    );
}

#[test]
fn lost_packets_are_concealed_or_recovered_in_both_channels() {
    assert_eq!(
        replay(include_str!("fixtures/silk-wb-20-two-loss-to-16-two.txt")),
        (100, 7, 0)
    );
    assert_eq!(
        replay(include_str!(
            "fixtures/silk-wb-20-two-recover-to-16-two.txt"
        )),
        (99, 0, 6)
    );
}
