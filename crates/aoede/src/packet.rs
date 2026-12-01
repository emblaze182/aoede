//! An Opus packet taken apart (RFC 6716 3).
//!
//! A packet starts with one byte, the TOC, which says how its frames are
//! coded (SILK, CELT or both), their audio bandwidth, their length, mono or
//! stereo, and how many there are: one, two of equal size, two of different
//! size, or any number up to 120 ms in all. The frames follow, each for one
//! decoder call. A frame of no bytes is one that was not sent: the decoder
//! conceals it.
//!
//! Nothing is copied: `Frames` holds slices of the packet. A packet that
//! breaks one of the standard's rules (3.4, R1 to R7) is refused whole.

/// How a frame is coded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Linear prediction, for speech up to wideband.
    Silk,
    /// SILK up to 8 kHz with CELT above it.
    Hybrid,
    /// The transform codec, for music and low delay.
    Celt,
}

/// The audio bandwidth a frame carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Bandwidth {
    /// 4 kHz of audio, sampled at 8 kHz.
    Narrow,
    /// 6 kHz, sampled at 12 kHz.
    Medium,
    /// 8 kHz, sampled at 16 kHz.
    Wide,
    /// 12 kHz, sampled at 24 kHz.
    SuperWide,
    /// 20 kHz, sampled at 48 kHz.
    Full,
}

impl Bandwidth {
    /// The rate the bandwidth is sampled at inside the codec.
    pub const fn hertz(self) -> u32 {
        match self {
            Bandwidth::Narrow => 8_000,
            Bandwidth::Medium => 12_000,
            Bandwidth::Wide => 16_000,
            Bandwidth::SuperWide => 24_000,
            Bandwidth::Full => 48_000,
        }
    }
}

/// What a packet's first byte says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Toc {
    pub mode: Mode,
    pub bandwidth: Bandwidth,
    /// One frame's length in samples at 48 kHz: 120 (2.5 ms) to 2,880
    /// (60 ms).
    pub frame_samples: u16,
    pub stereo: bool,
    /// How the frames are packed: 0 to 3 (RFC 6716 3.2).
    pub code: u8,
}

impl Toc {
    pub const fn parse(byte: u8) -> Self {
        let config = byte >> 3;
        let (mode, bandwidth, frame_samples) = match config {
            // SILK: 10, 20, 40 or 60 ms.
            0..=11 => (
                Mode::Silk,
                match config / 4 {
                    0 => Bandwidth::Narrow,
                    1 => Bandwidth::Medium,
                    _ => Bandwidth::Wide,
                },
                match config % 4 {
                    0 => 480,
                    1 => 960,
                    2 => 1_920,
                    _ => 2_880,
                },
            ),
            // Hybrid: 10 or 20 ms.
            12..=15 => (
                Mode::Hybrid,
                if config < 14 {
                    Bandwidth::SuperWide
                } else {
                    Bandwidth::Full
                },
                if config & 1 == 0 { 480 } else { 960 },
            ),
            // CELT: 2.5, 5, 10 or 20 ms.
            _ => (
                Mode::Celt,
                match (config - 16) / 4 {
                    0 => Bandwidth::Narrow,
                    1 => Bandwidth::Wide,
                    2 => Bandwidth::SuperWide,
                    _ => Bandwidth::Full,
                },
                120 << (config % 4),
            ),
        };
        Self {
            mode,
            bandwidth,
            frame_samples,
            stereo: byte & 0x04 != 0,
            code: byte & 0x03,
        }
    }

    /// One frame's length in samples at `rate`.
    pub const fn samples_at(&self, rate: u32) -> usize {
        self.frame_samples as usize * rate as usize / 48_000
    }
}

/// Why a packet was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketError {
    /// No bytes at all (R1).
    Empty,
    /// The bytes end before what the packet says it holds, or do not
    /// divide into its frames (R3 to R7).
    Truncated,
    /// A frame count of zero, or more than 120 ms of audio (R5).
    BadFrameCount,
    /// A frame longer than 1,275 bytes (R2).
    FrameTooLong,
}

/// The most frames a packet holds: 120 ms of 2.5 ms frames.
pub const MAX_FRAMES: usize = 48;
/// The most bytes one frame holds (R2).
pub const MAX_FRAME_BYTES: usize = 1_275;

/// A packet's frames.
#[derive(Clone, Copy, Debug)]
pub struct Frames<'a> {
    pub toc: Toc,
    frames: [&'a [u8]; MAX_FRAMES],
    count: usize,
}

impl<'a> Frames<'a> {
    /// The frames in order. An empty one was not sent.
    pub fn frames(&self) -> &[&'a [u8]] {
        &self.frames[..self.count]
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The packet's length in samples at `rate`.
    pub fn samples_at(&self, rate: u32) -> usize {
        self.count * self.toc.samples_at(rate)
    }
}

/// A frame length as the packet codes it (3.2.1): one byte up to 251, else
/// two. Returns the length and the bytes it took.
fn frame_length(bytes: &[u8]) -> Result<(usize, usize), PacketError> {
    match bytes {
        [first, ..] if *first < 252 => Ok((usize::from(*first), 1)),
        [first, second, ..] => Ok((usize::from(*second) * 4 + usize::from(*first), 2)),
        _ => Err(PacketError::Truncated),
    }
}

/// Takes a packet apart into its frames.
pub fn parse(packet: &[u8]) -> Result<Frames<'_>, PacketError> {
    let (&first, mut rest) = packet.split_first().ok_or(PacketError::Empty)?;
    let toc = Toc::parse(first);
    let mut frames: [&[u8]; MAX_FRAMES] = [&[]; MAX_FRAMES];
    let count;
    match toc.code {
        0 => {
            frames[0] = rest;
            count = 1;
        }
        1 => {
            // Two frames of the same size.
            if !rest.len().is_multiple_of(2) {
                return Err(PacketError::Truncated);
            }
            let (one, two) = rest.split_at(rest.len() / 2);
            frames[0] = one;
            frames[1] = two;
            count = 2;
        }
        2 => {
            // Two frames; the first one's length is said.
            let (length, took) = frame_length(rest)?;
            rest = &rest[took..];
            if length > rest.len() {
                return Err(PacketError::Truncated);
            }
            let (one, two) = rest.split_at(length);
            frames[0] = one;
            frames[1] = two;
            count = 2;
        }
        _ => {
            // Any number of frames: a byte with their count, whether their
            // sizes differ, and whether padding follows.
            let (&byte, after) = rest.split_first().ok_or(PacketError::Truncated)?;
            rest = after;
            count = usize::from(byte & 0x3f);
            if count == 0 || count * usize::from(toc.frame_samples) > 5_760 {
                return Err(PacketError::BadFrameCount);
            }
            if byte & 0x40 != 0 {
                // Padding at the end: its length in bytes of up to 254, a
                // 255 meaning 254 and another byte.
                let mut padding = 0usize;
                loop {
                    let (&more, after) = rest.split_first().ok_or(PacketError::Truncated)?;
                    rest = after;
                    if more == 255 {
                        padding += 254;
                    } else {
                        padding += usize::from(more);
                        break;
                    }
                }
                if padding > rest.len() {
                    return Err(PacketError::Truncated);
                }
                rest = &rest[..rest.len() - padding];
            }
            if byte & 0x80 != 0 {
                // Sizes differ: all but the last are said.
                let mut lengths = [0usize; MAX_FRAMES];
                let mut said = 0;
                for length in lengths.iter_mut().take(count - 1) {
                    let (value, took) = frame_length(rest)?;
                    rest = &rest[took..];
                    *length = value;
                    said += value;
                }
                if said > rest.len() {
                    return Err(PacketError::Truncated);
                }
                lengths[count - 1] = rest.len() - said;
                for (frame, &length) in frames.iter_mut().zip(&lengths).take(count) {
                    let (this, after) = rest.split_at(length);
                    *frame = this;
                    rest = after;
                }
            } else {
                if !rest.len().is_multiple_of(count) {
                    return Err(PacketError::Truncated);
                }
                let length = rest.len() / count;
                for (frame, this) in frames.iter_mut().zip(rest.chunks(length.max(1))) {
                    *frame = this;
                }
            }
        }
    }
    if frames[..count]
        .iter()
        .any(|frame| frame.len() > MAX_FRAME_BYTES)
    {
        return Err(PacketError::FrameTooLong);
    }
    Ok(Frames { toc, frames, count })
}
