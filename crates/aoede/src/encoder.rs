//! The Opus encoder: speech of one channel at 8 or 16 kHz, in packets of
//! 10 to 120 ms. A packet of up to 60 ms holds one Opus frame, which is one
//! SILK frame of 10 or 20 ms, or two or three of 20 ms.

use crate::silk::{self, Rate};

/// Why audio could not be encoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeError {
    /// Not 1 to 6 whole frames of 20 ms.
    BadFrame,
    /// `out` cannot hold the packet.
    OutputTooSmall,
}

/// An Opus encoder for one channel of speech.
pub struct Encoder {
    silk: silk::Encoder,
    /// The first of the four configurations of SILK at this rate, one for
    /// each length of packet.
    configuration: u8,
    samples: usize,
    /// Whether copies are sent while the far side reports loss.
    copies_on_loss: bool,
}

/// The loss reported, in 256ths, from which copies are sent (3 %), and
/// under which they are sent no more (1 %). Between the two what is, is
/// kept. Our choice, not measured on a network.
const LOSS_FOR_COPIES: u8 = 8;
const LOSS_FOR_NONE: u8 = 3;

impl Encoder {
    /// An encoder of speech at `rate`, meant for 8 or 16 kHz, making about `bitrate`
    /// bits a second.
    pub fn new(rate: Rate, bitrate: u32) -> Self {
        let configuration = match rate {
            Rate::Hz8000 => 0,
            Rate::Hz12000 => 4,
            Rate::Hz16000 => 8,
        };
        Self {
            // The packet's first byte comes out of the frame's bits.
            silk: silk::Encoder::new(rate, bitrate.saturating_sub(400)),
            configuration,
            samples: rate.hertz() / 50,
            copies_on_loss: false,
        }
    }

    /// Has silence sent as nothing, or not: after 200 ms without speech
    /// `encode` then returns 1 for most packets, a packet of its first byte
    /// alone, which is not to be sent. The peer's decoder fills the time
    /// with comfort noise.
    pub fn leave_pauses_unsent(&mut self, on: bool) {
        self.silk.leave_pauses_unsent(on);
    }

    /// Has each packet carry a low-rate copy of the speech frame before
    /// it, or not: for a peer that loses packets and asks for it
    /// (`useinbandfec`). The copies come out of the bits asked for.
    pub fn send_copies(&mut self, on: bool) {
        self.silk.send_copies(on);
    }

    /// Has copies sent while the far side reports loss (`expect_loss`),
    /// or not: for a peer that says it can use them (`useinbandfec=1`).
    /// Without loss none are sent, as they take bits from the frame.
    pub fn copies_on_loss(&mut self, on: bool) {
        self.copies_on_loss = on;
        if !on {
            self.silk.send_copies(false);
        }
    }

    /// Samples of 20 ms, the usual packet. A packet may also take half
    /// of these, twice or three times as many.
    pub fn frame_samples(&self) -> usize {
        self.samples
    }

    /// Encodes `pcm`, 10, 20, 40 or 60 ms of it, into `out`, of at least
    /// two bytes and best 1,276, and returns the packet's length; 0 for
    /// a `pcm` of another length. A packet of one byte says that nothing
    /// is sent for this time: a pause, or `out` was too small.
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> usize {
        let Some((toc, frame)) = out.split_first_mut() else {
            return 0;
        };
        let length = match (pcm.len() * 2 / self.samples, pcm.len() * 2 % self.samples) {
            (1, 0) => 0,
            (2, 0) => 1,
            (4, 0) => 2,
            (6, 0) => 3,
            _ => return 0,
        };
        // One channel, one frame.
        *toc = (self.configuration + length) << 3;
        let room = frame.len().min(1_275);
        1 + self.silk.encode(pcm, &mut frame[..room])
    }

    /// The range coder's last state for the last packet: a decoder that
    /// read the packet as it was written ends on the same.
    pub fn final_range(&self) -> u32 {
        self.silk.final_range()
    }

    /// Tells the encoder what share of its packets the far side reports
    /// lost, in 256ths. With `copies_on_loss` on, copies are sent from 3 %
    /// and no more under 1 %; else nothing is done.
    pub fn expect_loss(&mut self, lost: u8) {
        if !self.copies_on_loss {
            return;
        }
        if lost >= LOSS_FOR_COPIES {
            self.silk.send_copies(true);
        } else if lost < LOSS_FOR_NONE {
            self.silk.send_copies(false);
        }
    }

    /// Encodes `pcm`, 1 to 6 whole frames of 20 ms, into `out` as one Opus
    /// packet of 20 to 120 ms, and returns its length; 0 when nothing is to
    /// be sent, as for a pause left unsent. One frame of 20, 40 or 60 ms
    /// where that is the time, else frames of one length packed together
    /// (RFC 6716, 3.2.5).
    pub fn encode_packet(&mut self, pcm: &[i16], out: &mut [u8]) -> Result<usize, EncodeError> {
        let whole = pcm.len() / self.samples;
        if pcm.is_empty() || !pcm.len().is_multiple_of(self.samples) || whole > SPLIT.len() {
            return Err(EncodeError::BadFrame);
        }
        let (count, each) = SPLIT[whole - 1];
        if count == 1 {
            if out.len() < 2 {
                return Err(EncodeError::OutputTooSmall);
            }
            let length = self.encode(pcm, out);
            if self.silk.refused {
                return Err(EncodeError::OutputTooSmall);
            }
            return Ok(if length <= 1 { 0 } else { length });
        }
        // The frames first, behind room for the longest head: the first
        // byte, the count, and two bytes of length for all but the last.
        let head = 2 + 2 * (count - 1);
        if out.len() < head + 2 * count {
            return Err(EncodeError::OutputTooSmall);
        }
        let mut lengths = [0usize; 6];
        let mut at = head;
        let mut toc = 0;
        for (pcm, length) in pcm.chunks_exact(each * self.samples).zip(&mut lengths) {
            // A frame is written behind its own first byte, which is then
            // written over: the packet has one for all.
            let end = out.len().min(at + 1_275);
            if end < at + 1 {
                return Err(EncodeError::OutputTooSmall);
            }
            let made = self.encode(pcm, &mut out[at - 1..end]);
            if self.silk.refused {
                return Err(EncodeError::OutputTooSmall);
            }
            toc = out[at - 1];
            *length = made.saturating_sub(1);
            at += *length;
        }
        if lengths[..count].iter().all(|&length| length == 0) {
            return Ok(0);
        }
        // The head: frames of differing lengths, no padding.
        let mut packed = [0u8; 12];
        packed[0] = toc | 3;
        packed[1] = 0x80 | count as u8;
        let mut size = 2;
        for &length in &lengths[..count - 1] {
            if length < 252 {
                packed[size] = length as u8;
                size += 1;
            } else {
                packed[size] = 252 + (length & 3) as u8;
                packed[size + 1] = ((length - usize::from(packed[size])) / 4) as u8;
                size += 2;
            }
        }
        out.copy_within(head..at, size);
        out[..size].copy_from_slice(&packed[..size]);
        Ok(size + at - head)
    }
}

/// The frames of 20 ms that one packet may hold, and how they are split
/// into Opus frames of one length: so many frames of so many 20 ms each.
const SPLIT: [(usize, usize); 6] = [(1, 1), (1, 2), (1, 3), (2, 2), (5, 1), (2, 3)];
