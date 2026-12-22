//! aoede: an Opus codec written from scratch in Rust (RFC 6716, updated
//! by RFC 8251).
//!
//! It decodes the whole of Opus, encodes speech, and is optimised for
//! speech at 8 and 16 kHz. It is measured against libopus and the fastest
//! Rust codec that exists on the reference rig (`./run opus-ref`); the aim
//! is the same or better result at less CPU.
//!
//! **Without floating point.** With the feature `fixed` the whole codec,
//! decoder and encoder, works in whole numbers of 32 and 64 bits, for a
//! processor without a floating-point unit, and needs nothing of the
//! standard library but an allocator. The interface is the same. The
//! algorithms exist once: only the arithmetic beneath them has two
//! versions (`num`, CELT's concealment and the encoder's analysis).
//!
//! Built so far:
//!
//! - `packet`: an Opus packet taken apart into its frames (RFC 6716 3).
//! - `range`: the range decoder every part of Opus reads through (4.1).
//! - `range_encoder`: its counterpart, the first part of the encoder.
//!
//! - `silk`: the SILK decoder for one and two channels (4.2), at any of SILK's
//!   rates and given out at 8 to 48 kHz, with concealment of lost packets
//!   and comfort noise in pauses, whose output is the reference decoder's
//!   sample for sample.
//! - `celt`: the CELT decoder (4.3), whose bits are read exactly as the
//!   reference reads them and whose sound is the reference's to within
//!   rounding.
//! - `decoder`: the whole decoder: SILK, CELT and hybrid frames, and the
//!   changes between them.
//!
//! - `encoder`: speech in SILK from 8 and 16 kHz, in frames of 10 to
//!   60 ms and packets of up to 120 ms, with pauses left unsent and
//!   low-rate copies against loss on request.
//!
//! Not built yet: encoding in CELT and in hybrid frames.
//!
//! No code here is copied from another implementation; see `NOTICE`.

#![forbid(unsafe_code)]
// Whole numbers need nothing of the standard library but an allocator.
#![cfg_attr(all(feature = "fixed", not(test)), no_std)]

extern crate alloc;

pub mod celt;
pub mod decoder;
pub mod encoder;
#[cfg_attr(feature = "fixed", path = "num/fixed.rs")]
#[cfg_attr(not(feature = "fixed"), path = "num/float.rs")]
mod num;
pub mod packet;
pub mod range;
pub mod range_encoder;
pub mod silk;

pub use decoder::{DecodeError, Decoder};
pub use encoder::{EncodeError, Encoder};
pub use packet::{Bandwidth, Frames, Mode, PacketError, Toc};
pub use range::RangeDecoder;
pub use range_encoder::RangeEncoder;
