//! aoede: an Opus codec written from scratch in Rust (RFC 6716, updated
//! by RFC 8251).
//!
//! It supports the whole of Opus and is optimised for speech at 8 and
//! 16 kHz, the rates of the linear audio between codecs. It is
//! measured against libopus and the fastest Rust codec that exists on the
//! reference rig (`./run opus-ref`); the aim is the same or better result
//! at less CPU.
//!
//! Built so far:
//!
//! - `packet`: an Opus packet taken apart into its frames (RFC 6716 3).
//! - `range`: the range decoder every part of Opus reads through (4.1).
//! - `range_encoder`: its counterpart, the first part of the encoder.
//!
//! - `silk`: the SILK decoder for one channel (4.2), at any of SILK's
//!   rates and given out at 8 to 48 kHz, with concealment of lost packets
//!   and comfort noise in pauses, whose output is the reference decoder's
//!   sample for sample.
//! - `celt`: the CELT decoder (4.3), whose bits are read exactly as the
//!   reference reads them and whose sound is the reference's to within
//!   rounding.
//! - `decoder`: the decoder behind the linear audio's `Decode`: SILK, CELT
//!   and hybrid frames, and the changes between them.
//!
//! - `encoder`: the encoder behind the linear audio's `Encode`: speech in
//!   SILK from 8 and 16 kHz, in packets of 10 to 60 ms, with pauses left
//!   unsent and low-rate copies against loss on request.
//!
//! Not built yet: encoding in CELT and in hybrid frames.
//!
//! No code here is copied from another implementation; see `NOTICE`.

#![forbid(unsafe_code)]

pub mod celt;
pub mod decoder;
pub mod encoder;
pub mod packet;
pub mod range;
pub mod range_encoder;
pub mod silk;

pub use decoder::Decoder;
pub use encoder::Encoder;
pub use packet::{Bandwidth, Frames, Mode, PacketError, Toc};
pub use range::RangeDecoder;
pub use range_encoder::RangeEncoder;
