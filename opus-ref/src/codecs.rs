//! The codecs the rig measures, each behind `Decode` or `Encode`: the
//! candidates, at the versions pinned in `Cargo.toml`. Samples are
//! 16-bit, interleaved. A codec that works in floating point is converted
//! as libopus converts: times 32,768, rounded, clamped.

use crate::max_frame;

pub trait Decode {
    /// Decodes one packet, appending its samples to `out`. An empty packet
    /// is a lost one, to be concealed.
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String>;
    /// The range coder's final state after the last packet, if the decoder
    /// tells it: equal to the encoder's when the packet was read as it was
    /// written.
    fn final_range(&self) -> Option<u32>;
}

pub trait Encode {
    /// Encodes one 20 ms frame, appending the packet to `out`.
    fn encode(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), String>;
    fn final_range(&self) -> Option<u32>;
}

pub type MakeDecoder = fn(u32, usize) -> Result<Box<dyn Decode>, String>;
/// Rate, channels and bits per second, for the VoIP application.
pub type MakeEncoder = fn(u32, usize, u32) -> Result<Box<dyn Encode>, String>;

pub fn decoders() -> Vec<(&'static str, MakeDecoder)> {
    vec![
        ("ours", |rate, channels| {
            Ok(Box::new(OursDecoder::new(rate, channels, false)?))
        }),
        ("ours, every frame read to its end", |rate, channels| {
            Ok(Box::new(OursDecoder::new(rate, channels, true)?))
        }),
        ("opus1 0.3.0", |rate, channels| {
            Ok(Box::new(Opus1Decoder::new(rate, channels)?))
        }),
        ("opus-decoder 0.1.1", |rate, channels| {
            Ok(Box::new(PortDecoder::new(rate, channels)?))
        }),
        ("opus-pure 0.2.5", |rate, channels| {
            Ok(Box::new(PureDecoder::new(rate, channels)?))
        }),
        ("rusty-opus 1.2.1", |rate, channels| {
            Ok(Box::new(RustyDecoder::new(rate, channels)?))
        }),
        ("ruopus 0.1.2", |rate, channels| {
            Ok(Box::new(RuDecoder::new(rate, channels)?))
        }),
        ("opus-rs 0.1.42", |rate, channels| {
            Ok(Box::new(RsDecoder::new(rate, channels)?))
        }),
        ("opuscule 0.2.2", |rate, channels| {
            Ok(Box::new(CuleDecoder::new(rate, channels)?))
        }),
    ]
}

pub fn encoders() -> Vec<(&'static str, MakeEncoder)> {
    vec![
        ("ours", |rate, channels, bitrate| {
            Ok(Box::new(OursEncoder::new(rate, channels, bitrate)?))
        }),
        ("opus1 0.3.0", |rate, channels, bitrate| {
            Ok(Box::new(Opus1Encoder::new(rate, channels, bitrate)?))
        }),
        ("opus-pure 0.2.5", |rate, channels, bitrate| {
            Ok(Box::new(PureEncoder::new(rate, channels, bitrate)?))
        }),
        ("rusty-opus 1.2.1", |rate, channels, bitrate| {
            Ok(Box::new(RustyEncoder::new(rate, channels, bitrate)?))
        }),
        ("opus-rs 0.1.42", |rate, channels, bitrate| {
            Ok(Box::new(RsEncoder::new(rate, channels, bitrate)?))
        }),
    ]
}

fn to_i16(sample: f32) -> i16 {
    (sample * 32_768.0).round().clamp(-32_768.0, 32_767.0) as i16
}

fn to_f32(pcm: &[i16], out: &mut Vec<f32>) {
    out.clear();
    out.extend(pcm.iter().map(|&sample| f32::from(sample) / 32_768.0));
}

fn text<E: std::fmt::Debug>(error: E) -> String {
    format!("{error:?}")
}

/// The samples per channel of the last good frame, to conceal a lost one
/// of the same length; 20 ms before any.
struct Last(usize);

// ---- ours ----

struct OursEncoder {
    inner: ours::Encoder,
    packet: [u8; 1_276],
}

impl OursEncoder {
    fn new(rate: u32, channels: usize, bitrate: u32) -> Result<Self, String> {
        let rate = match (rate, channels) {
            (8_000, 1) => ours::silk::Rate::Hz8000,
            (16_000, 1) => ours::silk::Rate::Hz16000,
            _ => return Err("only one channel at 8 or 16 kHz".into()),
        };
        let mut inner = ours::Encoder::new(rate, bitrate);
        // `OURS_COPIES` has ours send a low-rate copy of each speech frame.
        inner.send_copies(std::env::var("OURS_COPIES").is_ok_and(|value| !value.is_empty()));
        // `OURS_PAUSES_UNSENT` has ours send silence as nothing.
        inner.leave_pauses_unsent(
            std::env::var("OURS_PAUSES_UNSENT").is_ok_and(|value| !value.is_empty()),
        );
        Ok(Self {
            inner,
            packet: [0; 1_276],
        })
    }
}

impl Encode for OursEncoder {
    fn encode(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), String> {
        let length = self.inner.encode(pcm, &mut self.packet);
        out.extend_from_slice(&self.packet[..length]);
        Ok(())
    }

    fn final_range(&self) -> Option<u32> {
        Some(self.inner.final_range())
    }
}

/// Our own codec (`crates/aoede`), as far as it is built: it
/// refuses what it cannot decode yet.
struct OursDecoder {
    inner: ours::Decoder,
    scratch: Vec<i16>,
    last: Last,
    whole: bool,
}

impl OursDecoder {
    /// As the bridge uses it, which at 8 and 16 kHz reads past what
    /// cannot be heard there and then has no final range to show; or with
    /// `whole`, reading every frame to its end.
    fn new(rate: u32, channels: usize, whole: bool) -> Result<Self, String> {
        if !whole && channels == 1 {
            let output = match rate {
                8_000 => Some(ours::silk::Output::Hz8000),
                16_000 => Some(ours::silk::Output::Hz16000),
                _ => None,
            };
            if let Some(output) = output {
                return Ok(Self {
                    inner: ours::Decoder::new(output),
                    scratch: vec![0; max_frame(rate)],
                    last: Last(rate as usize / 50),
                    whole,
                });
            }
        }
        let output = match rate {
            8_000 => ours::silk::Output::Hz8000,
            12_000 => ours::silk::Output::Hz12000,
            16_000 => ours::silk::Output::Hz16000,
            24_000 => ours::silk::Output::Hz24000,
            48_000 => ours::silk::Output::Hz48000,
            _ => return Err("rate".into()),
        };
        Ok(Self {
            inner: if channels == 2 {
                ours::Decoder::two_channels(output)
            } else {
                ours::Decoder::at(output)
            },
            // Of two channels the samples come left and right in turn,
            // and both are counted.
            scratch: vec![0; channels * max_frame(rate)],
            last: Last(channels * rate as usize / 50),
            whole: true,
        })
    }
}

impl Decode for OursDecoder {
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        let samples = if packet.is_empty() {
            self.inner.conceal(&mut self.scratch[..self.last.0])
        } else {
            self.inner.decode(packet, &mut self.scratch).map_err(text)?
        };
        self.last.0 = samples.max(1);
        out.extend_from_slice(&self.scratch[..samples]);
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        self.whole.then(|| self.inner.final_range())
    }
}

// ---- opus1 ----

struct Opus1Decoder {
    inner: opus1::OpusDecoder,
    channels: usize,
    scratch: Vec<i16>,
    last: Last,
}

impl Opus1Decoder {
    fn new(rate: u32, channels: usize) -> Result<Self, String> {
        let inner = opus1::OpusDecoder::new(
            opus1::SampleRate::try_from(rate).map_err(text)?,
            opus1::Channels::try_from(channels).map_err(text)?,
        )
        .map_err(text)?;
        Ok(Self {
            inner,
            channels,
            scratch: vec![0; max_frame(rate) * channels],
            last: Last(rate as usize / 50),
        })
    }
}

impl Decode for Opus1Decoder {
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        let frame = if packet.is_empty() {
            self.last.0
        } else {
            self.scratch.len() / self.channels
        };
        let samples = self
            .inner
            .decode_i16(packet, frame, &mut self.scratch)
            .map_err(text)?;
        self.last.0 = samples.max(1);
        out.extend_from_slice(&self.scratch[..samples * self.channels]);
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        Some(self.inner.final_range())
    }
}

struct Opus1Encoder {
    inner: opus1::OpusEncoder,
    packet: [u8; 1500],
}

impl Opus1Encoder {
    fn new(rate: u32, channels: usize, bitrate: u32) -> Result<Self, String> {
        let mut inner = opus1::OpusEncoder::new(
            opus1::SampleRate::try_from(rate).map_err(text)?,
            opus1::Channels::try_from(channels).map_err(text)?,
            opus1::Application::Voip,
        )
        .map_err(text)?;
        let bits = std::num::NonZeroU32::new(bitrate).ok_or("no bitrate")?;
        inner.set_bitrate(opus1::Bitrate::BitsPerSecond(bits));
        Ok(Self {
            inner,
            packet: [0; 1500],
        })
    }
}

impl Encode for Opus1Encoder {
    fn encode(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), String> {
        let size = self
            .inner
            .encode_i16(pcm, pcm.len(), &mut self.packet)
            .map_err(text)?;
        out.extend_from_slice(&self.packet[..size]);
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        Some(self.inner.final_range())
    }
}

// ---- opus-decoder ----

struct PortDecoder {
    inner: opus_decoder::OpusDecoder,
    channels: usize,
    scratch: Vec<i16>,
}

impl PortDecoder {
    fn new(rate: u32, channels: usize) -> Result<Self, String> {
        Ok(Self {
            inner: opus_decoder::OpusDecoder::new(rate, channels).map_err(text)?,
            channels,
            scratch: vec![0; max_frame(rate) * channels],
        })
    }
}

impl Decode for PortDecoder {
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        let samples = self
            .inner
            .decode(packet, &mut self.scratch, false)
            .map_err(text)?;
        out.extend_from_slice(&self.scratch[..samples * self.channels]);
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        Some(self.inner.final_range())
    }
}

// ---- opus-pure ----

struct PureDecoder {
    inner: opus_pure::OpusDecoder,
    channels: usize,
    scratch: Vec<i16>,
    last: Last,
}

impl PureDecoder {
    fn new(rate: u32, channels: usize) -> Result<Self, String> {
        Ok(Self {
            inner: opus_pure::OpusDecoder::new(rate as i32, channels).map_err(text)?,
            channels,
            scratch: vec![0; max_frame(rate) * channels],
            last: Last(rate as usize / 50),
        })
    }
}

impl Decode for PureDecoder {
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        let frame = if packet.is_empty() {
            self.last.0
        } else {
            self.scratch.len() / self.channels
        };
        let samples = self
            .inner
            .decode_s16(packet, frame, &mut self.scratch)
            .map_err(text)?;
        self.last.0 = samples.max(1);
        out.extend_from_slice(&self.scratch[..samples * self.channels]);
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        Some(self.inner.final_range())
    }
}

struct PureEncoder {
    inner: opus_pure::OpusEncoder,
    packet: [u8; 1500],
}

impl PureEncoder {
    fn new(rate: u32, channels: usize, bitrate: u32) -> Result<Self, String> {
        let mut inner =
            opus_pure::OpusEncoder::new(rate as i32, channels, opus_pure::Application::Voip)
                .map_err(text)?;
        inner.bitrate_bps = bitrate as i32;
        Ok(Self {
            inner,
            packet: [0; 1500],
        })
    }
}

impl Encode for PureEncoder {
    fn encode(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), String> {
        let size = self
            .inner
            .encode_s16(pcm, pcm.len(), &mut self.packet)
            .map_err(text)?;
        out.extend_from_slice(&self.packet[..size]);
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        Some(self.inner.final_range())
    }
}

// ---- rusty-opus and opus-rs, the same interface: floating point only ----

macro_rules! float_codec {
    ($krate:ident, $decoder:ident, $encoder:ident, $range:expr) => {
        struct $decoder {
            inner: $krate::OpusDecoder,
            channels: usize,
            scratch: Vec<f32>,
            last: Last,
        }

        impl $decoder {
            fn new(rate: u32, channels: usize) -> Result<Self, String> {
                Ok(Self {
                    inner: $krate::OpusDecoder::new(rate as i32, channels).map_err(text)?,
                    channels,
                    scratch: vec![0.0; max_frame(rate) * channels],
                    last: Last(rate as usize / 50),
                })
            }
        }

        impl Decode for $decoder {
            fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
                let frame = if packet.is_empty() {
                    self.last.0
                } else {
                    self.scratch.len() / self.channels
                };
                let samples = self
                    .inner
                    .decode(packet, frame, &mut self.scratch)
                    .map_err(text)?;
                self.last.0 = samples.max(1);
                out.extend(
                    self.scratch[..samples * self.channels]
                        .iter()
                        .map(|&s| to_i16(s)),
                );
                Ok(())
            }
            fn final_range(&self) -> Option<u32> {
                let range: fn(&$krate::OpusDecoder) -> Option<u32> = $range;
                range(&self.inner)
            }
        }

        struct $encoder {
            inner: $krate::OpusEncoder,
            input: Vec<f32>,
            packet: [u8; 1500],
        }

        impl $encoder {
            fn new(rate: u32, channels: usize, bitrate: u32) -> Result<Self, String> {
                let mut inner =
                    $krate::OpusEncoder::new(rate as i32, channels, $krate::Application::Voip)
                        .map_err(text)?;
                inner.bitrate_bps = bitrate as i32;
                Ok(Self {
                    inner,
                    input: Vec::new(),
                    packet: [0; 1500],
                })
            }
        }

        impl Encode for $encoder {
            fn encode(&mut self, pcm: &[i16], out: &mut Vec<u8>) -> Result<(), String> {
                to_f32(pcm, &mut self.input);
                let size = self
                    .inner
                    .encode(&self.input, pcm.len(), &mut self.packet)
                    .map_err(text)?;
                out.extend_from_slice(&self.packet[..size]);
                Ok(())
            }
            fn final_range(&self) -> Option<u32> {
                Some(self.inner.final_range())
            }
        }
    };
}

// rusty-opus's decoder does not tell its final range.
float_codec!(rusty_opus, RustyDecoder, RustyEncoder, |_| None);
float_codec!(opus_rs, RsDecoder, RsEncoder, |decoder| Some(
    decoder.final_range()
));

// ---- ruopus: a decoder that returns its samples; its encoder takes
// 48 kHz only and is not measured on the narrowband case ----

struct RuDecoder {
    inner: ruopus::OpusDecoder,
    last: Last,
}

impl RuDecoder {
    fn new(rate: u32, channels: usize) -> Result<Self, String> {
        Ok(Self {
            inner: ruopus::OpusDecoder::with_rate(rate, channels),
            last: Last(rate as usize / 50),
        })
    }
}

impl Decode for RuDecoder {
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        if packet.is_empty() {
            let lost = self.inner.decode_lost(self.last.0);
            out.extend(lost.iter().map(|&s| to_i16(s)));
            return Ok(());
        }
        let samples = self.inner.decode_packet_i16(packet).map_err(text)?;
        out.extend_from_slice(&samples);
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        None
    }
}

// ---- opuscule: a decoder only ----

struct CuleDecoder {
    inner: opuscule::Decoder,
    channels: usize,
    scratch: Vec<opuscule::Val>,
}

impl CuleDecoder {
    fn new(rate: u32, channels: usize) -> Result<Self, String> {
        let rate_of = match rate {
            8_000 => opuscule::SampleRate::Hz8000,
            12_000 => opuscule::SampleRate::Hz12000,
            16_000 => opuscule::SampleRate::Hz16000,
            24_000 => opuscule::SampleRate::Hz24000,
            48_000 => opuscule::SampleRate::Hz48000,
            _ => return Err("rate".into()),
        };
        let channels_of = match channels {
            1 => opuscule::Channels::Mono,
            2 => opuscule::Channels::Stereo,
            _ => return Err("channels".into()),
        };
        Ok(Self {
            inner: opuscule::Decoder::new(rate_of, channels_of),
            channels,
            scratch: vec![Default::default(); max_frame(rate) * channels],
        })
    }
}

impl Decode for CuleDecoder {
    fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
        let packet = (!packet.is_empty()).then_some(packet);
        let samples = self
            .inner
            .decode(packet, &mut self.scratch, false)
            .map_err(text)?;
        out.extend(
            self.scratch[..samples * self.channels]
                .iter()
                .map(|&sample| opuscule::sample_to_i16(sample)),
        );
        Ok(())
    }
    fn final_range(&self) -> Option<u32> {
        Some(self.inner.final_range())
    }
}
