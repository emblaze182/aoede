//! The SILK layer of Opus: the decoder for speech (RFC 6716, section 4.2).
//!
//! A SILK frame is 10 or 20 ms of one channel at 8, 12 or 16 kHz. It
//! carries gains, a short-term filter, for voiced speech a long-term
//! filter, and the excitation as pulses. The decoder runs the excitation
//! through the two filters. Its arithmetic is fixed to the bit by the
//! format, so its output is the reference decoder's, sample for sample.
//!
//! - `frame` reads a frame's indices and pulses from the range decoder.
//! - `nlsf` turns the filter's indices into prediction coefficients.
//! - `synth` turns indices into gains, lags and filters, and runs the
//!   synthesis.
//!
//! - `resample` brings SILK's rate to the rate the decoder gives out.
//!
//! - `encode` is the encoder, `analysis` its numbers and `write` the
//!   counterpart of `frame`.
//!
//! - `conceal` fills in for a frame that was lost or not sent.
//!
//! Built: one or two coded channels, any of the three rates, 10 to 60 ms,
//! with low-rate copies read past or used for a lost packet, given out at
//! 8 to 48 kHz as one channel (of two coded channels the mid) or as two,
//! left and right in turn, with concealment and comfort noise.

#[cfg_attr(feature = "fixed", path = "analysis_fixed.rs")]
mod analysis;
mod conceal;
mod encode;
mod frame;
mod math;
mod nlsf;
mod resample;
mod synth;
mod tables;
mod write;

use crate::range::RangeDecoder;
use alloc::boxed::Box;
pub use encode::Encoder;
use frame::{read_indices, read_pulses, Carry, Coding};
use math::{mla_w16, round_shift, saturate16};
use resample::Resampler;
use tables as t;

pub(crate) const MAX_ORDER: usize = 16;
pub(crate) const MAX_SUBFRAMES: usize = 4;
/// The samples of the longest SILK frame: 20 ms at 16 kHz.
pub(crate) const MAX_FRAME: usize = 320;
/// Input the encoder keeps before the frame: 20 ms, as far as the decoder
/// looks back.
const MAX_MEMORY: usize = MAX_FRAME;
/// The most SILK frames in one Opus frame: 60 ms.
pub(crate) const MAX_FRAMES: usize = 3;

/// What depends on the rate SILK runs at.
pub(crate) struct Band {
    pub khz: usize,
    pub order: usize,
    pub book: &'static nlsf::Book,
    pub lag_low_icdf: &'static [u8],
    pub contour_icdf: &'static [u8],
    pub contour_10ms_icdf: &'static [u8],
}

static NARROW: Band = Band {
    khz: 8,
    order: 10,
    book: &nlsf::NARROW,
    lag_low_icdf: &t::UNIFORM4_ICDF,
    contour_icdf: &t::PITCH_CONTOUR_NB_ICDF,
    contour_10ms_icdf: &t::PITCH_CONTOUR_10MS_NB_ICDF,
};

static MEDIUM: Band = Band {
    khz: 12,
    order: 10,
    book: &nlsf::NARROW,
    lag_low_icdf: &t::UNIFORM6_ICDF,
    contour_icdf: &t::PITCH_CONTOUR_ICDF,
    contour_10ms_icdf: &t::PITCH_CONTOUR_10MS_ICDF,
};

static WIDE: Band = Band {
    khz: 16,
    order: 16,
    book: &nlsf::WIDE,
    lag_low_icdf: &t::UNIFORM8_ICDF,
    contour_icdf: &t::PITCH_CONTOUR_ICDF,
    contour_10ms_icdf: &t::PITCH_CONTOUR_10MS_ICDF,
};

/// The rate SILK runs at inside a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rate {
    Hz8000,
    Hz12000,
    Hz16000,
}

impl Rate {
    fn band(self) -> &'static Band {
        match self {
            Rate::Hz8000 => &NARROW,
            Rate::Hz12000 => &MEDIUM,
            Rate::Hz16000 => &WIDE,
        }
    }

    pub const fn hertz(self) -> usize {
        match self {
            Rate::Hz8000 => 8_000,
            Rate::Hz12000 => 12_000,
            Rate::Hz16000 => 16_000,
        }
    }
}

/// The rate a decoder gives its samples out at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Hz8000,
    Hz12000,
    Hz16000,
    Hz24000,
    Hz48000,
}

impl Output {
    pub const fn hertz(self) -> usize {
        match self {
            Output::Hz8000 => 8_000,
            Output::Hz12000 => 12_000,
            Output::Hz16000 => 16_000,
            Output::Hz24000 => 24_000,
            Output::Hz48000 => 48_000,
        }
    }
}

/// Why a frame was not decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SilkError {
    /// Not 10, 20, 40 or 60 ms.
    BadDuration,
    /// `out` cannot hold the frame.
    OutputTooSmall,
}

/// A SILK decoder that gives out one channel, or two.
pub struct Decoder {
    /// The one channel, or mid.
    first: synth::Channel,
    /// The side, for a decoder that gives out two channels, made on the
    /// first frame that codes two. A decoder of one channel gives out the
    /// mid alone, so it reads the side's data but does not decode it.
    second: Option<Box<synth::Channel>>,
    carry: [Carry; 2],
    rate: Option<Rate>,
    output: Output,
    /// Channels given out, one or two.
    outputs: usize,
    /// The resampler of the one channel or the left, and the right's.
    resampler: Resampler,
    right: Resampler,
    /// The last two samples decoded of mid and of side. Turning mid and
    /// side into left and right looks one sample ahead, so a frame goes
    /// out one sample late; the mid alone goes out as late.
    mid: [i16; 2],
    side: [i16; 2],
    /// Whether the last frame coded two channels, and whether its side
    /// was left out.
    stereo: bool,
    only_mid: bool,
    /// The last frame's weights for predicting side from mid, from which
    /// the next frame's glide in when two channels are given out.
    weights_q13: [i32; 2],
}

impl Decoder {
    /// A decoder that gives one channel out: of two coded channels the
    /// mid.
    pub fn new(output: Output) -> Self {
        Self::with(output, 1)
    }

    /// A decoder that gives two channels out, left and right in turn; one
    /// coded channel is given out as both.
    pub fn two_channels(output: Output) -> Self {
        Self::with(output, 2)
    }

    fn with(output: Output, outputs: usize) -> Self {
        let khz = output.hertz() / 1000;
        Self {
            first: synth::Channel::new(),
            second: None,
            carry: [Carry::default(); 2],
            rate: None,
            output,
            outputs,
            // Replaced by the first frame, which brings SILK's rate.
            resampler: Resampler::new(8, khz),
            right: Resampler::new(8, khz),
            mid: [0; 2],
            side: [0; 2],
            stereo: false,
            only_mid: false,
            weights_q13: [0; 2],
        }
    }

    /// The state of coded channel 0 or 1; none for a side not decoded.
    fn channel(&mut self, which: usize) -> Option<&mut synth::Channel> {
        if which == 0 {
            Some(&mut self.first)
        } else {
            self.second.as_deref_mut()
        }
    }

    /// Decodes the SILK part of one Opus frame of `milliseconds` (10, 20,
    /// 40 or 60), coded at `rate` for one channel or, with `stereo`, two,
    /// from `range` into `out`, at the decoder's output rate, and returns
    /// the samples written: for a decoder of two channels left and right
    /// in turn, and both counted. `range` is left where the SILK data
    /// ends.
    pub fn decode(
        &mut self,
        range: &mut RangeDecoder<'_>,
        rate: Rate,
        milliseconds: usize,
        stereo: bool,
        out: &mut [i16],
    ) -> Result<usize, SilkError> {
        self.run(range, rate, milliseconds, stereo, out, false)
    }

    /// Stands in for a lost packet with the help of the packet after it:
    /// `range` is over that next packet's SILK part, which may carry
    /// low-rate copies of the lost packet's frames. A frame with a copy
    /// is decoded from it; one without is concealed. The next packet is
    /// then decoded with `decode` as usual. The arguments are the next
    /// packet's.
    pub fn recover(
        &mut self,
        range: &mut RangeDecoder<'_>,
        rate: Rate,
        milliseconds: usize,
        stereo: bool,
        out: &mut [i16],
    ) -> Result<usize, SilkError> {
        self.run(range, rate, milliseconds, stereo, out, true)
    }

    #[allow(clippy::needless_range_loop)]
    fn run(
        &mut self,
        range: &mut RangeDecoder<'_>,
        rate: Rate,
        milliseconds: usize,
        stereo: bool,
        out: &mut [i16],
        recover: bool,
    ) -> Result<usize, SilkError> {
        let (frames, subframes) = match milliseconds {
            10 => (1, 2),
            20 => (1, 4),
            40 => (2, 4),
            60 => (3, 4),
            _ => return Err(SilkError::BadDuration),
        };
        let band = rate.band();
        let length = subframes * 5 * band.khz;
        let out_khz = self.output.hertz() / 1000;
        let out = out
            .get_mut(..self.outputs * frames * length * out_khz / band.khz)
            .ok_or(SilkError::OutputTooSmall)?;
        let coded = if stereo { 2 } else { 1 };
        // A second channel that was not there before starts afresh.
        let was_stereo = self.stereo;
        if stereo && !was_stereo {
            self.carry[1] = Carry::default();
            if self.outputs == 2 {
                match &mut self.second {
                    Some(side) => **side = synth::Channel::new(),
                    None => self.second = Some(Box::new(synth::Channel::new())),
                }
            }
        }
        // The first frame of one channel after two, at the same rate: the
        // right's resampler takes the mid once more, so that the right
        // does not jump.
        let mut collapsed = !stereo && was_stereo && self.rate == Some(rate);
        self.stereo = stereo;
        if self.rate != Some(rate) {
            self.rate = Some(rate);
            self.first.restart();
            if let Some(side) = &mut self.second {
                side.restart();
            }
            self.resampler = Resampler::new(band.khz, out_khz);
            self.right = Resampler::new(band.khz, out_khz);
        }
        // The first frame of two channels after one: the side starts from
        // nothing, and the right goes on where the left is.
        if stereo && !was_stereo && self.outputs == 2 {
            self.weights_q13 = [0; 2];
            self.side = [0; 2];
            self.right = self.resampler.clone();
        }

        // What the packet says about its frames: voice activity for each,
        // and which carry a low-rate copy of the frame before the packet.
        let mut active = [[false; MAX_FRAMES]; 2];
        let mut has_copies = [false; 2];
        for channel in 0..coded {
            for flag in &mut active[channel][..frames] {
                *flag = range.decode_bit_logp(1);
            }
            has_copies[channel] = range.decode_bit_logp(1);
        }
        let mut copies = [[false; MAX_FRAMES]; 2];
        for channel in 0..coded {
            if has_copies[channel] {
                let bits = match frames {
                    1 => 1,
                    2 => range.decode_icdf(&t::LBRR_FLAGS_2_ICDF, 8) + 1,
                    _ => range.decode_icdf(&t::LBRR_FLAGS_3_ICDF, 8) + 1,
                };
                for (at, copy) in copies[channel][..frames].iter_mut().enumerate() {
                    *copy = (bits >> at) & 1 == 1;
                }
            }
        }

        // The copies come first. If nothing was lost they are read past;
        // for a lost packet they are what is decoded, and the packet's
        // own frames are left for the next call.
        let mut pulses = [0i16; MAX_FRAME];
        let mut written = 0;
        let mut mid = [0i16; MAX_FRAME + 2];
        let mut side = [0i16; MAX_FRAME + 2];
        for at in 0..frames {
            // A frame without a copy of the mid keeps the last weights.
            let mut weights = self.weights_q13;
            let mut only_mid = false;
            if stereo && copies[0][at] {
                weights = stereo_weights(range);
                if !copies[1][at] {
                    only_mid = range.decode_icdf(&t::STEREO_ONLY_MID_ICDF, 8) == 1;
                }
            }
            // The side is carried on through the gap unless it was left
            // out before it and has no copy now.
            let has_side = stereo && (!self.only_mid || copies[1][at]);
            if recover && stereo && !only_mid && self.only_mid {
                if let Some(side) = &mut self.second {
                    side.restart();
                }
            }
            for channel in 0..coded {
                let target = if channel == 0 {
                    &mut mid[2..length + 2]
                } else {
                    &mut side[2..length + 2]
                };
                if !copies[channel][at] {
                    if recover {
                        match self.channel(channel) {
                            Some(state) if channel == 0 || has_side => {
                                state.lost(band, subframes, target);
                            }
                            _ => target.fill(0),
                        }
                    }
                    continue;
                }
                let coding = if at > 0 && copies[channel][at - 1] {
                    Coding::Conditional
                } else {
                    Coding::Independent
                };
                let mut indices = read_indices(
                    range,
                    band,
                    subframes,
                    true,
                    coding,
                    &mut self.carry[channel],
                );
                read_pulses(range, &mut pulses, indices.signal, indices.offset, length);
                if recover {
                    if let Some(state) = self.channel(channel) {
                        let mut control = state.control(band, subframes, &mut indices, coding);
                        state.synthesize(band, subframes, &indices, &mut control, &pulses, target);
                        state.decoded(band, subframes, &indices, &control, target);
                    }
                }
            }
            if recover {
                if stereo {
                    self.only_mid = only_mid;
                }
                written += self.give(
                    band.khz,
                    length,
                    &mut mid,
                    &mut side,
                    weights,
                    core::mem::take(&mut collapsed),
                    &mut out[written..],
                );
            }
        }
        if recover {
            return Ok(written);
        }

        for at in 0..frames {
            // Two channels are mid and side, the side predicted from the
            // mid; a frame with no voice in the side may leave it out.
            let mut only_mid = false;
            let mut weights = [0; 2];
            if stereo {
                weights = stereo_weights(range);
                if !active[1][at] {
                    only_mid = range.decode_icdf(&t::STEREO_ONLY_MID_ICDF, 8) == 1;
                }
                // A side that comes back has no past to predict from.
                if !only_mid && self.only_mid {
                    if let Some(side) = &mut self.second {
                        side.restart();
                    }
                }
            }
            for channel in 0..coded {
                if channel == 1 && only_mid {
                    break;
                }
                let coding = if at == 0 {
                    Coding::Independent
                } else if channel == 1 && self.only_mid {
                    Coding::IndependentNoScaling
                } else {
                    Coding::Conditional
                };
                let mut indices = read_indices(
                    range,
                    band,
                    subframes,
                    active[channel][at],
                    coding,
                    &mut self.carry[channel],
                );
                read_pulses(range, &mut pulses, indices.signal, indices.offset, length);
                let target = if channel == 0 {
                    &mut mid[2..length + 2]
                } else {
                    &mut side[2..length + 2]
                };
                if let Some(state) = self.channel(channel) {
                    let mut control = state.control(band, subframes, &mut indices, coding);
                    state.synthesize(band, subframes, &indices, &mut control, &pulses, target);
                    state.decoded(band, subframes, &indices, &control, target);
                }
            }
            if only_mid {
                side[2..length + 2].fill(0);
            }
            self.only_mid = only_mid;
            written += self.give(
                band.khz,
                length,
                &mut mid,
                &mut side,
                weights,
                core::mem::take(&mut collapsed),
                &mut out[written..],
            );
        }
        Ok(written)
    }

    /// Gives a frame out: `mid` and `side` hold it behind two samples of
    /// room each, and the side only when the last frame coded two
    /// channels. Returns the samples written.
    #[allow(clippy::too_many_arguments)] // One frame and where it goes.
    fn give(
        &mut self,
        khz: usize,
        length: usize,
        mid: &mut [i16],
        side: &mut [i16],
        weights: [i32; 2],
        collapsed: bool,
        out: &mut [i16],
    ) -> usize {
        let two = self.outputs == 2 && self.stereo;
        if two {
            self.unmix(khz, length, mid, side, weights);
        } else {
            mid[..2].copy_from_slice(&self.mid);
            self.mid.copy_from_slice(&mid[length..length + 2]);
        }
        if self.outputs == 1 {
            return self.resampler.process(&mid[1..=length], out);
        }
        // 20 ms at 48 kHz at most.
        let mut left = [0i16; 960];
        let mut right = [0i16; 960];
        let samples = self.resampler.process(&mid[1..=length], &mut left);
        if two {
            self.right.process(&side[1..=length], &mut right);
        } else if collapsed {
            self.right.process(&mid[1..=length], &mut right);
        } else {
            right[..samples].copy_from_slice(&left[..samples]);
        }
        for (pair, (&left, &right)) in out
            .chunks_exact_mut(2)
            .zip(left.iter().zip(&right))
            .take(samples)
        {
            pair[0] = left;
            pair[1] = right;
        }
        2 * samples
    }

    /// Turns a frame's mid and side into left and right (RFC 6716,
    /// 4.2.8). The side is first given back what the encoder predicted of
    /// it from the mid: a part of the mid smoothed over three samples and
    /// a part of the mid itself, by weights that glide from the last
    /// frame's to this frame's over 8 ms.
    fn unmix(
        &mut self,
        khz: usize,
        length: usize,
        mid: &mut [i16],
        side: &mut [i16],
        weights: [i32; 2],
    ) {
        mid[..2].copy_from_slice(&self.mid);
        side[..2].copy_from_slice(&self.side);
        self.mid.copy_from_slice(&mid[length..length + 2]);
        self.side.copy_from_slice(&side[length..length + 2]);
        let glide = 8 * khz;
        let step_q16 = (1 << 16) / glide as i32;
        let mut now = self.weights_q13;
        // The reference multiplies the low 16 bits of each here.
        let steps = [0, 1].map(|k| {
            let difference = i32::from((weights[k] - now[k]) as i16);
            round_shift(difference * i32::from(step_q16 as i16), 16)
        });
        for n in 0..length {
            if n < glide {
                now[0] += steps[0];
                now[1] += steps[1];
            } else {
                now = weights;
            }
            let (before, here, after) = (
                i32::from(mid[n]),
                i32::from(mid[n + 1]),
                i32::from(mid[n + 2]),
            );
            let smoothed_q11 = (before + after + (here << 1)) << 9;
            let mut sum_q8 = mla_w16(i32::from(side[n + 1]) << 8, smoothed_q11, now[0]);
            sum_q8 = mla_w16(sum_q8, here << 11, now[1]);
            side[n + 1] = saturate16(round_shift(sum_q8, 8));
        }
        self.weights_q13 = weights;
        for n in 1..=length {
            let (m, s) = (i32::from(mid[n]), i32::from(side[n]));
            mid[n] = saturate16(m + s);
            side[n] = saturate16(m - s);
        }
    }

    /// Fills `out` for `milliseconds` (whole tens) that were lost or not
    /// sent, at the decoder's output rate, and returns the samples
    /// written: the last speech carried on and faded, with comfort noise
    /// under it. Before any frame was decoded there is nothing to carry
    /// on, and it is silence. `out` must hold them.
    pub fn conceal(&mut self, milliseconds: usize, out: &mut [i16]) -> usize {
        let out_khz = self.output.hertz() / 1000;
        let wanted = (self.outputs * milliseconds * out_khz).min(out.len());
        let out = &mut out[..wanted];
        let Some(rate) = self.rate else {
            out.fill(0);
            return wanted;
        };
        let band = rate.band();
        let mut written = 0;
        let mut left = milliseconds;
        let mut mid = [0i16; MAX_FRAME + 2];
        let mut side = [0i16; MAX_FRAME + 2];
        // In frames of 20 ms, and one of 10 for what is left.
        while left >= 10 {
            let subframes = if left >= 20 { 4 } else { 2 };
            left -= 5 * subframes;
            let length = subframes * 5 * band.khz;
            self.first.lost(band, subframes, &mut mid[2..length + 2]);
            // A side being decoded is carried on too, so that it is in
            // step when frames come again; a side that was left out stays
            // silent.
            match self.second.as_deref_mut() {
                Some(state) if self.stereo && !self.only_mid => {
                    state.lost(band, subframes, &mut side[2..length + 2]);
                }
                _ => side[2..length + 2].fill(0),
            }
            let weights = self.weights_q13;
            written += self.give(
                band.khz,
                length,
                &mut mid,
                &mut side,
                weights,
                false,
                &mut out[written..],
            );
        }
        // The next gain is no longer held to what came before the gap; a
        // gap filled from copies leaves it held.
        self.first.last_gain_index = 10;
        if let Some(side) = self.second.as_deref_mut() {
            side.last_gain_index = 10;
        }
        out[written..].fill(0);
        wanted
    }
}

/// The two weights by which a frame's side is predicted from its mid.
fn stereo_weights(range: &mut RangeDecoder<'_>) -> [i32; 2] {
    let joint = range.decode_icdf(&t::STEREO_PRED_JOINT_ICDF, 8);
    let coarse = [joint / 5, joint % 5];
    let mut weights = [0i32; 2];
    let mut steps = [(0usize, 0i32); 2];
    for step in &mut steps {
        *step = (
            range.decode_icdf(&t::UNIFORM3_ICDF, 8),
            range.decode_icdf(&t::UNIFORM5_ICDF, 8) as i32,
        );
    }
    for ((weight, &(middle, fine)), &coarse) in weights.iter_mut().zip(&steps).zip(&coarse) {
        let at = middle + 3 * coarse;
        let low = i32::from(t::STEREO_PRED_Q13[at]);
        // A tenth of the way to the next entry for each fine step.
        let step = ((i32::from(t::STEREO_PRED_Q13[at + 1]) - low) * 6554) >> 16;
        *weight = low + step * (2 * fine + 1);
    }
    weights[0] -= weights[1];
    weights
}
