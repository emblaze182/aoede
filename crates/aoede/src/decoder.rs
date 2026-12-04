//! The Opus decoder (RFC 6716, section 4): SILK frames, CELT frames, and
//! hybrid frames with SILK below 8 kHz and CELT above, of one or two coded
//! channels, given out at any rate Opus has, 8 to 48 kHz, as one channel
//! or as two.
//!
//! - **SILK** output is the reference decoder's, sample for sample.
//! - **CELT** output equals the reference decoder's to within rounding.
//! - **A change of mode** from one frame to the next is smoothed as the
//!   format says: by a short extra CELT frame where the sender put one,
//!   else by fading from a few milliseconds of concealment.
//! - **A lost packet** is concealed, and a frame that was not sent in a
//!   pause gives comfort noise.
//!
//! - **Sound beyond full scale** is bent back softly, as the reference
//!   does it, not cut off.
//!
//! A decoder of one channel gives frames that code two as one: SILK's
//! mid channel, the mean of CELT's two. A decoder of two channels gives
//! left and right in turn, and one coded channel as both.
//!
//! **What a decoder keeps** from one packet to the next is under 6 KB, so
//! that a server holding many calls keeps them in its caches. What only
//! some streams need is made by the first frame that needs it, on the
//! heap, once: CELT's state, 18 KB, by the first CELT frame or hybrid
//! frame whose upper part is heard; in a decoder of two channels the
//! side's SILK state, 5 KB, by the first frame that codes two. Speech in
//! SILK alone never allocates in `decode`. Room for one packet's samples
//! in floating point is allocated with the decoder.

use crate::celt;
use crate::packet::{self, Bandwidth, Mode, Toc};
use crate::range::RangeDecoder;
use crate::silk;
/// Why a packet could not be decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// The bytes are not an Opus packet this decoder can read.
    BadPacket,
    /// `out` cannot hold the samples the packet gives.
    OutputTooSmall,
}

/// The longest Opus packet: 120 ms.
const MAX_PACKET_MS: usize = 120;
/// The longest frame at the highest output rate: 60 ms at 48 kHz.
const MAX_FRAME: usize = 2_880;

pub struct Decoder {
    output: silk::Output,
    /// Channels given out, one or two.
    outputs: usize,
    silk: silk::Decoder,
    /// Made when the first frame comes that needs it: speech in SILK
    /// alone never does, and a server holding many calls keeps only what
    /// they use.
    celt: Option<Box<celt::Decoder>>,
    /// The mode of the last frame, and whether it ended with an extra
    /// CELT frame towards CELT.
    last_mode: Option<Mode>,
    last_redundancy: bool,
    /// How hard the last packet's end was bent back from full scale, in
    /// each channel.
    soft_clip: [f32; 2],
    /// Whether CELT's part of a hybrid frame is read past where none of it
    /// can be heard.
    skip_unheard: bool,
    /// Room for a packet's samples in floating point, for the frames that
    /// need it; kept so that it is not cleared for every packet.
    scratch: Vec<f32>,
    final_range: u32,
}

impl Decoder {
    /// A decoder of one channel at `output`, any rate Opus gives out.
    ///
    /// At 8 to 16 kHz nothing above 8 kHz is given out, and CELT's part
    /// of a hybrid frame lies above 8 kHz. This decoder then reads past it
    /// and decodes the frame's SILK part only; the samples are the same.
    /// It does not read such a frame to its end, so `final_range` does not
    /// hold the encoder's value after one.
    pub fn new(output: silk::Output) -> Self {
        let mut decoder = Self::at(output);
        decoder.skip_unheard = true;
        decoder
    }

    /// A decoder of one channel at `output` that reads every frame to its
    /// end, so that `final_range` can always be checked against the
    /// encoder's: for checking the codec against its reference.
    pub fn at(output: silk::Output) -> Self {
        Self::with(output, 1)
    }

    /// The same, giving out two channels: `decode`, `conceal` and
    /// `recover` then write left and right in turn and count both, and
    /// their `out` is twice as long.
    pub fn two_channels(output: silk::Output) -> Self {
        Self::with(output, 2)
    }

    fn with(output: silk::Output, outputs: usize) -> Self {
        let silk = if outputs == 2 {
            silk::Decoder::two_channels(output)
        } else {
            silk::Decoder::new(output)
        };
        Self {
            output,
            outputs,
            silk,
            celt: None,
            last_mode: None,
            last_redundancy: false,
            soft_clip: [0.0; 2],
            skip_unheard: false,
            scratch: vec![0.0; outputs * output.hertz() * MAX_PACKET_MS / 1000],
            final_range: 0,
        }
    }

    /// The CELT decoder, made now if no frame needed it before. Until
    /// then it is as new, so it is made new.
    fn celt(&mut self) -> &mut celt::Decoder {
        let (hertz, outputs) = (self.output.hertz(), self.outputs);
        self.celt.get_or_insert_with(|| {
            Box::new(if outputs == 2 {
                celt::Decoder::two_channels(hertz)
            } else {
                celt::Decoder::new(hertz)
            })
        })
    }

    /// Starts CELT afresh. One not made yet is fresh already.
    fn reset_celt(&mut self) {
        if let Some(celt) = &mut self.celt {
            celt.reset();
        }
    }

    /// A SILK decoder as this decoder needs it, new.
    fn new_silk(&self) -> silk::Decoder {
        if self.outputs == 2 {
            silk::Decoder::two_channels(self.output)
        } else {
            silk::Decoder::new(self.output)
        }
    }

    /// Decodes a packet's frames into `out`, with `pcm` as working room.
    fn packet(
        &mut self,
        frames: &packet::Frames<'_>,
        each: usize,
        out: &mut [i16],
        pcm: &mut [f32],
    ) -> Result<(), DecodeError> {
        // Which frames came out in floating point.
        let mut floating = [false; packet::MAX_FRAMES];
        let chunks = out.chunks_exact_mut(each).zip(pcm.chunks_exact_mut(each));
        for ((frame, (out, pcm)), floating) in frames.frames().iter().zip(chunks).zip(&mut floating)
        {
            *floating = self.frame(frame, &frames.toc, out, pcm)?;
        }
        // Plain SILK frames are whole numbers within full scale: there is
        // nothing to bend or to round, unless a bend is still being
        // carried on from the packet before.
        if self.soft_clip == [0.0; 2] && !floating.contains(&true) {
            return Ok(());
        }
        let chunks = out.chunks_exact(each).zip(pcm.chunks_exact_mut(each));
        for ((out, pcm), &floating) in chunks.zip(&floating) {
            if !floating {
                for (value, &sample) in pcm.iter_mut().zip(out) {
                    *value = f32::from(sample);
                }
            }
        }
        self.bend_back(pcm);
        give_out(pcm, out);
        Ok(())
    }

    /// The rate it gives out.
    pub fn output(&self) -> silk::Output {
        self.output
    }

    /// Decodes one Opus packet into `out` and returns the samples written,
    /// of all channels given out: 2.5 to 120 ms of them.
    pub fn decode(&mut self, packet: &[u8], out: &mut [i16]) -> Result<usize, DecodeError> {
        let frames = packet::parse(packet).map_err(|_| DecodeError::BadPacket)?;
        let toc = frames.toc;
        let each = self.outputs * toc.samples_at(self.output.hertz() as u32);
        let total = frames.len() * each;
        if frames.len() * usize::from(toc.frame_samples) > 48 * MAX_PACKET_MS
            || each > self.outputs * MAX_FRAME
        {
            return Err(DecodeError::BadPacket);
        }
        let out = out.get_mut(..total).ok_or(DecodeError::OutputTooSmall)?;
        let mut scratch = core::mem::take(&mut self.scratch);
        let result = self.packet(&frames, each, out, &mut scratch[..total]);
        self.scratch = scratch;
        result.map(|()| total)
    }

    /// Fills `out` for a packet that never came, as well as the codec can
    /// conceal it, and returns the samples written: `out.len()`. After a
    /// pause the sender left unsent this is comfort noise.
    pub fn conceal(&mut self, out: &mut [i16]) -> usize {
        let mut scratch = core::mem::take(&mut self.scratch);
        for out in out.chunks_mut(scratch.len().max(1)) {
            let pcm = &mut scratch[..out.len()];
            self.lost(pcm);
            give_out(pcm, out);
        }
        self.scratch = scratch;
        out.len()
    }

    /// Stands in for a lost packet with the help of the packet after it,
    /// `next`, and fills `out`, whose length is the time lost. SILK and
    /// hybrid packets may carry low-rate copies of the speech of the
    /// packet before; where `next` has one for the end of the gap it is
    /// decoded, and all else is concealed as by `conceal`. `next` is then
    /// decoded as usual.
    pub fn recover(&mut self, next: &[u8], out: &mut [i16]) -> usize {
        let hertz = self.output.hertz();
        let usable = packet::parse(next).ok().and_then(|frames| {
            let toc = frames.toc;
            let each = self.outputs * toc.samples_at(hertz as u32);
            let data = *frames.frames().first()?;
            // A copy is of whole SILK frames, 10 ms at least, and SILK
            // must be running already.
            let fits = toc.mode != Mode::Celt
                && self.last_mode.is_some_and(|mode| mode != Mode::Celt)
                && !self.last_redundancy
                && data.len() > 1
                && each <= out.len()
                && each <= self.outputs * MAX_FRAME
                && each * 100 >= self.outputs * hertz;
            fits.then_some((toc, each, data))
        });
        let Some((toc, each, data)) = usable else {
            return self.conceal(out);
        };
        // What the copy does not reach back to is concealed.
        let (before, out) = out.split_at_mut(out.len() - each);
        if !before.is_empty() {
            self.conceal(before);
        }
        let rate = match (toc.mode, toc.bandwidth) {
            (Mode::Silk, Bandwidth::Narrow) => silk::Rate::Hz8000,
            (Mode::Silk, Bandwidth::Medium) => silk::Rate::Hz12000,
            _ => silk::Rate::Hz16000,
        };
        let mut range = RangeDecoder::new(data);
        let milliseconds = each / self.outputs * 1000 / hertz;
        if self
            .silk
            .recover(&mut range, rate, milliseconds, toc.stereo, out)
            .is_err()
        {
            return before.len() + self.conceal(out);
        }
        // CELT starts afresh where the mode changes, as for a packet that
        // came.
        if toc.mode == Mode::Hybrid && self.last_mode != Some(Mode::Hybrid) {
            self.reset_celt();
        }
        // The part above 8 kHz has no copy and is concealed.
        let above = toc.mode == Mode::Hybrid && !self.celt_unheard();
        if above || self.soft_clip != [0.0; 2] {
            let mut scratch = core::mem::take(&mut self.scratch);
            let pcm = &mut scratch[..each];
            for (value, &sample) in pcm.iter_mut().zip(out.iter()) {
                *value = f32::from(sample);
            }
            if above {
                let mut high = [0f32; 2 * MAX_FRAME];
                let samples = (each / self.tick() * 120).min(celt::MAX_FRAME);
                self.celt().conceal(samples, celt::HYBRID_START, &mut high);
                for (value, &sample) in pcm.iter_mut().zip(&high) {
                    *value += sample;
                }
            }
            self.bend_back(pcm);
            give_out(pcm, out);
            self.scratch = scratch;
        }
        self.last_mode = Some(toc.mode);
        self.last_redundancy = false;
        self.final_range = 0;
        before.len() + each
    }

    /// Whether CELT's part of a hybrid frame can be left out now.
    fn celt_unheard(&self) -> bool {
        self.skip_unheard
            && match &self.celt {
                Some(celt) => celt.unheard(celt::HYBRID_START),
                None => celt::unheard_when_new(self.output.hertz(), celt::HYBRID_START),
            }
    }

    /// The range decoder's state after the last frame, which an encoder
    /// reports as well: equal values show both read the packet alike.
    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Samples in 2.5 ms, of all channels given out.
    fn tick(&self) -> usize {
        self.outputs * self.output.hertz() / 400
    }

    /// Bends sound beyond full scale back under it, each channel by
    /// itself.
    fn bend_back(&mut self, pcm: &mut [f32]) {
        if self.outputs == 1 {
            soft_clip(pcm, &mut self.soft_clip[0]);
            return;
        }
        let mut one = [0f32; MAX_PACKET_MS * 48];
        let one = &mut one[..pcm.len() / 2];
        for c in 0..2 {
            for (to, pair) in one.iter_mut().zip(pcm.chunks_exact(2)) {
                *to = pair[c];
            }
            soft_clip(one, &mut self.soft_clip[c]);
            for (pair, &from) in pcm.chunks_exact_mut(2).zip(one.iter()) {
                pair[c] = from;
            }
        }
    }

    /// Fills `pcm` for a frame that was lost or not sent, with the mode
    /// that came last. `pcm.len()` is whole 2.5 ms.
    fn lost(&mut self, pcm: &mut [f32]) {
        let mode = if self.last_redundancy {
            Some(Mode::Celt)
        } else {
            self.last_mode
        };
        let Some(mode) = mode else {
            pcm.fill(0.0);
            return;
        };
        let tick = self.tick();
        // In pieces of at most 20 ms; SILK conceals whole tens only.
        let mut at = 0;
        while at < pcm.len() {
            let mut size = (pcm.len() - at).min(8 * tick);
            if size < 8 * tick {
                if size > 4 * tick {
                    size = 4 * tick;
                } else if mode != Mode::Silk && size > 2 * tick && size < 4 * tick {
                    size = 2 * tick;
                }
            }
            let piece = &mut pcm[at..at + size];
            piece.fill(0.0);
            if mode != Mode::Celt {
                let mut speech = [0i16; 2 * MAX_FRAME];
                let milliseconds = (size / self.outputs * 1000 / self.output.hertz()).max(10);
                self.silk.conceal(milliseconds, &mut speech);
                for (value, &sample) in piece.iter_mut().zip(&speech) {
                    *value = f32::from(sample);
                }
            }
            if mode == Mode::Celt || (mode == Mode::Hybrid && !self.celt_unheard()) {
                let mut above = [0f32; 2 * MAX_FRAME];
                let samples = (size / tick * 120).min(celt::MAX_FRAME);
                let start = if mode == Mode::Hybrid {
                    celt::HYBRID_START
                } else {
                    0
                };
                self.celt().conceal(samples, start, &mut above);
                for (value, &sample) in piece.iter_mut().zip(&above) {
                    *value += sample;
                }
            }
            at += size;
        }
        self.last_mode = Some(mode);
        self.last_redundancy = false;
        self.final_range = 0;
    }

    /// Decodes one frame of a packet. A plain SILK frame goes straight
    /// into `out` and the answer is false; any other goes into `pcm`, in
    /// floating point in the scale of 16 bits, and the answer is true.
    fn frame(
        &mut self,
        data: &[u8],
        toc: &Toc,
        out: &mut [i16],
        pcm: &mut [f32],
    ) -> Result<bool, DecodeError> {
        let hertz = self.output.hertz();
        let tick = self.tick();
        let size = pcm.len();
        let mode = toc.mode;
        if data.len() <= 1 {
            // Not sent: a pause, which gets comfort noise.
            self.lost(pcm);
            return Ok(true);
        }
        let mut range = RangeDecoder::new(data);

        // From CELT to SILK or back with no extra frame to smooth it: the
        // old mode is carried on for 5 ms, to fade from.
        let mut transition = match self.last_mode {
            Some(last) => {
                (mode == Mode::Celt && last != Mode::Celt && !self.last_redundancy)
                    || (mode != Mode::Celt && last == Mode::Celt)
            }
            None => false,
        };
        let mut carried = [0f32; MAX_FRAME / 6];
        let carried_size = size.min(2 * tick);
        if transition && mode == Mode::Celt {
            self.lost(&mut carried[..carried_size]);
        }

        // The SILK part.
        if mode != Mode::Celt {
            if self.last_mode == Some(Mode::Celt) {
                self.silk = self.new_silk();
            }
            let rate = match (mode, toc.bandwidth) {
                (Mode::Silk, Bandwidth::Narrow) => silk::Rate::Hz8000,
                (Mode::Silk, Bandwidth::Medium) => silk::Rate::Hz12000,
                _ => silk::Rate::Hz16000,
            };
            let milliseconds = (size / self.outputs * 1000 / hertz).max(10);
            self.silk
                .decode(&mut range, rate, milliseconds, toc.stereo, out)
                .map_err(|_| DecodeError::BadPacket)?;
        }

        // A short CELT frame at the end of the bytes smooths a change of
        // mode; a hybrid frame says whether it has one.
        let mut redundancy = false;
        let mut celt_to_silk = false;
        let mut extra: &[u8] = &[];
        let hybrid = mode == Mode::Hybrid;
        if mode != Mode::Celt
            && range.tell() as usize + 17 + 20 * usize::from(hybrid) <= 8 * data.len()
        {
            redundancy = !hybrid || range.decode_bit_logp(12);
            if redundancy {
                celt_to_silk = range.decode_bit_logp(1);
                let bytes = if hybrid {
                    range.decode_uint(256) as usize + 2
                } else {
                    data.len() - ((range.tell() as usize + 7) >> 3)
                };
                if bytes > data.len() || (data.len() - bytes) * 8 < range.tell() as usize {
                    redundancy = false;
                } else {
                    extra = &data[data.len() - bytes..];
                    range.shorten(bytes);
                }
            }
        }
        if redundancy {
            transition = false;
        }
        // A SILK frame with nothing to join it to is done, and so is a
        // hybrid frame of whose CELT part nothing would be heard.
        let silk_alone = match mode {
            Mode::Silk => self.last_mode != Some(Mode::Hybrid) || self.celt_unheard(),
            Mode::Hybrid => self.celt_unheard(),
            Mode::Celt => false,
        };
        if silk_alone && !redundancy && !transition {
            self.final_range = range.range();
            self.last_mode = Some(mode);
            self.last_redundancy = false;
            return Ok(false);
        }
        pcm.fill(0.0);
        if transition && mode != Mode::Celt {
            self.lost(&mut carried[..carried_size]);
        }
        // One past the last band CELT codes.
        let end_band = match toc.bandwidth {
            Bandwidth::Narrow => 13,
            Bandwidth::Medium | Bandwidth::Wide => 17,
            Bandwidth::SuperWide => 19,
            Bandwidth::Full => 21,
        };

        // The extra frame, 5 ms, when it leads from CELT into this frame.
        let mut extra_pcm = [0f32; MAX_FRAME / 6];
        let mut extra_range = 0;
        if redundancy && celt_to_silk {
            let mut extra_decoder = RangeDecoder::new(extra);
            let celt = self.celt();
            let _ = celt.decode(
                &mut extra_decoder,
                240,
                0,
                end_band,
                toc.stereo,
                &mut extra_pcm,
            );
            extra_range = celt.final_range();
        }

        // The CELT part.
        if mode != Mode::Silk
            && self.last_mode.is_some()
            && self.last_mode != Some(mode)
            && !self.last_redundancy
        {
            self.reset_celt();
        }
        if hybrid && self.celt_unheard() {
            // Nothing of it would be heard.
        } else if mode != Mode::Silk {
            let start = if hybrid { celt::HYBRID_START } else { 0 };
            self.celt()
                .decode(
                    &mut range,
                    usize::from(toc.frame_samples),
                    start,
                    end_band,
                    toc.stereo,
                    pcm,
                )
                .map_err(|_| DecodeError::BadPacket)?;
        } else if self.last_mode == Some(Mode::Hybrid)
            && !(redundancy && celt_to_silk && self.last_redundancy)
            && !self.celt_unheard()
        {
            // After a hybrid frame, CELT's last block fades out through a
            // frame of silence.
            let mut silence = RangeDecoder::new(&[0xFF, 0xFF]);
            let _ = self
                .celt()
                .decode(&mut silence, 120, 0, end_band, toc.stereo, pcm);
        }
        if mode != Mode::Celt {
            for (value, &speech) in pcm.iter_mut().zip(out.iter()) {
                *value += f32::from(speech);
            }
        }

        // The extra frame when it leads from this frame into CELT.
        if redundancy && !celt_to_silk {
            self.reset_celt();
            let mut extra_decoder = RangeDecoder::new(extra);
            let celt = self.celt();
            let _ = celt.decode(
                &mut extra_decoder,
                240,
                0,
                end_band,
                toc.stereo,
                &mut extra_pcm,
            );
            extra_range = celt.final_range();
            if size >= tick {
                let (_, tail) = pcm.split_at_mut(size - tick);
                let from: [f32; MAX_FRAME / 4] =
                    core::array::from_fn(|at| tail.get(at).copied().unwrap_or(0.0));
                fade(
                    &from[..tick],
                    &extra_pcm[tick..2 * tick],
                    tail,
                    hertz,
                    self.outputs,
                );
            }
        }
        if redundancy
            && celt_to_silk
            && (self.last_mode != Some(Mode::Silk) || self.last_redundancy)
            && size >= 2 * tick
        {
            pcm[..tick].copy_from_slice(&extra_pcm[..tick]);
            let to: [f32; MAX_FRAME / 4] = core::array::from_fn(|at| pcm[tick + at.min(tick - 1)]);
            fade(
                &extra_pcm[tick..2 * tick],
                &to[..tick],
                &mut pcm[tick..2 * tick],
                hertz,
                self.outputs,
            );
        }
        if transition {
            if size >= 2 * tick {
                pcm[..tick].copy_from_slice(&carried[..tick]);
                let to: [f32; MAX_FRAME / 4] =
                    core::array::from_fn(|at| pcm[tick + at.min(tick - 1)]);
                fade(
                    &carried[tick..2 * tick],
                    &to[..tick],
                    &mut pcm[tick..2 * tick],
                    hertz,
                    self.outputs,
                );
            } else {
                let to: [f32; MAX_FRAME / 4] = core::array::from_fn(|at| pcm[at.min(tick - 1)]);
                fade(
                    &carried[..tick],
                    &to[..tick],
                    &mut pcm[..tick],
                    hertz,
                    self.outputs,
                );
            }
        }

        self.final_range = range.range() ^ extra_range;
        self.last_mode = Some(mode);
        self.last_redundancy = redundancy && !celt_to_silk;
        Ok(true)
    }
}

/// Crosses from `from` to `to` over their length, along the square of
/// CELT's window; the samples are of `channels` in turn.
fn fade(from: &[f32], to: &[f32], out: &mut [f32], hertz: usize, channels: usize) {
    let step = 48_000 / hertz;
    for (at, ((out, &a), &b)) in out.iter_mut().zip(from).zip(to).enumerate() {
        let window = celt::window(at / channels * step);
        let weight = window * window;
        *out = weight * b + (1.0 - weight) * a;
    }
}

/// Bends sound beyond full scale back under it: from the zero crossing
/// before a peak to the one after it, each sample `x` (full scale is 1)
/// becomes `x + a x^2`, with `a` such that the peak just reaches 1. `bend`
/// carries `a` from one packet's end into the next. `pcm` is in the scale
/// of 16 bits.
fn soft_clip(pcm: &mut [f32], bend: &mut f32) {
    const SCALE: f32 = 1.0 / 32_768.0;
    let n = pcm.len();
    if n == 0 {
        return;
    }
    for value in pcm.iter_mut() {
        *value = (*value * SCALE).clamp(-2.0, 2.0);
    }
    let x = &mut *pcm;
    // What the last packet began goes on until the next zero crossing.
    let mut a = *bend;
    for value in x.iter_mut() {
        if *value * a >= 0.0 {
            break;
        }
        *value += a * *value * *value;
    }
    let first = x[0];
    let mut current = 0;
    loop {
        let Some(over) = (current..n).find(|&at| x[at] > 1.0 || x[at] < -1.0) else {
            a = 0.0;
            break;
        };
        let mut peak_at = over;
        let mut peak = x[over].abs();
        let mut start = over;
        while start > 0 && x[over] * x[start - 1] >= 0.0 {
            start -= 1;
        }
        let mut end = over;
        while end < n && x[over] * x[end] >= 0.0 {
            if x[end].abs() > peak {
                peak = x[end].abs();
                peak_at = end;
            }
            end += 1;
        }
        // The peak lies before the packet's first zero crossing.
        let from_the_start = start == 0 && x[over] * x[0] >= 0.0;
        a = (peak - 1.0) / (peak * peak);
        a += a * 2.4e-7;
        if x[over] > 0.0 {
            a = -a;
        }
        for value in &mut x[start..end] {
            *value += a * *value * *value;
        }
        if from_the_start && peak_at >= 2 {
            // A ramp from the first sample to the peak, so that the packet
            // does not start with a step.
            let mut offset = first - x[0];
            let step = offset / peak_at as f32;
            for value in &mut x[current..peak_at] {
                offset -= step;
                *value = (*value + offset).clamp(-1.0, 1.0);
            }
        }
        current = end;
        if current == n {
            break;
        }
    }
    *bend = a;
    for value in pcm.iter_mut() {
        *value *= 32_768.0;
    }
}

/// Samples in the scale of 16 bits, rounded and cut to 16 bits.
fn give_out(pcm: &[f32], out: &mut [i16]) {
    for (out, &value) in out.iter_mut().zip(pcm) {
        *out = value.clamp(-32_768.0, 32_767.0).round_ties_even() as i16;
    }
}
