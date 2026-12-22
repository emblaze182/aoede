//! The CELT layer of Opus: the transform decoder, for music, for speech
//! above 8 kHz of bandwidth, and for frames shorter than 10 ms (RFC 6716,
//! section 4.3).
//!
//! A CELT frame is a spectrum in 21 bands. Each band has an energy and a
//! shape of unit length; the decoder multiplies the two, transforms the
//! spectrum back to samples and laps them onto the frame before.
//!
//! - `energy` reads each band's energy.
//! - `rate` works out how the frame's bits are shared among the bands.
//! - `bands` reads each band's shape; `pvq` its pulses.
//! - `mdct` is the inverse transform.
//!
//! The bits are read exactly as the format says, so the range decoder
//! ends each frame as the encoder's did. The sound is worked out in the
//! arithmetic of `num`, floating point or whole numbers, and equals the
//! reference decoder's to within rounding.
//!
//! - `plc` fills in for a frame that was lost.
//!
//! Built: frames of 2.5 to 20 ms, one or two coded channels given out as
//! one or as two, at 8 to 48 kHz, alone or above SILK in a hybrid frame,
//! with concealment of lost frames.

mod bands;
mod energy;
mod mdct;
#[cfg_attr(feature = "fixed", path = "plc_fixed.rs")]
mod plc;
mod pvq;
mod rate;
mod tables;

use crate::num::{
    add, add3, energy, energy_times, exponent, half, mul, mul2, noise, weight, Energy, Exponent,
    Shape, Sound, Wave, Weight, ONE, TINY, ZERO,
};
use crate::range::RangeDecoder;
use rate::BITRES;

pub(crate) const BANDS: usize = 21;
/// Samples two blocks share.
const OVERLAP: usize = 120;
/// The shortest block.
const SHORT: usize = 120;
/// The longest frame: 20 ms at 48 kHz.
pub const MAX_FRAME: usize = 960;
/// Past output kept for the post-filter and for concealment.
const HISTORY: usize = 2048;
const MIN_PERIOD: usize = 15;
/// The post-filter's three shapes of taps: the weight of the sample one
/// period back, of its two neighbours, and of theirs.
const TAPS: [[Weight; 3]; 3] = [
    [
        weight(0.306_640_63),
        weight(0.217_041_02),
        weight(0.129_638_67),
    ],
    [weight(0.463_867_2), weight(0.268_066_4), ZERO],
    [weight(0.799_804_7), weight(0.100_097_656), ZERO],
];
/// Its gain, by the three bits that say it: 3/32 a step.
const GAINS: [Weight; 8] = [
    weight(0.093_75),
    weight(0.187_5),
    weight(0.281_25),
    weight(0.375),
    weight(0.468_75),
    weight(0.562_5),
    weight(0.656_25),
    weight(0.75),
];
/// What a band's energy is taken for before it was ever coded.
const NO_ENERGY: Energy = energy(-28.0);
/// The band a hybrid frame's CELT part starts at: 8 kHz.
pub const HYBRID_START: usize = 17;

/// The window two blocks are lapped through, at sample `at` of 120.
pub(crate) fn window(at: usize) -> Weight {
    tables::WINDOW[at.min(OVERLAP - 1)]
}

/// A CELT decoder that gives one channel out, or two.
pub struct Decoder {
    /// 48 kHz over the output rate.
    downsample: usize,
    /// Channels given out.
    outputs: usize,
    /// Output at 48 kHz, before the de-emphasis; behind it the part the
    /// next block laps onto. One for each channel given out.
    memory: [[Sound; HISTORY + OVERLAP]; 2],
    /// Each band's energy in the last frame, in the one before, in the
    /// one before that, and the background's: first channel, then second.
    energy: [Energy; 2 * BANDS],
    energy_1: [Energy; 2 * BANDS],
    energy_2: [Energy; 2 * BANDS],
    background: [Energy; 2 * BANDS],
    seed: u32,
    /// The post-filter of the last frame and of the one before.
    period: usize,
    period_old: usize,
    gain: Weight,
    gain_old: Weight,
    tapset: usize,
    tapset_old: usize,
    deemphasis: [Sound; 2],
    /// Frames' worth of loss before this frame, in 2.5 ms.
    lost: u32,
    /// For concealment: the predictor and pitch of the sound before a
    /// gap; whether a pitch may be trusted yet (not right after a start
    /// or after noise); whether the last frame was made up by repeating a
    /// pitch, so that the next must be joined to it; and the bands the
    /// last frame coded.
    lpc: [[plc::Tap; plc::ORDER]; 2],
    pitch: usize,
    no_pitch: bool,
    join: bool,
    start: usize,
    end: usize,
    /// Nothing but silence has gone through since the last reset, so the
    /// part the next block laps onto is all zeros.
    quiet: bool,
    final_range: u32,
}

/// Why a frame was not decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeltError {
    /// Not 2.5, 5, 10 or 20 ms.
    BadDuration,
    /// `out` cannot hold the frame.
    OutputTooSmall,
}

/// Every `downsample`-th sample is given out at `hertz`.
fn downsample(hertz: usize) -> usize {
    (48_000 / hertz.max(1)).clamp(1, 6)
}

/// Whether bands from `start` up lie wholly above what an output that
/// keeps every `downsample`-th sample can hold.
fn above_output(downsample: usize, start: usize) -> bool {
    let kept = SHORT / downsample;
    downsample > 1 && tables::BANDS[start.min(BANDS)] as usize >= kept
}

/// `unheard` of a decoder at `hertz` that is new or just reset, without
/// making one: for a decoder that is made only when a frame needs it.
pub fn unheard_when_new(hertz: usize, start: usize) -> bool {
    above_output(downsample(hertz), start)
}

impl Decoder {
    /// A decoder that gives one channel out at `hertz`: 8, 12, 16, 24 or
    /// 48 kHz. Of two coded channels it gives the mean.
    pub fn new(hertz: usize) -> Self {
        Self::with(hertz, 1)
    }

    /// A decoder that gives two channels out, left and right in turn; one
    /// coded channel is given out as both.
    pub fn two_channels(hertz: usize) -> Self {
        Self::with(hertz, 2)
    }

    fn with(hertz: usize, outputs: usize) -> Self {
        let mut decoder = Self {
            downsample: downsample(hertz),
            outputs,
            memory: [[ZERO; HISTORY + OVERLAP]; 2],
            energy: [ZERO; 2 * BANDS],
            energy_1: [ZERO; 2 * BANDS],
            energy_2: [ZERO; 2 * BANDS],
            background: [ZERO; 2 * BANDS],
            seed: 0,
            period: 0,
            period_old: 0,
            gain: ZERO,
            gain_old: ZERO,
            tapset: 0,
            tapset_old: 0,
            deemphasis: [ZERO; 2],
            lost: 0,
            lpc: [[ZERO; plc::ORDER]; 2],
            pitch: 0,
            no_pitch: true,
            join: false,
            start: 0,
            end: BANDS,
            quiet: true,
            final_range: 0,
        };
        decoder.reset();
        decoder
    }

    /// Forgets everything, as before the first frame.
    pub fn reset(&mut self) {
        self.memory = [[ZERO; HISTORY + OVERLAP]; 2];
        self.energy.fill(ZERO);
        self.energy_1.fill(NO_ENERGY);
        self.energy_2.fill(NO_ENERGY);
        self.background.fill(ZERO);
        self.seed = 0;
        self.period = 0;
        self.period_old = 0;
        self.gain = ZERO;
        self.gain_old = ZERO;
        self.tapset = 0;
        self.tapset_old = 0;
        self.deemphasis = [ZERO; 2];
        self.lost = 0;
        self.lpc = [[ZERO; plc::ORDER]; 2];
        self.pitch = 0;
        self.no_pitch = true;
        self.join = false;
        self.quiet = true;
    }

    /// The first band that lies wholly above what the output rate keeps.
    fn heard(&self) -> usize {
        let kept = SHORT / self.downsample;
        tables::BANDS
            .iter()
            .position(|&edge| edge as usize >= kept)
            .unwrap_or(BANDS)
            .min(BANDS)
    }

    /// Whether a frame that codes only bands from `start` up would add
    /// nothing to this decoder's output: its bands lie above what the
    /// output rate keeps, and nothing is left over from earlier frames.
    pub fn unheard(&self, start: usize) -> bool {
        self.quiet && above_output(self.downsample, start)
    }

    /// The range decoder's state after the last frame.
    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Decodes one frame of `samples` at 48 kHz (120, 240, 480 or 960)
    /// from `range`, whose bytes are the frame's, into `out`, at the
    /// decoder's rate and in the scale of 16-bit samples, and returns the
    /// samples written; a decoder of two channels writes left and right
    /// in turn, and counts both. `start` is the first band coded, 0 or
    /// `HYBRID_START`; `end` one past the last; `stereo` says the frame
    /// codes two channels.
    pub fn decode(
        &mut self,
        range: &mut RangeDecoder<'_>,
        samples: usize,
        start: usize,
        end: usize,
        stereo: bool,
        out: &mut [Sound],
    ) -> Result<usize, CeltError> {
        let lm = match samples {
            120 => 0,
            240 => 1,
            480 => 2,
            960 => 3,
            _ => return Err(CeltError::BadDuration),
        };
        let m = 1usize << lm;
        let n = samples;
        let channels = if stereo { 2 } else { 1 };
        let end = end.clamp(start + 1, BANDS);
        let out = out
            .get_mut(..self.outputs * n / self.downsample)
            .ok_or(CeltError::OutputTooSmall)?;

        self.quiet = false;
        // Two frames in a row arrived: a pitch can be trusted again.
        if self.lost == 0 {
            self.no_pitch = false;
        }
        self.start = start;
        self.end = end;

        // One energy for both channels where the last frame had one.
        if channels == 1 {
            for band in 0..BANDS {
                self.energy[band] = self.energy[band].max(self.energy[BANDS + band]);
            }
        }
        let mut total_bits = 8 * range.len() as i32;
        let mut tell = range.tell() as i32;
        let silence = if tell >= total_bits {
            true
        } else if tell == 1 {
            range.decode_bit_logp(15)
        } else {
            false
        };
        if silence {
            // As if every bit had been read.
            range.use_all();
            tell = total_bits;
        }

        // The post-filter that sharpens a pitch.
        let (mut filter_gain, mut filter_period, mut filter_tapset) = (ZERO, 0usize, 0usize);
        if start == 0 && tell + 16 <= total_bits {
            if range.decode_bit_logp(1) {
                let octave = range.decode_uint(6);
                filter_period = ((16 << octave) + range.decode_bits(4 + octave) - 1) as usize;
                let gain = range.decode_bits(3);
                if range.tell() as i32 + 2 <= total_bits {
                    filter_tapset = range.decode_icdf(&[2, 1, 0], 2);
                }
                filter_gain = GAINS[gain as usize];
            }
            tell = range.tell() as i32;
        }
        let transient = if lm > 0 && tell + 3 <= total_bits {
            let transient = range.decode_bit_logp(3);
            tell = range.tell() as i32;
            transient
        } else {
            false
        };
        let intra = tell + 3 <= total_bits && range.decode_bit_logp(3);

        // After a loss the last energies are a guess: a careful one.
        if !intra && self.lost != 0 {
            const SAFETY: [Energy; 4] = [energy(1.5), energy(0.5), ZERO, ZERO];
            let missing = (self.lost >> lm).min(10);
            for band in (0..2).flat_map(|c| (start..end).map(move |band| c * BANDS + band)) {
                let (e0, e1, e2) = (self.energy[band], self.energy_1[band], self.energy_2[band]);
                self.energy[band] = if e0 < e1.max(e2) {
                    // Falling already: it goes on falling.
                    let slope = (e1 - e0).max(half(e2 - e0));
                    (e0 - energy_times(slope, 1 + missing).max(ZERO)).max(const { energy(-20.0) })
                } else {
                    e0.min(e1).min(e2)
                } - SAFETY[lm];
            }
        }

        energy::coarse(range, start, end, &mut self.energy, intra, channels, lm);

        // Which bands trade time for frequency resolution.
        let tf = tf_decode(range, start, end, transient, lm);
        tell = range.tell() as i32;
        let spread = if tell + 4 <= total_bits {
            range.decode_icdf(&[25, 23, 2, 0], 5)
        } else {
            bands::SPREAD_NORMAL
        };

        // Bands that get more bits than their share.
        let caps = rate::caps(lm, channels);
        let mut boosts = [0i32; BANDS];
        let mut boost_logp = 6;
        total_bits <<= BITRES;
        tell = range.tell_frac() as i32;
        for band in start..end {
            let width =
                (channels as i32 * i32::from(tables::BANDS[band + 1] - tables::BANDS[band])) << lm;
            // Six bits a step, but between 1/8 bit and 1 bit a sample.
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut logp = boost_logp;
            let mut boost = 0;
            while tell + (logp << BITRES) < total_bits && boost < caps[band] {
                let more = range.decode_bit_logp(logp as u32);
                tell = range.tell_frac() as i32;
                if !more {
                    break;
                }
                boost += quanta;
                total_bits -= quanta;
                logp = 1;
            }
            boosts[band] = boost;
            if boost > 0 {
                boost_logp = (boost_logp - 1).max(2);
            }
        }
        let trim = if tell + (6 << BITRES) <= total_bits {
            range.decode_icdf(&[126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0], 7) as i32
        } else {
            5
        };
        let frame_bits = (8 * range.len() as i32) << BITRES;
        let mut bits = frame_bits - range.tell_frac() as i32 - 1;
        // One bit held back to say whether empty short blocks are filled.
        let anti_collapse_reserve = if transient && lm >= 2 && bits >= ((lm as i32 + 2) << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_reserve;
        let allocation =
            rate::allocate(range, start, end, &boosts, &caps, trim, bits, channels, lm);
        energy::fine(
            range,
            start,
            end,
            &mut self.energy,
            &allocation.fine,
            channels,
        );

        // The shapes.
        let mut shapes: [Shape; 2 * MAX_FRAME] = [ZERO; 2 * MAX_FRAME];
        let mut masks = [0u8; 2 * BANDS];
        {
            let (x, y) = shapes.split_at_mut(MAX_FRAME);
            bands::decode(
                range,
                &bands::Frame {
                    start,
                    end,
                    pulses: &allocation.pulses,
                    short_blocks: transient,
                    spread,
                    dual_stereo: allocation.dual_stereo,
                    intensity: allocation.intensity,
                    tf: &tf,
                    total_bits: frame_bits - anti_collapse_reserve,
                    balance: allocation.balance,
                    lm,
                    coded: allocation.coded,
                    // Mixed into one, an inverted channel would cancel the
                    // other.
                    no_inversion: self.outputs == 1,
                    heard: self.heard(),
                },
                &mut x[..n],
                if stereo { Some(&mut y[..n]) } else { None },
                &mut masks,
                &mut self.seed,
            );
        }
        let anti_collapse = anti_collapse_reserve > 0 && range.decode_bits(1) != 0;
        let left = 8 * range.len() as i32 - range.tell() as i32;
        energy::finalise(
            range,
            start,
            end,
            &mut self.energy,
            &allocation.fine,
            &allocation.fine_priority,
            left,
            channels,
        );
        if anti_collapse {
            bands::anti_collapse(
                &mut shapes,
                &masks,
                lm,
                channels,
                MAX_FRAME,
                start,
                end,
                &self.energy,
                &self.energy_1,
                &self.energy_2,
                &allocation.pulses,
                self.seed,
            );
        }
        if silence {
            self.energy.fill(NO_ENERGY);
        }

        // Back to samples, lapped onto the frame before.
        self.shift(n);
        let at = HISTORY - n;
        // The shapes become the spectra, in place.
        let spectra: &mut [Wave; 2 * MAX_FRAME] = &mut shapes;
        let exponent = self.exponent(start, end, m, channels);
        if silence {
            spectra.fill(ZERO);
        } else {
            for c in 0..channels {
                bands::denormalise(
                    &mut spectra[c * MAX_FRAME..c * MAX_FRAME + n],
                    &self.energy[c * BANDS..(c + 1) * BANDS],
                    start,
                    end,
                    m,
                    self.downsample,
                    exponent,
                );
            }
        }
        self.period = self.period.max(MIN_PERIOD);
        self.period_old = self.period_old.max(MIN_PERIOD);
        let (blocks, block, shift) = if transient {
            (m, SHORT, 3)
        } else {
            (1, n, 3 - lm)
        };
        self.mix(spectra, n, channels);
        for c in 0..self.outputs {
            // One coded channel is both channels given out.
            let from = if channels == 2 { c * MAX_FRAME } else { 0 };
            let spectrum = &spectra[from..from + n];
            let memory = &mut self.memory[c];
            for b in 0..blocks {
                mdct::inverse(
                    &spectrum[b..],
                    blocks,
                    &mut memory[at + block * b..],
                    shift,
                    exponent,
                );
            }

            // The post-filter: the last frame's over the first short
            // block, crossing into this frame's.
            comb_filter(
                memory,
                at,
                self.period_old,
                self.period,
                SHORT,
                self.gain_old,
                self.gain,
                self.tapset_old,
                self.tapset,
            );
            if lm != 0 {
                comb_filter(
                    memory,
                    at + SHORT,
                    self.period,
                    filter_period,
                    n - SHORT,
                    self.gain,
                    filter_gain,
                    self.tapset,
                    filter_tapset,
                );
            }
        }
        self.period_old = self.period;
        self.gain_old = self.gain;
        self.tapset_old = self.tapset;
        self.period = filter_period;
        self.gain = filter_gain;
        self.tapset = filter_tapset;
        if lm != 0 {
            self.period_old = self.period;
            self.gain_old = self.gain;
            self.tapset_old = self.tapset;
        }

        // The energies as the next frames will look back on them.
        if channels == 1 {
            self.energy.copy_within(..BANDS, BANDS);
        }
        if transient {
            for (kept, &new) in self.energy_1.iter_mut().zip(&self.energy) {
                *kept = (*kept).min(new);
            }
        } else {
            self.energy_2 = self.energy_1;
            self.energy_1 = self.energy;
        }
        // The background's energy may rise by 2.4 dB a second.
        let rise = energy_times(const { energy(0.001) }, (self.lost + m as u32).min(160));
        for (kept, &new) in self.background.iter_mut().zip(&self.energy) {
            *kept = (*kept + rise).min(new);
        }
        for c in 0..2 {
            for band in (0..start).chain(end..BANDS) {
                self.energy[c * BANDS + band] = ZERO;
                self.energy_1[c * BANDS + band] = NO_ENERGY;
                self.energy_2[c * BANDS + band] = NO_ENERGY;
            }
        }
        // The range decoder's last state is also the seed of the next
        // frame's noise.
        self.final_range = range.range();
        self.seed = self.final_range;
        self.lost = 0;
        Ok(self.give_out(n, out))
    }

    /// Sets the band above the last that `conceal` makes up, which a frame
    /// that is decoded sets by itself.
    pub fn set_end(&mut self, end: usize) {
        self.end = end;
    }

    /// A frame of `samples` at 48 kHz that was lost, made up into `out`.
    /// `start` is the first band the lost frame would have coded: 0, or
    /// `HYBRID_START` after hybrid frames.
    pub fn conceal(&mut self, samples: usize, start: usize, out: &mut [Sound]) -> usize {
        let lm = match samples {
            120 => 0,
            240 => 1,
            480 => 2,
            _ => 3,
        };
        let n = SHORT << lm;
        let wanted = (self.outputs * n / self.downsample).min(out.len());
        self.start = start;
        self.quiet = false;
        if self.lost >= 40 || start != 0 || self.no_pitch {
            // Noise in the shape of the last spectrum, falling towards
            // the background: its own for each channel given out. After a
            // frame of one coded channel both have that one's energies.
            self.shift(n);
            let end = self.end.clamp(start + 1, BANDS);
            let decay = if self.lost == 0 {
                const { energy(1.5) }
            } else {
                const { energy(0.5) }
            };
            let channels = self.outputs;
            for c in 0..channels {
                for band in c * BANDS + start..c * BANDS + end {
                    self.energy[band] = self.background[band].max(self.energy[band] - decay);
                }
            }
            let exponent = self.exponent(start, end, 1 << lm, channels);
            let mut spectra: [Wave; 2 * MAX_FRAME] = [ZERO; 2 * MAX_FRAME];
            let mut seed = self.seed;
            for c in 0..channels {
                let shape = &mut spectra[c * MAX_FRAME..c * MAX_FRAME + n];
                for band in start..end {
                    let from = (tables::BANDS[band] as usize) << lm;
                    let to = (tables::BANDS[band + 1] as usize) << lm;
                    for value in &mut shape[from..to] {
                        seed = bands::lcg(seed);
                        *value = noise(seed);
                    }
                    bands::normalise(&mut shape[from..to], ONE);
                }
                bands::denormalise(
                    shape,
                    &self.energy[c * BANDS..(c + 1) * BANDS],
                    start,
                    end,
                    1 << lm,
                    self.downsample,
                    exponent,
                );
            }
            self.seed = seed;
            for c in 0..channels {
                mdct::inverse(
                    &spectra[c * MAX_FRAME..c * MAX_FRAME + n],
                    1,
                    &mut self.memory[c][HISTORY - n..],
                    3 - lm,
                    exponent,
                );
            }
            self.no_pitch = true;
        } else {
            // The last pitch period, again and again.
            let first = self.lost == 0;
            if first {
                let (left, right) = self.memory.split_at(1);
                self.pitch = plc::pitch(&left[0], (self.outputs == 2).then_some(&right[0][..]));
            }
            for c in 0..self.outputs {
                plc::repeat(&mut self.memory[c], n, self.pitch, first, &mut self.lpc[c]);
            }
            self.join = true;
        }
        self.lost = (self.lost + (1 << lm)).min(10_000);
        self.give_out(n, &mut out[..wanted])
    }

    /// Makes room for a frame of `n` samples in each channel's memory;
    /// after a frame made by repeating a pitch, its end is first made
    /// ready for the next frame to lap onto.
    fn shift(&mut self, n: usize) {
        for c in 0..self.outputs {
            self.memory[c].copy_within(n.., 0);
            if self.join {
                self.fold(c, n);
            }
        }
        self.join = false;
    }

    /// The exponent for the spectra of the bands `start..end`, of as many
    /// channels as were coded.
    fn exponent(&self, start: usize, end: usize, m: usize, channels: usize) -> Exponent {
        let bands =
            |c: usize| bands::loud_bands(&self.energy[c * BANDS..(c + 1) * BANDS], start, end, m);
        exponent((0..channels).flat_map(bands))
    }

    /// Two coded channels for one given out: their mean, in the first.
    fn mix(&self, spectra: &mut [Wave], n: usize, channels: usize) {
        if channels == 2 && self.outputs == 1 {
            let (first, second) = spectra.split_at_mut(MAX_FRAME);
            for (a, &b) in first[..n].iter_mut().zip(&second[..n]) {
                *a = half(*a) + half(b);
            }
        }
    }

    /// After a frame made by repeating a pitch: its end, which the next
    /// frame laps onto, is put through the post-filter backwards and
    /// folded as the transform would have left it, so that the two join.
    fn fold(&mut self, c: usize, n: usize) {
        let at = HISTORY - n;
        let memory = &mut self.memory[c];
        let mut plain = [ZERO; OVERLAP];
        plain.copy_from_slice(&memory[at..at + OVERLAP]);
        if self.gain != ZERO || self.gain_old != ZERO {
            let period = self.period.max(MIN_PERIOD).min(at - 2);
            let taps = TAPS[self.tapset.min(2)].map(|tap| mul(-self.gain, tap));
            if self.gain != ZERO {
                for (i, value) in plain.iter_mut().enumerate() {
                    let back = at + i - period;
                    *value = filtered(memory, at + i, back, &taps);
                }
            }
        }
        for i in 0..OVERLAP / 2 {
            memory[at + i] = mul2(
                plain[OVERLAP - 1 - i],
                tables::WINDOW[i],
                plain[i],
                tables::WINDOW[OVERLAP - i - 1],
            );
        }
    }

    /// The newest `n` samples of each channel through the de-emphasis,
    /// every `downsample`-th of them into `out`, the channels in turn.
    fn give_out(&mut self, n: usize, out: &mut [Sound]) -> usize {
        const COEFFICIENT: Weight = weight(0.850_006_1);
        let outputs = self.outputs;
        let mut written = 0;
        for c in 0..outputs {
            let mut carried = self.deemphasis[c];
            let newest = &self.memory[c][HISTORY - n..HISTORY];
            let targets = out.iter_mut().skip(c).step_by(outputs);
            for (group, out) in newest.chunks_exact(self.downsample).zip(targets) {
                // The first of each group goes out; the filter runs over
                // all.
                let mut first = ZERO;
                for (at, &sample) in group.iter().enumerate() {
                    let value = add(sample + TINY, carried);
                    carried = mul(value, COEFFICIENT);
                    if at == 0 {
                        first = value;
                    }
                }
                *out = first;
                written += 1;
            }
            self.deemphasis[c] = carried;
        }
        written
    }
}

/// Which bands trade time resolution for frequency resolution, and by how
/// many steps.
fn tf_decode(
    range: &mut RangeDecoder<'_>,
    start: usize,
    end: usize,
    transient: bool,
    lm: usize,
) -> [i32; BANDS] {
    const SELECT: [[i8; 8]; 4] = [
        [0, -1, 0, -1, 0, -1, 0, -1],
        [0, -1, 0, -2, 1, 0, 1, -1],
        [0, -2, 0, -3, 2, 0, 1, -1],
        [0, -2, 0, -3, 3, 0, 1, -1],
    ];
    let mut budget = 8 * range.len() as u32;
    let mut tell = range.tell();
    let mut logp = if transient { 2 } else { 4 };
    let reserved = lm > 0 && tell + logp < budget;
    budget -= u32::from(reserved);
    let mut tf = [0i32; BANDS];
    let (mut current, mut changed) = (0usize, 0usize);
    for value in &mut tf[start..end] {
        if tell + logp <= budget {
            current ^= usize::from(range.decode_bit_logp(logp));
            tell = range.tell();
            changed |= current;
        }
        *value = current as i32;
        logp = if transient { 4 } else { 5 };
    }
    let row = &SELECT[lm];
    let base = 4 * usize::from(transient);
    let select = if reserved && row[base + changed] != row[base + 2 + changed] {
        usize::from(range.decode_bit_logp(1))
    } else {
        0
    };
    for value in &mut tf[start..end] {
        *value = i32::from(row[base + 2 * select + *value as usize]);
    }
    tf
}

/// The sample at `here` and, over five taps, those around `back`.
#[inline(always)]
fn filtered(memory: &[Sound], here: usize, back: usize, taps: &[Weight; 3]) -> Sound {
    add3(
        memory[here],
        taps,
        memory[back],
        memory[back + 1] + memory[back - 1],
        memory[back + 2] + memory[back - 2],
    )
}

/// The post-filter: adds to each sample the output one pitch period back,
/// over five taps. Over the first 120 samples it crosses from one period,
/// gain and shape of taps to the next. It works in place on `memory` from
/// `at`, so what it looks back on is already filtered.
#[allow(clippy::too_many_arguments)]
fn comb_filter(
    memory: &mut [Sound],
    at: usize,
    period0: usize,
    period1: usize,
    n: usize,
    gain0: Weight,
    gain1: Weight,
    tapset0: usize,
    tapset1: usize,
) {
    if gain0 == ZERO && gain1 == ZERO {
        return;
    }
    let period0 = period0.clamp(MIN_PERIOD, at - 2);
    let period1 = period1.clamp(MIN_PERIOD, at - 2);
    let g0 = TAPS[tapset0.min(2)].map(|tap| mul(gain0, tap));
    let g1 = TAPS[tapset1.min(2)].map(|tap| mul(gain1, tap));
    let same = gain0 == gain1 && period0 == period1 && tapset0 == tapset1;
    let overlap = if same { 0 } else { OVERLAP.min(n) };
    for i in 0..overlap {
        let here = at + i;
        let window = mul(tables::WINDOW[i], tables::WINDOW[i]);
        let falling = g0.map(|tap| mul(ONE - window, tap));
        let rising = g1.map(|tap| mul(window, tap));
        memory[here] = filtered(memory, here, here - period0, &falling);
        memory[here] = filtered(memory, here, here - period1, &rising);
    }
    if gain1 == ZERO {
        return;
    }
    for i in overlap..n {
        let here = at + i;
        memory[here] = filtered(memory, here, here - period1, &g1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A decoder made only when a frame needs it must be judged as the
    /// new decoder it would be.
    #[test]
    fn unheard_when_new_is_a_new_decoders_answer() {
        for hertz in [8_000, 12_000, 16_000, 24_000, 48_000] {
            for outputs in [1, 2] {
                let decoder = Decoder::with(hertz, outputs);
                for start in 0..=BANDS {
                    assert_eq!(
                        unheard_when_new(hertz, start),
                        decoder.unheard(start),
                        "{hertz} Hz, {outputs} out, from band {start}"
                    );
                }
            }
        }
    }

    /// Sound that has only just begun, after a silence that holds a residue
    /// of far less than one step of 16 bits: the residue must not pass for a
    /// repetition. The periods are those the search in 32-bit floating point
    /// finds.
    #[test]
    fn a_sound_just_begun_has_the_same_pitch_in_both_arithmetics() {
        let mut found = Vec::new();
        for (residue, loud) in [(1, 1), (1, 3), (1, 15), (1, 60), (1, 100), (4, 1)] {
            let mut seed = 11u32;
            let mut memory = [ZERO; HISTORY + OVERLAP];
            for (at, value) in memory[..HISTORY].iter_mut().enumerate() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed >> 16) as i32;
                *value = if at < HISTORY - 120 {
                    let quiet = noise % (2 * residue + 1) - residue;
                    crate::num::part(crate::num::from_i16(quiet as i16), 4096)
                } else {
                    let pulse = if at < HISTORY - 80 { loud } else { -loud / 4 };
                    crate::num::from_i16((pulse + noise % (loud + 1)) as i16)
                };
            }
            found.push(plc::pitch(&memory, None));
        }
        assert_eq!(found, [102, 102, 104, 113, 110, 102]);
    }
}
