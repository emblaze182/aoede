//! The SILK encoder for one channel: speech at 8 or 16 kHz in packets of
//! 10 to 60 ms.
//!
//! A frame is analysed (a short-term filter, a pitch if it has one, a
//! gain for each quarter), and the excitation that drives the decoder's
//! filters closest to the input is found sample by sample.
//!
//! - **The encoder runs the decoder.** The quantiser works on the state
//!   of a real decoder channel and steps it with every frame, so what the
//!   encoder aims at is, to the bit, what a peer's decoder will make.
//! - **The analysis is in floating point** and is the encoder's own: the
//!   format fixes how a decoder reads a frame, not how an encoder finds
//!   it.
//! - **The noise is shaped.** Each sample's aim is moved by the errors
//!   made before it, so that the noise takes most of the signal's own
//!   spectral shape and hides under it.
//! - **A pulse must earn its bits.** The quantiser takes the smaller of
//!   two pulses unless the larger is clearly nearer.
//! - **The rate** is steered by one number, the size of the quantiser's
//!   step against the size of what it quantises, the same for all frames
//!   and moved slowly towards the bits asked: frames are coded to one
//!   quality, not to one size.
//!
//! - **A pulse is settled late.** Two ways of choosing the last pulses
//!   are kept open, and a pulse is settled eight samples on, as the way
//!   that then costs least has it.
//!
//! On request a packet carries a low-rate copy of the frame before it, and
//! long pauses are not sent.
//!
//! A packet holds one frame of 10 or 20 ms, or two or three of 20 ms.

use super::frame::{Carry, Coding, Indices, VOICED};
use super::math::{
    divide_q, inverse_q, mla_w16, mul_w16, mul_w32, round_shift, saturate16, shift_up_saturating,
};
use super::nlsf::{coefficients, from_predictor};
use super::synth::{whiten, Channel, Control};
use super::tables as t;
use super::write::{write_indices, write_pulses};
use super::{Band, Rate, MAX_FRAME, MAX_FRAMES, MAX_ORDER};
use crate::range_encoder::RangeEncoder;

const SUBFRAMES: usize = 4;
const LTP_TAPS: usize = 5;
/// How much of the signal's shape the quantising noise takes: 0 leaves it
/// white, 1 gives it the shape whole. More of it brings the coded
/// spectrum nearer the input's and the waveform further from it.
const SHAPE: f32 = 0.9;
/// What a pulse must gain over the next smaller one, as a part of a step
/// squared, to be chosen: a smaller pulse costs fewer bits, which a finer
/// step uses better.
const DEAD_ZONE: f32 = 0.3;
/// How much coarser a frame's low-rate copy is quantised than the frame:
/// the base-2 log of the step's growth.
const COPY_COARSER: f32 = 1.5;
/// Copies are made from this many bits a second asked, and 500 more for
/// each kHz of the rate, which is 12 kbit/s of Opus at 8 kHz and 16 at
/// 16 kHz; in packets of 10 ms from 7,500 more. Under that a copy takes
/// too much from the frame itself.
const COPIES_FROM: u32 = 7_500;
/// Milliseconds without speech before frames are no longer sent, and the most
/// that are then left out in a row.
const QUIET_BEFORE_UNSENT: u32 = 200;
const MOST_UNSENT: u32 = 400;
/// Ways of choosing the last pulses that are kept open at once (the
/// quantiser is written for two), and how many samples a pulse stays open.
const PATHS: usize = 2;
const DELAY: usize = 8;
/// Samples in the longest quarter of a frame: 5 ms at 16 kHz.
const MAX_QUARTER: usize = MAX_FRAME / 4;
/// How fast the quantiser's step follows the bits made: its logarithm
/// moves by this for a frame of twice the bits asked.
const FOLLOW: f32 = 0.05;
/// Vectors of the first book tried for a frame's filter.
const SURVIVORS: usize = 2;
/// The part of a frame's residual that a repetition must explain for the
/// frame to be coded as voiced.
const VOICING: f32 = 0.2;
/// Input kept before the frame: 20 ms, as far as the decoder looks back.
const MAX_MEMORY: usize = MAX_FRAME;

/// A SILK encoder for one channel.
pub struct Encoder {
    rate: Rate,
    /// The last 20 ms of input, then room for a frame.
    input: [f32; MAX_MEMORY + MAX_FRAME],
    /// The decoder a peer runs, kept in step.
    decoder: Channel,
    carry: Carry,
    frames: u32,
    /// The base-2 log of the quantiser's step over the size of what it
    /// quantises. One for all frames, moved slowly: a frame that needs
    /// more bits than the mean gets them.
    step_log2: f32,
    /// Bits a frame takes in the mean.
    target_bits: f32,
    /// The last packet as the decoder gives it.
    heard: [i16; MAX_FRAMES * MAX_FRAME],
    /// How far the decoder's output was from the input, for the last
    /// samples of the last frame, oldest first.
    error: [f32; MAX_ORDER],
    final_range: u32,
    /// Whether each packet carries low-rate copies of the frames of the
    /// packet before, and those copies, made with the frames themselves,
    /// with the frames and quarters of the packet they are of.
    copies: bool,
    held: [Option<Held>; MAX_FRAMES],
    held_shape: (usize, usize),
    /// Whether silence is sent as nothing; the milliseconds without
    /// speech in a row, and those not sent in a row.
    pauses_unsent: bool,
    quiet: u32,
    unsent: u32,
    ear: Ear,
    /// Whether the filters foresaw most of the last frame: speech, a
    /// tone or music, and not noise.
    foreseen: bool,
}

impl Encoder {
    /// An encoder at `rate`, 8 or 16 kHz, for about `bitrate` bits a
    /// second.
    pub fn new(rate: Rate, bitrate: u32) -> Self {
        Self {
            rate,
            input: [0.0; MAX_MEMORY + MAX_FRAME],
            decoder: Channel::new(),
            carry: Carry::default(),
            frames: 0,
            step_log2: 0.5,
            target_bits: bitrate as f32 / 50.0,
            heard: [0; MAX_FRAMES * MAX_FRAME],
            error: [0.0; MAX_ORDER],
            final_range: 0,
            copies: false,
            held: [None; MAX_FRAMES],
            held_shape: (0, 0),
            pauses_unsent: false,
            quiet: 0,
            unsent: 0,
            ear: Ear::default(),
            foreseen: false,
        }
    }

    /// Has each packet carry a low-rate copy of the speech frame before
    /// it, or not. A peer that loses a packet can then decode the copy
    /// from the next one. The copies come out of the bits asked for, and
    /// are left out where those are too few: under 12 kbit/s at 8 kHz
    /// and 16 kbit/s at 16 kHz, in packets of 10 ms under 20 and 24.
    pub fn send_copies(&mut self, on: bool) {
        self.copies = on;
        if !on {
            self.held = [None; MAX_FRAMES];
        }
    }

    /// Has silence sent as nothing, or not: after 200 ms without speech
    /// `encode` returns 0 for a frame, and the peer's decoder fills the
    /// time with comfort noise. One frame in every 21 is still sent, so
    /// that the noise follows the room's.
    pub fn leave_pauses_unsent(&mut self, on: bool) {
        self.pauses_unsent = on;
    }

    /// Encodes `pcm`, 10, 20, 40 or 60 ms of it, into `out`, which holds
    /// 1,275 bytes or as many as the packet may take, and returns the
    /// bytes written: none for a pause left unsent, and none for a `pcm`
    /// of another length.
    pub fn encode(&mut self, pcm: &[i16], out: &mut [u8]) -> usize {
        let band = self.rate.band();
        let subframe = 5 * band.khz;
        let (frames, subframes) = match (pcm.len() / (2 * subframe), pcm.len() % (2 * subframe)) {
            (1, 0) => (1, 2),
            (2, 0) => (1, 4),
            (4, 0) => (2, 4),
            (6, 0) => (3, 4),
            _ => return 0,
        };
        let frame = subframes * subframe;
        let frame_ms = 5 * subframes as u32;
        let milliseconds = frames as u32 * frame_ms;

        // Each frame is analysed: this needs the input only.
        let mut plans = [Plan::default(); MAX_FRAMES];
        for (plan, pcm) in plans.iter_mut().zip(pcm.chunks_exact(frame)) {
            *plan = self.analyse(band, subframes, pcm);
        }
        let plans = &plans[..frames];

        // A long pause is not sent. The peer's decoder then conceals, and
        // so does ours here, to stay in step with it.
        let mut pause = true;
        for plan in plans {
            self.quiet = if plan.speech {
                0
            } else {
                self.quiet + frame_ms
            };
            pause &= self.quiet > QUIET_BEFORE_UNSENT;
        }
        if self.pauses_unsent && pause && self.unsent < MOST_UNSENT {
            self.unsent += milliseconds;
            for (pcm, heard) in pcm
                .chunks_exact(frame)
                .zip(self.heard.chunks_exact_mut(frame))
            {
                self.decoder.lost(band, subframes, heard);
                self.error = error_of(pcm, heard);
            }
            self.final_range = 0;
            self.held = [None; MAX_FRAMES];
            return 0;
        }
        self.unsent = 0;

        // Copies of this packet's speech frames for the next packet: the
        // same frames with a coarser step, on the decoder as it will be
        // when this packet is lost and the copies stand in for it.
        let mut copies = [None; MAX_FRAMES];
        let mut expected = [0i16; MAX_FRAME];
        let least = COPIES_FROM + 500 * band.khz as u32 + if subframes == 2 { 7_500 } else { 0 };
        let carried = self.target_bits * 50.0 >= least as f32;
        if self.copies && carried && plans.iter().any(|plan| plan.speech) {
            let mut shadow = self.decoder.clone();
            let mut error = self.error;
            let mut heard = [0i16; MAX_FRAME];
            let mut wide = [0i16; MAX_FRAME];
            let mut before = false;
            for (at, (plan, pcm)) in plans.iter().zip(pcm.chunks_exact(frame)).enumerate() {
                let last = at + 1 == frames;
                if !plan.speech {
                    before = false;
                    if !last {
                        shadow.lost(band, subframes, &mut heard[..frame]);
                        error = error_of(pcm, &heard[..frame]);
                    }
                    continue;
                }
                let coding = if before {
                    Coding::Conditional
                } else {
                    Coding::Independent
                };
                before = true;
                let mut held = Held {
                    indices: plan.indices,
                    pulses: [0; MAX_FRAME],
                };
                set_gains(
                    &mut held.indices,
                    &plan.left[..subframes],
                    subframe,
                    self.step_log2 + COPY_COARSER,
                    shadow.last_gain_index,
                    coding,
                );
                let mut control = shadow.control(band, subframes, &mut held.indices, coding);
                Self::quantise(
                    &shadow,
                    &error,
                    band,
                    subframes,
                    &held.indices,
                    &control,
                    pcm,
                    &mut held.pulses[..frame],
                    &mut expected[..frame],
                );
                if !last {
                    for (to, &from) in wide.iter_mut().zip(&held.pulses) {
                        *to = i16::from(from);
                    }
                    shadow.synthesize(
                        band,
                        subframes,
                        &held.indices,
                        &mut control,
                        &wide[..frame],
                        &mut heard[..frame],
                    );
                    shadow.decoded(
                        band,
                        subframes,
                        &held.indices,
                        &control,
                        &mut heard[..frame],
                    );
                    error = error_of(pcm, &heard[..frame]);
                }
                copies[at] = Some(held);
            }
        }
        // Copies held from a packet of another length have no place here.
        if self.held_shape != (frames, subframes) {
            self.held = [None; MAX_FRAMES];
        }
        let held = self.held.iter().enumerate().fold(0, |flags, (at, held)| {
            flags | usize::from(held.is_some()) << at
        });

        // The frames are quantised and written with the step as it
        // stands. Only a packet too large for `out` is done again, with a
        // step twice as large, from the same state of the decoder.
        let start = (self.decoder.clone(), self.carry, self.error);
        let mut step = self.step_log2;
        let mut bytes = [0u8; 1_275];
        let mut pulses = [0i8; MAX_FRAME];
        let mut wide = [0i16; MAX_FRAME];
        let mut used;
        let mut passes = 0;
        loop {
            let mut range = RangeEncoder::new(&mut bytes);
            for plan in plans {
                range.encode_bit_logp(plan.active, 1);
            }
            range.encode_bit_logp(held != 0, 1);
            if held != 0 {
                match frames {
                    2 => range.encode_icdf(held - 1, &t::LBRR_FLAGS_2_ICDF, 8),
                    3 => range.encode_icdf(held - 1, &t::LBRR_FLAGS_3_ICDF, 8),
                    _ => {}
                }
                let mut before = false;
                for copy in &self.held[..frames] {
                    let Some(copy) = copy else {
                        before = false;
                        continue;
                    };
                    let coding = if before {
                        Coding::Conditional
                    } else {
                        Coding::Independent
                    };
                    before = true;
                    write_indices(
                        &mut range,
                        band,
                        subframes,
                        &copy.indices,
                        true,
                        coding,
                        &mut self.carry,
                    );
                    write_pulses(
                        &mut range,
                        &copy.pulses[..frame],
                        copy.indices.signal,
                        copy.indices.offset,
                        frame,
                    );
                }
            }
            for (at, (plan, pcm)) in plans.iter().zip(pcm.chunks_exact(frame)).enumerate() {
                let coding = if at == 0 {
                    Coding::Independent
                } else {
                    Coding::Conditional
                };
                let mut indices = plan.indices;
                set_gains(
                    &mut indices,
                    &plan.left[..subframes],
                    subframe,
                    step,
                    self.decoder.last_gain_index,
                    coding,
                );
                let mut control = self.decoder.control(band, subframes, &mut indices, coding);
                Self::quantise(
                    &self.decoder,
                    &self.error,
                    band,
                    subframes,
                    &indices,
                    &control,
                    pcm,
                    &mut pulses[..frame],
                    &mut expected[..frame],
                );
                write_indices(
                    &mut range,
                    band,
                    subframes,
                    &indices,
                    false,
                    coding,
                    &mut self.carry,
                );
                write_pulses(
                    &mut range,
                    &pulses[..frame],
                    indices.signal,
                    indices.offset,
                    frame,
                );

                // The decoder's step, on what was just written.
                for (to, &from) in wide.iter_mut().zip(&pulses) {
                    *to = i16::from(from);
                }
                let heard = &mut self.heard[at * frame..][..frame];
                self.decoder.synthesize(
                    band,
                    subframes,
                    &indices,
                    &mut control,
                    &wide[..frame],
                    heard,
                );
                // The quantiser's picture of the decoder must be the
                // decoder.
                debug_assert_eq!(expected[..frame], heard[..]);
                // What the decoder does after a frame: it notes the frame
                // for a loss to come, and joins it to a concealed one
                // before it.
                self.decoder
                    .decoded(band, subframes, &indices, &control, heard);
                self.error = error_of(pcm, heard);
            }
            used = (range.tell() as usize + 7) >> 3;
            range.finish();
            self.final_range = range.range();
            passes += 1;
            if used <= out.len() || passes >= 8 {
                break;
            }
            step += 1.0;
            (self.decoder, self.carry, self.error) = (start.0.clone(), start.1, start.2);
        }
        if plans.iter().any(|plan| plan.active) {
            // A packet weighs in the rate as the time it covers.
            let weight = milliseconds as f32 / 20.0;
            let over = (8 * used) as f32 / (self.target_bits * weight) - 1.0;
            self.step_log2 = (self.step_log2 + FOLLOW * weight * over).clamp(-3.0, 4.0);
        }
        let used = used.min(out.len());
        out[..used].copy_from_slice(&bytes[..used]);
        self.held = copies;
        self.held_shape = (frames, subframes);
        used
    }

    /// Looks at one frame of 10 or 20 ms: whether it is speech, its
    /// short-term filter, its pitch if it has one, and how much the two
    /// leave of each quarter. This needs the input only, not the decoder.
    fn analyse(&mut self, band: &Band, subframes: usize, pcm: &[i16]) -> Plan {
        let order = band.order;
        let subframe = 5 * band.khz;
        let frame = subframes * subframe;
        let memory = 20 * band.khz;
        for (to, &from) in self.input[memory..memory + frame].iter_mut().zip(pcm) {
            *to = f32::from(from);
        }

        // A frame with next to nothing in it is coded as a pause.
        let energy: f32 = self.input[memory..memory + frame]
            .iter()
            .map(|&value| value * value)
            .sum::<f32>()
            / frame as f32;
        let active = energy > 100.0;
        // Speech is never less than that, whatever the rounding.
        let speech = self
            .ear
            .hears_speech(&self.input[memory..memory + frame], self.foreseen)
            && active;

        // The short-term filter, as the decoder will have it.
        let mut indices = Indices {
            interpolation: 4,
            seed: (self.frames & 3) as u8,
            ..Indices::default()
        };
        let a = predictor(&self.input[memory - subframe..memory + frame], order);
        let nlsf = nlsf_of(&a[..order]);
        indices.nlsf = band.book.quantise(&nlsf[..order], SURVIVORS);
        let mut a_q12 = [0i16; MAX_ORDER];
        coefficients(&band.book.frequencies(&indices.nlsf)[..order], &mut a_q12);

        // What the filter leaves of the input, 20 ms back and the frame.
        let mut residual = [0f32; MAX_MEMORY + MAX_FRAME];
        for (at, left) in residual[..memory + frame]
            .iter_mut()
            .enumerate()
            .skip(order)
        {
            let mut predicted = 0.0;
            for (back, &coefficient) in a_q12[..order].iter().enumerate() {
                predicted += f32::from(coefficient) * self.input[at - 1 - back];
            }
            *left = self.input[at] - predicted * (1.0 / 4096.0);
        }

        // A pitch, if the frame has one, and what is left once it is
        // taken out too.
        let mut left = [0f32; SUBFRAMES];
        for (k, value) in left[..subframes].iter_mut().enumerate() {
            let from = memory + k * subframe;
            *value = residual[from..from + subframe]
                .iter()
                .map(|&value| value * value)
                .sum();
        }
        if active {
            if let Some(found) = pitch(&residual, band, memory, subframes) {
                indices.signal = VOICED;
                indices.lag = (found.lag - 2 * band.khz) as i16;
                indices.contour = found.contour;
                indices.periodicity = found.book;
                indices.ltp = found.vectors;
                indices.ltp_scale = 0;
                left = found.left;
            } else {
                indices.signal = 1;
            }
        }
        self.foreseen = energy * frame as f32 > FORESEEN * left.iter().sum::<f32>();
        self.input.copy_within(frame..memory + frame, 0);
        self.frames = self.frames.wrapping_add(1);
        Plan {
            indices,
            left,
            active,
            speech,
        }
    }

    /// The range coder's last state for the last frame.
    pub fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Finds the pulses: for every sample the excitation that brings the
    /// decoder's output nearest to the input, given all before it.
    #[allow(clippy::too_many_arguments)] // The decoder's state and a frame.
    fn quantise(
        decoder: &Channel,
        error: &[f32; MAX_ORDER],
        band: &Band,
        subframes: usize,
        indices: &Indices,
        control: &Control,
        pcm: &[i16],
        pulses: &mut [i8],
        expected: &mut [i16],
    ) {
        let order = band.order;
        let subframe = 5 * band.khz;
        let memory = 20 * band.khz;
        let voiced = indices.signal == VOICED;
        let offset_q14 = i32::from(
            t::QUANTIZATION_OFFSETS_Q10[usize::from(indices.signal >> 1)]
                [usize::from(indices.offset)],
        ) << 4;
        // An excitation's value for a pulse, before its sign is drawn.
        let level = |pulse: i32| (pulse << 14) - pulse.signum() * (80 << 4) + offset_q14;

        // The decoder's state as this frame's samples move it. What
        // depends on the last few pulses is held once for each way of
        // choosing them that is still open; `rank` names the places of the
        // open ways, the best first.
        let mut last_gain_q16 = decoder.last_gain_q16;
        let mut whitened = [0i16; MAX_MEMORY];
        let mut residual_q15 = [0i32; MAX_MEMORY + MAX_FRAME];
        let mut residual_at = memory;
        let mut ways = [Way::new(), Way::new()];
        let mut rank = [0usize, 1];
        let mut live = 1;
        ways[0].seed = u32::from(indices.seed);
        for back in 0..MAX_ORDER {
            ways[0].lpc[MAX_QUARTER + back] = decoder.lpc_q14[MAX_ORDER - 1 - back];
            ways[0].error[MAX_QUARTER + back] = error[MAX_ORDER - 1 - back];
        }

        for k in 0..subframes {
            let a_q12 = &control.coefficients_q12[k >> 1][..order];
            let gain_q16 = control.gains_q16[k];
            let mut inverse_gain_q31 = inverse_q(gain_q16, 47);
            let start = k * subframe;
            if k > 0 {
                // The last quarter's newest samples go back to the top.
                let way = &mut ways[rank[0]];
                let from = MAX_QUARTER - subframe;
                way.lpc.copy_within(from..from + MAX_ORDER, MAX_QUARTER);
                way.error.copy_within(from..from + MAX_ORDER, MAX_QUARTER);
            }
            let rescale_q16 = if gain_q16 == last_gain_q16 {
                1 << 16
            } else {
                let scale = divide_q(last_gain_q16, gain_q16, 16);
                for state in &mut ways[rank[0]].lpc[MAX_QUARTER..] {
                    *state = mul_w32(scale, *state);
                }
                scale
            };
            last_gain_q16 = gain_q16;
            let lag = control.lags[k];
            let reach = lag + LTP_TAPS / 2;
            if voiced {
                if k == 0 {
                    let from = memory - reach - order;
                    whiten(
                        &mut whitened[from..memory],
                        &decoder.history[from..memory],
                        a_q12,
                    );
                    inverse_gain_q31 = mul_w16(inverse_gain_q31, control.ltp_scale_q14) << 2;
                    for (scaled, &sample) in residual_q15[residual_at - reach..residual_at]
                        .iter_mut()
                        .zip(&whitened[memory - reach..memory])
                    {
                        *scaled = mul_w16(inverse_gain_q31, i32::from(sample));
                    }
                } else if rescale_q16 != 1 << 16 {
                    for scaled in &mut residual_q15[residual_at - reach..residual_at] {
                        *scaled = mul_w32(rescale_q16, *scaled);
                    }
                }
            }
            // The decoder gives a sample as its state times the gain over
            // 2^30; so this is the state each input sample asks for.
            let to_state = (1u64 << 30) as f64 / f64::from(gain_q16);
            // The noise is given the signal's own shape, flattened: each
            // sample's aim is moved by what the filter, widened, makes of
            // the errors before it. Without this the errors come back
            // through the filter as something more to quantise, and at a
            // low rate that feeds itself.
            //
            // The newest error is the last to be known, so its term is
            // added last: `shape[0]` for it, and `older` for the 15 before
            // it, which the processor sums while that one is still made.
            let mut shape = [0f32; MAX_ORDER];
            let mut widen = to_state as f32 / 4096.0;
            for (to, &coefficient) in shape.iter_mut().zip(a_q12) {
                widen *= SHAPE;
                *to = f32::from(coefficient) * widen;
            }
            let mut older = [0f32; MAX_ORDER];
            older[..MAX_ORDER - 1].copy_from_slice(&shape[1..]);
            let from_state = f64::from(gain_q16) / (1u64 << 30) as f64;
            let taps = &control.ltp_q14[k];
            // A sample of the quarter leaves the open ways once `DELAY`
            // more are chosen.
            let mut give = |way: &Way, at: usize, residual_q15: &mut [i32]| {
                let to = start + at;
                pulses[to] = way.pulses[DELAY + at];
                if voiced {
                    residual_q15[memory + to] = way.driven[DELAY + at] << 1;
                }
                expected[to] = saturate16(round_shift(
                    mul_w32(way.lpc[MAX_QUARTER - 1 - at], gain_q16 >> 6),
                    8,
                ));
            };
            for at in 0..subframe {
                let here = start + at;
                let mut from_pitch = 0i32;
                if voiced {
                    let centre = residual_at - lag;
                    let mut predicted = 2i32;
                    for (back, &tap) in taps.iter().enumerate() {
                        predicted =
                            mla_w16(predicted, residual_q15[centre + 2 - back], i32::from(tap));
                    }
                    from_pitch = predicted << 1;
                }
                residual_at += 1;
                let aim = f64::from(pcm[here]) * to_state;
                // A way's newest sample is at `top`, those before it above.
                let top = MAX_QUARTER - at;

                // Each open way could go on with either of the two pulses
                // nearest to what it now wants, the nearer first. Their
                // costs are found first, and only the best two are made.
                let mut costs = [f32::INFINITY; 2 * PATHS];
                let mut offered = [0i32; 2 * PATHS];
                // For each open way: its seed drawn on, whether the sign is
                // flipped, and what its filter gives.
                let mut drawn = [(0u32, false, 0i32); PATHS];
                for (parent, &place) in rank[..live].iter().enumerate() {
                    let way = &ways[place];
                    let mut predicted = (order >> 1) as i32;
                    for (&state, &coefficient) in way.lpc[top..top + MAX_ORDER].iter().zip(a_q12) {
                        predicted = mla_w16(predicted, state, i32::from(coefficient));
                    }
                    let from_filter = shift_up_saturating(predicted, 4);
                    let shaped = dot(&older, &way.error[top + 1..top + 1 + MAX_ORDER])
                        + shape[0] * way.error[top];
                    let wanted_state = aim as i64 + shaped as i64;
                    let mut wanted = (wanted_state - i64::from(from_filter) - i64::from(from_pitch))
                        .clamp(-(1 << 30), 1 << 30) as i32;

                    // The decoder draws the excitation's sign; what is
                    // wanted is turned the same way first.
                    let seed = way.seed.wrapping_mul(196_314_165).wrapping_add(907_633_515);
                    let flipped = (seed as i32) < 0;
                    if flipped {
                        wanted = -wanted;
                    }
                    let nearest = ((wanted - offset_q14 + (1 << 13)) >> 14).clamp(-100, 100);
                    let other = if wanted > level(nearest) {
                        nearest + 1
                    } else {
                        nearest - 1
                    };
                    for (choice, pulse) in [nearest, other].into_iter().enumerate() {
                        if !(-100..=100).contains(&pulse) {
                            continue;
                        }
                        // A pulse must earn its bits: a smaller one costs
                        // fewer.
                        let distance = (wanted - level(pulse)) as f32 * (1.0 / 16_384.0);
                        costs[2 * parent + choice] =
                            way.cost + distance * distance + DEAD_ZONE * pulse.abs() as f32;
                        offered[2 * parent + choice] = pulse;
                    }
                    drawn[parent] = (seed, flipped, from_filter);
                }

                // The best two by selects, with no branch on a cost, which
                // the processor could not foresee: of two equal, the one
                // offered first, as a stable sort has it. An offer not
                // made costs infinitely much; the nearer pulse is always
                // offered, so the best is one.
                let (mut best, mut next) = if costs[1] < costs[0] { (1, 0) } else { (0, 1) };
                for index in 2..2 * PATHS {
                    let cost = costs[index];
                    let below_best = cost < costs[best];
                    let below_next = cost < costs[next];
                    next = if below_best {
                        best
                    } else if below_next {
                        index
                    } else {
                        next
                    };
                    best = if below_best { index } else { best };
                }
                let two = costs[next] < f32::INFINITY;
                // The best goes on in its way's place, the next in the
                // other place, which first takes what is its way's own.
                // When that is its own place already, the copy changes
                // nothing; made always, it needs no branch that the
                // processor would have to guess.
                let place = rank[best / 2];
                take(&mut ways, rank[next / 2], place ^ 1, top, at);
                for (offer, place) in [(best, place), (next, place ^ 1)]
                    .into_iter()
                    .take(1 + usize::from(two))
                {
                    let (seed, flipped, from_filter) = drawn[offer / 2];
                    let pulse = offered[offer];
                    let mut excitation = level(pulse);
                    if flipped {
                        excitation = -excitation;
                    }
                    // The decoder's own steps.
                    let driven = if voiced {
                        excitation.wrapping_add(from_pitch)
                    } else {
                        excitation
                    };
                    let state = driven.saturating_add(from_filter);
                    let way = &mut ways[place];
                    way.cost = costs[offer];
                    way.seed = seed.wrapping_add(pulse as u32);
                    way.lpc[top - 1] = state;
                    way.error[top - 1] =
                        (f64::from(state) * from_state) as f32 - f32::from(pcm[here]);
                    way.pulses[DELAY + at] = pulse as i8;
                    way.driven[DELAY + at] = driven;
                }
                rank = [place, place ^ 1];
                live = 1 + usize::from(two);

                // The sample `DELAY` back is settled as the best way has
                // it, and the way that has it otherwise ends.
                if at + 1 >= DELAY {
                    let oldest = at + 1 - DELAY;
                    let best = &ways[rank[0]];
                    give(best, oldest, &mut residual_q15);
                    if live == 2
                        && ways[rank[1]].pulses[DELAY + oldest] != best.pulses[DELAY + oldest]
                    {
                        live = 1;
                    }
                }
            }
            // A quarter ends with all its samples settled, as the best
            // way has them.
            for back in (1..DELAY.min(subframe)).rev() {
                give(&ways[rank[0]], subframe - back, &mut residual_q15);
            }
            live = 1;
            ways[rank[0]].cost = 0.0;
        }
    }
}

/// What the analysis found of a frame.
#[derive(Clone, Copy, Default)]
struct Plan {
    indices: Indices,
    /// What the filters leave of each quarter, in power summed.
    left: [f32; SUBFRAMES],
    /// Whether there is anything in the frame, and whether it is speech.
    active: bool,
    speech: bool,
}

/// A frame's low-rate copy, held for the next packet.
#[derive(Clone, Copy)]
struct Held {
    indices: Indices,
    pulses: [i8; MAX_FRAME],
}

/// One way of choosing the last few pulses: what the decoder's state
/// would be, and what the choices cost so far. A sample stays where it was
/// written, by its place in the quarter. Only the newest of the filter's
/// outputs and errors and the samples not yet settled are a way's own:
/// what is settled is the same in every way still open.
struct Way {
    cost: f32,
    seed: u32,
    /// The short-term filter's outputs and the output's distance from the
    /// input, written downwards: a quarter's sample `at` goes at
    /// `MAX_QUARTER - 1 - at`, and the newest `MAX_ORDER` read upwards
    /// from there, newest first. The quarter starts with those of the
    /// quarter before at `MAX_QUARTER`.
    lpc: [i32; MAX_QUARTER + MAX_ORDER],
    /// One longer, for the older errors read from above the newest; the
    /// last is weighed by nothing.
    error: [f32; MAX_QUARTER + MAX_ORDER + 1],
    /// Each sample's pulse, and its excitation with the pitch's part: the
    /// quarter's sample `at` at `DELAY + at`, so that the last `DELAY`
    /// are always a whole window.
    pulses: [i8; DELAY + MAX_QUARTER],
    driven: [i32; DELAY + MAX_QUARTER],
}

impl Way {
    fn new() -> Self {
        Self {
            cost: 0.0,
            seed: 0,
            lpc: [0; MAX_QUARTER + MAX_ORDER],
            error: [0.0; MAX_QUARTER + MAX_ORDER + 1],
            pulses: [0; DELAY + MAX_QUARTER],
            driven: [0; DELAY + MAX_QUARTER],
        }
    }
}

/// Has the way at `to` take what is the way at `from`'s own, before the
/// quarter's sample `at` goes at `top - 1`: the newest outputs and errors,
/// and the last `DELAY` samples, which hold those not yet settled. Through
/// a copy in registers, so that `from` may be `to`.
fn take(ways: &mut [Way; PATHS], from: usize, to: usize, top: usize, at: usize) {
    let way = &ways[from];
    let lpc: [i32; MAX_ORDER] = way.lpc[top..top + MAX_ORDER].try_into().unwrap();
    let error: [f32; MAX_ORDER] = way.error[top..top + MAX_ORDER].try_into().unwrap();
    let pulses: [i8; DELAY] = way.pulses[at..at + DELAY].try_into().unwrap();
    let driven: [i32; DELAY] = way.driven[at..at + DELAY].try_into().unwrap();
    let way = &mut ways[to];
    way.lpc[top..top + MAX_ORDER].copy_from_slice(&lpc);
    way.error[top..top + MAX_ORDER].copy_from_slice(&error);
    way.pulses[at..at + DELAY].copy_from_slice(&pulses);
    way.driven[at..at + DELAY].copy_from_slice(&driven);
}

/// What tells speech from the noise of the line: the power of the lower
/// and of the upper half of the band, each against a floor that follows
/// the noise.
///
/// A floor falls to a quieter frame within a few frames, and rises
/// slowly: by a twelfth of a dB a frame under what is taken for noise,
/// and by a tenth of that under what is taken for speech, so that noise
/// which grows louder is noise again after some seconds. Only in the
/// first half second does it rise fast, to find the line's noise. After
/// a frame that the filters foresaw most of, a floor does not rise under
/// speech at all: a tone or music, however steady, is not taken for
/// noise, since noise is what cannot be foreseen.
#[derive(Clone, Copy)]
struct Ear {
    floor: [f32; 2],
    frames: u32,
}

impl Default for Ear {
    fn default() -> Self {
        Self {
            floor: [LEAST_FLOOR; 2],
            frames: 0,
        }
    }
}

/// A frame is foreseen if its power is this many times what the filters
/// leave of it.
const FORESEEN: f32 = 4.0;
/// How far over its floor a half of the band is speech, in power.
const OVER_FLOOR: f32 = 4.0;
/// The least a floor is: a frame under four times this in both halves
/// is a pause on any line.
const LEAST_FLOOR: f32 = 25.0;

impl Ear {
    fn hears_speech(&mut self, frame: &[f32], foreseen: bool) -> bool {
        // The two halves of the band, by sums and differences of pairs.
        let (mut low, mut high) = (0f32, 0f32);
        for pair in frame.chunks_exact(2) {
            let (sum, difference) = (pair[0] + pair[1], pair[0] - pair[1]);
            low += sum * sum;
            high += difference * difference;
        }
        let scale = 0.5 / frame.len() as f32;
        let power = [low * scale, high * scale];
        // In the first half second the floors rise fast, to find the
        // line's noise wherever it is.
        let rise = if self.frames < 25 { 2.0 } else { 1.002 };
        self.frames += 1;
        let mut speech = false;
        for (floor, power) in self.floor.iter_mut().zip(power) {
            if power < *floor {
                *floor += 0.25 * (power - *floor);
            } else if power < OVER_FLOOR * *floor {
                *floor *= 1.02;
            } else {
                if !foreseen {
                    *floor *= rise;
                }
                speech = true;
            }
            *floor = floor.max(LEAST_FLOOR);
        }
        speech
    }
}

/// How far the decoder's output was from the input, for the last samples
/// of a frame, oldest first.
fn error_of(pcm: &[i16], heard: &[i16]) -> [f32; MAX_ORDER] {
    let mut error = [0f32; MAX_ORDER];
    let from = heard.len() - MAX_ORDER;
    for (error, (&heard, &pcm)) in error.iter_mut().zip(heard[from..].iter().zip(&pcm[from..])) {
        *error = f32::from(heard) - f32::from(pcm);
    }
    error
}

/// Sets a frame's gains: for each quarter the size of what the filters
/// leave of it, times two to the `step`.
fn set_gains(
    indices: &mut Indices,
    left: &[f32],
    subframe: usize,
    step: f32,
    mut last: i32,
    coding: Coding,
) {
    for (k, (gain, &left)) in indices.gains.iter_mut().zip(left).enumerate() {
        let rms = (left / subframe as f32).sqrt().max(1.0);
        let wanted = rms * step.exp2() * 65_536.0;
        *gain = gain_index(wanted, &mut last, k == 0 && coding != Coding::Conditional);
    }
}

/// A predictor for `signal`: by the autocorrelation of its windowed
/// samples.
fn predictor(signal: &[f32], order: usize) -> [f64; MAX_ORDER] {
    let n = signal.len();
    let mut windowed = [0f32; MAX_FRAME + MAX_FRAME / 4];
    let rise = n / 5;
    let fall = n / 10;
    for (at, (to, &from)) in windowed.iter_mut().zip(signal).enumerate() {
        let weight = if at < rise {
            (core::f32::consts::FRAC_PI_2 * (at as f32 + 0.5) / rise as f32).sin()
        } else if at >= n - fall {
            (core::f32::consts::FRAC_PI_2 * ((n - at) as f32 - 0.5) / fall as f32).sin()
        } else {
            1.0
        };
        *to = from * weight;
    }
    let mut wide = [0f64; MAX_FRAME + MAX_FRAME / 4];
    for (to, &from) in wide.iter_mut().zip(&windowed[..n]) {
        *to = f64::from(from);
    }
    let mut ac = [0f64; MAX_ORDER + 1];
    if order == 10 {
        ac[..11].copy_from_slice(&autocorrelation::<11>(&wide[..n]));
    } else {
        ac = autocorrelation::<{ MAX_ORDER + 1 }>(&wide[..n]);
    }
    // A noise floor, and a taper over the lags, keep the filter tame.
    ac[0] = ac[0] * 1.0001 + 1.0;
    for (lag, value) in ac[..=order].iter_mut().enumerate().skip(1) {
        *value *= 1.0 - 6e-5 * (lag * lag) as f64;
    }
    let mut a = [0f64; MAX_ORDER];
    let mut error = ac[0];
    for i in 0..order {
        let mut sum = ac[i + 1];
        for j in 0..i {
            sum -= a[j] * ac[i - j];
        }
        let reflection = sum / error;
        a[i] = reflection;
        for j in 0..(i + 1) >> 1 {
            let (low, high) = (a[j], a[i - 1 - j]);
            a[j] = low - reflection * high;
            if j != i - 1 - j {
                a[i - 1 - j] = high - reflection * low;
            }
        }
        error *= 1.0 - reflection * reflection;
        if error <= 1e-9 * ac[0] {
            break;
        }
    }
    a
}

/// The frequencies of a predictor; of a slightly widened one if its roots
/// are not found, and evenly spread ones if nothing helps.
/// The autocorrelation of `signal` at lags 0 to `LAGS - 1`, in one pass
/// over the samples: the sums of all lags go on side by side, and none
/// waits long on its own last addition. Each lag's products are added in
/// the order of the samples, starting from -0.0 as `Iterator::sum` does.
fn autocorrelation<const LAGS: usize>(signal: &[f64]) -> [f64; LAGS] {
    let mut ac = [-0.0f64; LAGS];
    let (first, rest) = signal.split_at((LAGS - 1).min(signal.len()));
    for (at, &newest) in first.iter().enumerate() {
        for (lag, sum) in ac[..=at].iter_mut().enumerate() {
            *sum += newest * signal[at - lag];
        }
    }
    for (at, &newest) in rest.iter().enumerate() {
        let past: &[f64; LAGS] = signal[at..at + LAGS].try_into().unwrap();
        for (lag, sum) in ac.iter_mut().enumerate() {
            *sum += newest * past[LAGS - 1 - lag];
        }
    }
    ac
}

fn nlsf_of(a: &[f64]) -> [i16; MAX_ORDER] {
    let order = a.len();
    let mut widened = [0f64; MAX_ORDER];
    widened[..order].copy_from_slice(a);
    for _ in 0..8 {
        if let Some(nlsf) = from_predictor(&widened[..order]) {
            return nlsf;
        }
        let mut chirp = 1.0;
        for value in &mut widened[..order] {
            chirp *= 0.98;
            *value *= chirp;
        }
    }
    let mut flat = [0i16; MAX_ORDER];
    for (at, value) in flat[..order].iter_mut().enumerate() {
        *value = ((at + 1) * 32_768 / (order + 1)) as i16;
    }
    flat
}

/// The index that codes a gain nearest to `wanted_q16`, moving `last` as
/// the decoder's own gain index moves.
fn gain_index(wanted_q16: f32, last: &mut i32, absolute: bool) -> u8 {
    const FLOOR_Q7: f32 = ((2 * 128) / 6 + 16 * 128) as f32;
    // 64 steps over the logarithm.
    let log_q7 = 128.0 * wanted_q16.max(1.0).log2();
    let mut index = ((log_q7 - FLOOR_Q7) * 63.0 / 1834.0).round() as i32;
    index = index.clamp(0, 63);
    let written;
    if absolute {
        index = index.max(*last - 16);
        *last = index;
        written = index;
    } else {
        let mut step = index - *last;
        let double_above = 8 + *last;
        if step > double_above {
            step = double_above + ((step - double_above + 1) >> 1);
        }
        step = step.clamp(-4, 36);
        *last += if step > double_above {
            (step << 1) - double_above
        } else {
            step
        };
        *last = (*last).clamp(0, 63);
        written = step + 4;
    }
    written as u8
}

/// A frame's pitch.
struct Pitch {
    /// The frame's lag, and the contour of small offsets from it that the
    /// quarters follow.
    lag: usize,
    contour: u8,
    book: u8,
    vectors: [u8; SUBFRAMES],
    /// What is left of each quarter's residual once the pitch is taken
    /// out.
    left: [f32; SUBFRAMES],
}

/// A quarter's offset from the frame's lag under a contour.
fn contour_offset(band: &Band, subframes: usize, quarter: usize, contour: usize) -> i32 {
    i32::from(match (band.khz == 8, subframes == SUBFRAMES) {
        (true, true) => t::PITCH_CONTOURS_NB[quarter][contour],
        (true, false) => t::PITCH_CONTOURS_10MS_NB[quarter][contour],
        (false, true) => t::PITCH_CONTOURS[quarter][contour],
        (false, false) => t::PITCH_CONTOURS_10MS[quarter][contour],
    })
}

/// The sum of the products of two runs of samples, in eight parts side
/// by side.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0f32; 8];
    let (a_wide, a_rest) = a.split_at(a.len() & !7);
    let (b_wide, b_rest) = b.split_at(a_wide.len());
    for (x, y) in a_wide.chunks_exact(8).zip(b_wide.chunks_exact(8)) {
        for lane in 0..8 {
            sums[lane] += x[lane] * y[lane];
        }
    }
    let mut sum = sums.iter().sum::<f32>();
    for (&x, &y) in a_rest.iter().zip(b_rest) {
        sum += x * y;
    }
    sum
}

/// How well the `len` samples at `from` repeat what lies `lag` before
/// them: the part of their power the repetition explains, times that
/// power.
fn repeats(signal: &[f32], from: usize, len: usize, lag: usize) -> f32 {
    let target = &signal[from..from + len];
    let past = &signal[from - lag..from - lag + len];
    let cross = dot(target, past);
    if cross <= 0.0 {
        0.0
    } else {
        cross * cross / (dot(past, past) + 1.0)
    }
}

/// Looks for a pitch in the frame's residual: the lag at which it repeats
/// best, how the lag drifts over the frame's quarters, and the long-term
/// filter for each quarter. None for a frame that does not repeat.
fn pitch(residual: &[f32], band: &Band, memory: usize, subframes: usize) -> Option<Pitch> {
    let subframe = 5 * band.khz;
    let frame = subframes * subframe;
    // The decoder keeps a lag within these; the long-term filter reads
    // two samples to either side of it.
    let (lowest, highest) = (2 * band.khz, 18 * band.khz);
    let energy = dot(
        &residual[memory..memory + frame],
        &residual[memory..memory + frame],
    ) + 1.0;

    // Coarsely first, for the frame as a whole, at 4 kHz: each sample the
    // mean of two or four.
    let thin = band.khz / 4;
    let mut thinned = [0f32; (MAX_MEMORY + MAX_FRAME) / 2];
    let count = (memory + frame) / thin;
    for (to, from) in thinned[..count].iter_mut().zip(residual.chunks_exact(thin)) {
        *to = from.iter().sum::<f32>();
    }
    let mut coarse = (0f32, lowest);
    for lag in lowest / thin..=highest / thin {
        let value = repeats(&thinned, memory / thin, frame / thin, lag);
        if value > coarse.0 {
            coarse = (value, lag * thin);
        }
    }

    // Around it, each quarter against each lag near by; then the lag and
    // contour under which the quarters together repeat best.
    const NEAR: usize = 12;
    let first = coarse.1.saturating_sub(NEAR).max(lowest);
    let last = (coarse.1 + NEAR).min(highest);
    let mut scores = [[0f32; 2 * NEAR + 1]; SUBFRAMES];
    let scores = &mut scores[..subframes];
    for (k, row) in scores.iter_mut().enumerate() {
        for (lag, value) in (first..=last).zip(row.iter_mut()) {
            *value = repeats(residual, memory + k * subframe, subframe, lag);
        }
    }
    let contours = match (band.khz == 8, subframes == SUBFRAMES) {
        (true, true) => 11,
        (true, false) => 3,
        (false, true) => 34,
        (false, false) => 12,
    };
    // The lag must fit its code: 32 coarse steps of half the rate in kHz.
    let most = lowest + 32 * (band.khz / 2) - 1;
    let mut best = (0f32, coarse.1.min(most), 0usize);
    for lag in first..=last.min(most) {
        'contour: for contour in 0..contours {
            let mut total = 0.0;
            for (k, row) in scores.iter().enumerate() {
                let at = lag as i32 + contour_offset(band, subframes, k, contour);
                if at < first as i32 || at > last as i32 {
                    continue 'contour;
                }
                total += row[at as usize - first];
            }
            // A flat contour wins a near tie: it costs fewest bits.
            if total > best.0 * 1.001 {
                best = (total, lag, contour);
            }
        }
    }
    let (found, lag, contour) = best;
    // How much of the frame the repetition explains.
    if found / energy < VOICING {
        return None;
    }

    // For each quarter, and each of the three books, the filter that
    // leaves least.
    let books: [&[[i8; LTP_TAPS]]; 3] = [
        &t::LTP_FILTER_0_Q7,
        &t::LTP_FILTER_1_Q7,
        &t::LTP_FILTER_2_Q7,
    ];
    let mut picks = [[0u8; SUBFRAMES]; 3];
    let mut lefts = [[0f32; SUBFRAMES]; 3];
    for k in 0..subframes {
        let from = memory + k * subframe;
        let lag = (lag as i32 + contour_offset(band, subframes, k, contour)) as usize;
        let target = &residual[from..from + subframe];
        // The five samples around one lag back, for every sample.
        let past = |tap: usize| &residual[from + 2 - lag - tap..][..subframe];
        let own = dot(target, target);
        let mut cross = [0f32; LTP_TAPS];
        let mut matrix = [[0f32; LTP_TAPS]; LTP_TAPS];
        #[allow(clippy::needless_range_loop)] // A matrix filled on both sides.
        for i in 0..LTP_TAPS {
            cross[i] = dot(target, past(i));
            for j in i..LTP_TAPS {
                let value = dot(past(i), past(j));
                matrix[i][j] = value;
                matrix[j][i] = value;
            }
        }
        for (book, filters) in books.iter().enumerate() {
            let mut least = f32::MAX;
            for (index, filter) in filters.iter().enumerate() {
                let b = filter.map(|tap| f32::from(tap) * (1.0 / 128.0));
                let mut left = own;
                for i in 0..LTP_TAPS {
                    left -= 2.0 * b[i] * cross[i];
                    for j in 0..LTP_TAPS {
                        left += b[i] * b[j] * matrix[i][j];
                    }
                }
                if left < least {
                    least = left;
                    picks[book][k] = index as u8;
                }
            }
            lefts[book][k] = least.max(0.0);
        }
    }
    let total = |book: usize| lefts[book].iter().sum::<f32>();
    let book = (0..3)
        .min_by(|&a, &b| total(a).total_cmp(&total(b)))
        .unwrap_or(0);
    Some(Pitch {
        lag,
        contour: contour as u8,
        book: book as u8,
        vectors: picks[book],
        left: lefts[book],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::RangeDecoder;

    /// A voice-like test signal: a pulse train through two resonances,
    /// with a pause in the middle.
    fn voice(rate: usize, samples: usize) -> Vec<i16> {
        let (mut y1, mut y2, mut z1, mut z2) = (0f64, 0f64, 0f64, 0f64);
        let mut phase = 0f64;
        let mut seed = 12_345u32;
        (0..samples)
            .map(|at| {
                let time = at as f64 / rate as f64;
                let pitch = 110.0 + 40.0 * (2.0 * core::f64::consts::PI * 0.7 * time).sin();
                phase += pitch / rate as f64;
                let mut pulse = 0.0;
                if phase >= 1.0 {
                    phase -= 1.0;
                    pulse = 1.0;
                }
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                pulse += 0.01 * (f64::from(seed >> 16) / 65_536.0 - 0.5);
                let resonance = |x: f64, hz: f64, a: &mut f64, b: &mut f64| {
                    let r = (-core::f64::consts::PI * 90.0 / rate as f64).exp();
                    let c = 2.0 * r * (2.0 * core::f64::consts::PI * hz / rate as f64).cos();
                    let y = x + c * *a - r * r * *b;
                    *b = *a;
                    *a = y;
                    y * (1.0 - r)
                };
                let value = 30.0 * resonance(pulse, 650.0, &mut y1, &mut y2)
                    + 18.0 * resonance(pulse, 1_400.0, &mut z1, &mut z2);
                let level = if (0.9..1.2).contains(&time) {
                    0.0
                } else {
                    9_000.0
                };
                (value * level).clamp(-32_000.0, 32_000.0) as i16
            })
            .collect()
    }

    /// Encodes a signal and decodes it with the SILK decoder; returns the
    /// decoded signal and the bits used a second.
    fn round_trip(rate: Rate, bitrate: u32, signal: &[i16]) -> (Vec<i16>, f32) {
        let (decoded, made, _) = round_trip_with(rate, bitrate, signal, false);
        (decoded, made)
    }

    /// The same, with pauses left unsent if asked; also returns the
    /// frames that were not sent.
    fn round_trip_with(
        rate: Rate,
        bitrate: u32,
        signal: &[i16],
        pauses_unsent: bool,
    ) -> (Vec<i16>, f32, usize) {
        round_trip_at(rate, bitrate, signal, pauses_unsent, 20)
    }

    /// With copies sent and pauses not: every third packet is lost and
    /// asked of the next one, and a packet that came must end the range
    /// decoder where the encoder ended.
    fn round_trip_with_copies(rate: Rate, bitrate: u32, signal: &[i16], milliseconds: usize) {
        let frame = milliseconds * rate.hertz() / 1000;
        let output = if rate.hertz() == 8_000 {
            super::super::Output::Hz8000
        } else {
            super::super::Output::Hz16000
        };
        let mut encoder = Encoder::new(rate, bitrate);
        encoder.send_copies(true);
        encoder.leave_pauses_unsent(true);
        let mut decoder = super::super::Decoder::new(output);
        let mut lost = false;
        for (number, pcm) in signal.chunks_exact(frame).enumerate() {
            let mut bytes = [0u8; 1_275];
            let used = encoder.encode(pcm, &mut bytes);
            let mut out = [0i16; 960];
            if used == 0 {
                decoder.conceal(milliseconds, &mut out);
                lost = false;
                continue;
            }
            // Every third packet is lost, and asked of the next.
            if lost {
                let mut reader = RangeDecoder::new(&bytes[..used]);
                decoder
                    .recover(&mut reader, rate, milliseconds, false, &mut out)
                    .unwrap();
            }
            lost = number % 3 == 0;
            if !lost {
                let mut reader = RangeDecoder::new(&bytes[..used]);
                decoder
                    .decode(&mut reader, rate, milliseconds, false, &mut out)
                    .unwrap();
                assert_eq!(reader.range(), encoder.final_range());
            }
        }
    }

    /// The same, in packets of so many milliseconds.
    fn round_trip_at(
        rate: Rate,
        bitrate: u32,
        signal: &[i16],
        pauses_unsent: bool,
        milliseconds: usize,
    ) -> (Vec<i16>, f32, usize) {
        let khz = rate.hertz() / 1000;
        let frame = milliseconds * khz;
        let output = if khz == 8 {
            super::super::Output::Hz8000
        } else {
            super::super::Output::Hz16000
        };
        let mut encoder = Encoder::new(rate, bitrate);
        encoder.leave_pauses_unsent(pauses_unsent);
        let mut unsent = 0;
        let mut decoder = super::super::Decoder::new(output);
        let mut decoded = Vec::new();
        let mut bits = 0usize;
        for pcm in signal.chunks_exact(frame) {
            let mut bytes = [0u8; 1_275];
            let used = encoder.encode(pcm, &mut bytes);
            bits += 8 * used;
            let mut out = [0i16; 960];
            let samples = if used == 0 {
                unsent += 1;
                decoder.conceal(milliseconds, &mut out)
            } else {
                let mut reader = RangeDecoder::new(&bytes[..used]);
                decoder
                    .decode(&mut reader, rate, milliseconds, false, &mut out)
                    .unwrap()
            };
            assert_eq!(samples, frame);
            // What a decoder makes is what the encoder aimed at.
            let delay = if khz == 8 { 5 } else { 13 };
            assert_eq!(out[delay..frame], encoder.heard[..frame - delay]);
            decoded.extend_from_slice(&out[..frame]);
        }
        let seconds = signal.len() as f32 / rate.hertz() as f32;
        (decoded, bits as f32 / seconds, unsent)
    }

    /// The signal over the error, in dB, with the decoder's delay taken
    /// out.
    fn snr(signal: &[i16], decoded: &[i16], delay: usize) -> f64 {
        let (mut power, mut noise) = (0f64, 0f64);
        for (at, &wanted) in signal.iter().enumerate().skip(2_000) {
            let Some(&got) = decoded.get(at + delay) else {
                break;
            };
            power += f64::from(wanted) * f64::from(wanted);
            let error = f64::from(wanted) - f64::from(got);
            noise += error * error;
        }
        10.0 * (power / noise.max(1.0)).log10()
    }

    #[test]
    fn hard_signals_are_encoded_and_decoded_alike() {
        let mut seed = 99u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as i16
        };
        for rate in [Rate::Hz8000, Rate::Hz16000] {
            let samples = rate.hertz();
            let signals: [Vec<i16>; 6] = [
                vec![0; samples],
                vec![i16::MAX; samples],
                (0..samples)
                    .map(|at| if at & 1 == 0 { i16::MAX } else { i16::MIN })
                    .collect(),
                (0..samples)
                    .map(|at| {
                        if (at / 40) & 1 == 0 {
                            i16::MAX
                        } else {
                            i16::MIN
                        }
                    })
                    .collect(),
                (0..samples).map(|_| noise()).collect(),
                (0..samples)
                    .map(|at| if at % 2_000 < 1_000 { 0 } else { noise() >> 9 })
                    .collect(),
            ];
            for signal in &signals {
                for bitrate in [6_000, 40_000] {
                    for milliseconds in [10, 20, 40, 60] {
                        // `round_trip_at` checks each packet against the
                        // encoder's own picture of the decoder.
                        round_trip_at(rate, bitrate, signal, false, milliseconds);
                        round_trip_with_copies(rate, bitrate, signal, milliseconds);
                    }
                }
            }
        }
    }

    #[test]
    fn a_long_pause_is_not_sent() {
        for rate in [Rate::Hz8000, Rate::Hz16000] {
            // Speech, 1.2 s of silence, speech: 60 frames of silence, of
            // which 10 are sent before the pause is taken for one, and 2
            // more to keep the noise.
            let hertz = rate.hertz();
            let mut signal = voice(hertz, hertz / 2);
            signal.extend(core::iter::repeat_n(0i16, hertz * 6 / 5));
            signal.extend(voice(hertz, hertz / 2));
            let (decoded, _, unsent) = round_trip_with(rate, 16_000, &signal, true);
            assert_eq!(unsent, 48);
            assert_eq!(decoded.len(), signal.len());
            // With the pauses sent, nothing is left out.
            assert_eq!(round_trip_with(rate, 16_000, &signal, false).2, 0);
        }
    }

    /// Noise of about the given size, the same each time.
    fn hiss(samples: usize, size: i32) -> Vec<i16> {
        let mut seed = 7u32;
        (0..samples)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (((seed >> 16) as i16 as i32 * size) >> 14) as i16
            })
            .collect()
    }

    /// The frames of `signal` that are not sent, as flags.
    fn unsent(rate: Rate, signal: &[i16]) -> Vec<bool> {
        let mut encoder = Encoder::new(rate, 16_000);
        encoder.leave_pauses_unsent(true);
        signal
            .chunks_exact(rate.hertz() / 50)
            .map(|pcm| encoder.encode(pcm, &mut [0u8; 1_275]) == 0)
            .collect()
    }

    #[test]
    fn a_pause_with_noise_in_it_is_not_sent() {
        for rate in [Rate::Hz8000, Rate::Hz16000] {
            // A line with noise on it: a second of it alone, speech, 1.2 s
            // more of it alone, speech.
            let hertz = rate.hertz();
            let mut signal = vec![0i16; hertz];
            signal.extend(voice(hertz, hertz / 2));
            signal.extend(core::iter::repeat_n(0i16, hertz * 6 / 5));
            signal.extend(voice(hertz, hertz / 2));
            for (sample, noise) in signal.iter_mut().zip(hiss(4 * hertz, 150)) {
                *sample = sample.saturating_add(noise);
            }
            let unsent = unsent(rate, &signal);
            // The speech is all sent, and most of the rest is not.
            assert!(unsent[50..75].iter().all(|&unsent| !unsent));
            assert!(unsent[135..160].iter().all(|&unsent| !unsent));
            let count = unsent.iter().filter(|&&unsent| unsent).count();
            assert!(count >= 70, "{count} frames unsent");
            // And the peer's decoder stays in step through it all.
            round_trip_with(rate, 16_000, &signal, true);
        }
    }

    #[test]
    fn noise_that_grows_louder_is_taken_for_noise_again() {
        for rate in [Rate::Hz8000, Rate::Hz16000] {
            let hertz = rate.hertz();
            let mut signal = hiss(2 * hertz, 100);
            signal.extend(hiss(12 * hertz, 300));
            let unsent = unsent(rate, &signal);
            assert!(unsent[600..].iter().filter(|&&unsent| unsent).count() > 80);
        }
    }

    #[test]
    fn a_long_tone_is_sent_whole() {
        for rate in [Rate::Hz8000, Rate::Hz16000] {
            // Half a second of a line with noise on it, then a tone 14 dB
            // over the noise for 40 s.
            let hertz = rate.hertz();
            let mut signal = hiss(41 * hertz, 100);
            for (at, sample) in signal.iter_mut().enumerate().skip(hertz / 2) {
                let turn = 2.0 * core::f64::consts::PI * 440.0 * at as f64 / hertz as f64;
                *sample += (800.0 * turn.sin()) as i16;
            }
            let unsent = unsent(rate, &signal);
            assert!(unsent[25..].iter().all(|&unsent| !unsent));
        }
    }

    #[test]
    fn a_lost_frame_is_recovered_from_our_copy_in_the_next_packet() {
        for (rate, output) in [
            (Rate::Hz8000, super::super::Output::Hz8000),
            (Rate::Hz16000, super::super::Output::Hz16000),
        ] {
            for milliseconds in [10, 20, 40, 60] {
                let hertz = rate.hertz();
                let frame = milliseconds * hertz / 1000;
                let signal = voice(hertz, 3 * hertz);
                let mut encoder = Encoder::new(rate, 24_000);
                encoder.send_copies(true);
                let packets: Vec<Vec<u8>> = signal
                    .chunks_exact(frame)
                    .map(|pcm| {
                        let mut bytes = [0u8; 1_275];
                        let used = encoder.encode(pcm, &mut bytes);
                        bytes[..used].to_vec()
                    })
                    .collect();
                // Every fifth packet is lost. One decoder asks the next packet
                // for its copy, the other conceals.
                let mut recovering = super::super::Decoder::new(output);
                let mut concealing = super::super::Decoder::new(output);
                let (mut recovered, mut concealed, mut power) = (0f64, 0f64, 0f64);
                let delay = if hertz == 8_000 { 5 } else { 13 };
                for (number, bytes) in packets.iter().enumerate() {
                    let lost = number % 5 == 4 && number + 1 < packets.len();
                    let mut ours = [0i16; 960];
                    let mut theirs = [0i16; 960];
                    if lost {
                        let mut next = RangeDecoder::new(&packets[number + 1]);
                        recovering
                            .recover(&mut next, rate, milliseconds, false, &mut ours)
                            .unwrap();
                        concealing.conceal(milliseconds, &mut theirs);
                    } else {
                        for (decoder, out) in
                            [(&mut recovering, &mut ours), (&mut concealing, &mut theirs)]
                        {
                            let mut reader = RangeDecoder::new(bytes);
                            decoder
                                .decode(&mut reader, rate, milliseconds, false, out)
                                .unwrap();
                        }
                    }
                    if lost
                        && signal[number * frame..][..frame]
                            .iter()
                            .any(|&s| s.abs() > 500)
                    {
                        for at in delay..frame {
                            let wanted = f64::from(signal[number * frame + at - delay]);
                            power += wanted * wanted;
                            recovered += (wanted - f64::from(ours[at])).powi(2);
                            concealed += (wanted - f64::from(theirs[at])).powi(2);
                        }
                    }
                }
                let recovered = 10.0 * (power / recovered).log10();
                let concealed = 10.0 * (power / concealed).log10();
                println!(
                "{rate:?}, {milliseconds} ms: lost packets at {recovered:.1} dB recovered, {concealed:.1} dB concealed"
            );
                assert!(recovered > 6.0 && recovered > concealed + 5.0);
            }
        }
    }

    #[test]
    fn packets_of_10_40_and_60_ms_survive_the_encoder_and_the_decoder() {
        for (rate, bitrate, delay) in [(Rate::Hz8000, 16_000, 5), (Rate::Hz16000, 24_000, 13)] {
            let signal = voice(rate.hertz(), 3 * rate.hertz());
            for milliseconds in [10, 40, 60] {
                let (decoded, made, _) = round_trip_at(rate, bitrate, &signal, false, milliseconds);
                let snr = snr(&signal, &decoded, delay);
                println!("{rate:?}, {milliseconds} ms: {made:.0} bit/s, {snr:.1} dB");
                assert!(snr > 8.0);
                assert!((made / bitrate as f32 - 1.0).abs() < 0.5);
            }
        }
    }

    #[test]
    fn a_long_pause_is_not_sent_in_packets_of_any_length() {
        for rate in [Rate::Hz8000, Rate::Hz16000] {
            let hertz = rate.hertz();
            let mut signal = voice(hertz, hertz * 6 / 10);
            signal.extend(core::iter::repeat_n(0i16, hertz * 6 / 5));
            signal.extend(voice(hertz, hertz * 6 / 10));
            // 1.2 s of silence: all but the first 200 ms unsent, and one
            // packet sent after 400 ms of that to keep the noise.
            for (milliseconds, most) in [(10, 98), (40, 23), (60, 15)] {
                let (_, _, unsent) = round_trip_at(rate, 16_000, &signal, true, milliseconds);
                assert!(
                    unsent <= most && unsent + 4 >= most,
                    "{milliseconds} ms: {unsent}"
                );
            }
        }
    }

    #[test]
    fn copies_are_left_out_where_the_rate_cannot_carry_them() {
        // At 10 ms and 12 kbit/s a copy would take the frame's own bits:
        // the stream is the one made without copies.
        let signal = voice(8_000, 16_000);
        let mut with = Encoder::new(Rate::Hz8000, 11_600);
        with.send_copies(true);
        let mut without = Encoder::new(Rate::Hz8000, 11_600);
        for pcm in signal.chunks_exact(80) {
            let (mut a, mut b) = ([0u8; 1_275], [0u8; 1_275]);
            let (used, wanted) = (with.encode(pcm, &mut a), without.encode(pcm, &mut b));
            assert_eq!(a[..used], b[..wanted]);
        }
    }

    #[test]
    fn a_small_packet_is_not_overrun() {
        let signal = voice(8_000, 8_000);
        let mut encoder = Encoder::new(Rate::Hz8000, 64_000);
        for pcm in signal.chunks_exact(160) {
            let mut bytes = [0u8; 40];
            assert!(encoder.encode(pcm, &mut bytes) <= 40);
        }
    }

    /// Every packet the encoder makes, to the bit, in one number: a change
    /// made for speed alone must leave it as it is. Voice at both rates,
    /// in packets of 10, 20 and 60 ms, with copies and pauses unsent, and
    /// noise. A change that means to alter the packets sets it anew.
    /// The analysis calls the platform's `cos` and `acos`: the number is
    /// that of the build image, and another maths library may round one
    /// of them otherwise.
    #[test]
    fn a_change_for_speed_leaves_every_packet_as_it_was() {
        let mut seed = 7u32;
        let noise: Vec<i16> = (0..16_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 16) as i16 >> 3
            })
            .collect();
        let cases = [
            (Rate::Hz8000, 12_000, 20, false, voice(8_000, 24_000)),
            (Rate::Hz16000, 24_000, 20, false, voice(16_000, 48_000)),
            (Rate::Hz8000, 16_000, 10, false, voice(8_000, 24_000)),
            (Rate::Hz16000, 20_000, 60, true, voice(16_000, 48_000)),
            (Rate::Hz16000, 16_000, 20, false, noise),
        ];
        // FNV-1a, 64 bits, over each packet's length and bytes.
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        let mut eat = |byte: u8| {
            digest ^= u64::from(byte);
            digest = digest.wrapping_mul(0x0100_0000_01b3);
        };
        for (rate, bitrate, milliseconds, extras, signal) in cases {
            let mut encoder = Encoder::new(rate, bitrate);
            encoder.send_copies(extras);
            encoder.leave_pauses_unsent(extras);
            for pcm in signal.chunks_exact(milliseconds * rate.hertz() / 1000) {
                let mut bytes = [0u8; 1_275];
                let used = encoder.encode(pcm, &mut bytes);
                for byte in (used as u16)
                    .to_le_bytes()
                    .into_iter()
                    .chain(bytes[..used].iter().copied())
                {
                    eat(byte);
                }
            }
        }
        assert_eq!(digest, 0xad93_57ac_af3d_a26f, "{digest:#018x}");
    }

    #[test]
    fn speech_survives_the_encoder_and_the_decoder() {
        for (rate, bitrate, delay) in [(Rate::Hz8000, 16_000, 5), (Rate::Hz16000, 24_000, 13)] {
            let signal = voice(rate.hertz(), 3 * rate.hertz());
            let (decoded, made) = round_trip(rate, bitrate, &signal);
            let quality = snr(&signal, &decoded, delay);
            println!("{rate:?}: {made:.0} bit/s for {bitrate} asked, {quality:.1} dB");
            assert!(quality > 8.0, "{quality} dB");
            assert!(
                made < 1.5 * bitrate as f32 && made > 0.5 * bitrate as f32,
                "{made} bit/s"
            );
        }
    }
}
