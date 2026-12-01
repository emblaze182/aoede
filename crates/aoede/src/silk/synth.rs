//! From a frame's indices to sound: the gains, lags and filters the
//! indices stand for (RFC 6716, sections 4.2.7.4 to 4.2.7.6), and the
//! synthesis that runs the excitation through the long-term and the
//! short-term filter (4.2.7.9).

use super::conceal::{ComfortNoise, Concealment};
use super::frame::{Coding, Indices, VOICED};
use super::math::{
    divide_q, exp2_q7, inverse_q, mul_w16, mul_w32, round_shift, saturate16, shift_up_saturating,
};
use super::nlsf::{coefficients, widen16};
use super::tables as t;
use super::{Band, MAX_FRAME, MAX_ORDER, MAX_SUBFRAMES};

/// Taps of the long-term filter.
const LTP_TAPS: usize = 5;
/// The longest history the long-term filter looks back on: 20 ms.
const MAX_HISTORY: usize = MAX_FRAME;
const MAX_SUBFRAME: usize = MAX_FRAME / MAX_SUBFRAMES;

/// What a frame's indices stand for.
pub(crate) struct Control {
    pub(super) gains_q16: [i32; MAX_SUBFRAMES],
    /// For the first and for the second half of the frame.
    pub(super) coefficients_q12: [[i16; MAX_ORDER]; 2],
    pub(super) lags: [usize; MAX_SUBFRAMES],
    pub(super) ltp_q14: [[i16; LTP_TAPS]; MAX_SUBFRAMES],
    pub(super) ltp_scale_q14: i32,
}

/// One channel's state between frames.
#[derive(Clone)]
pub(crate) struct Channel {
    /// The last 20 ms of output, which the long-term filter reads; room
    /// behind it for half a frame more.
    pub(super) history: [i16; MAX_HISTORY + 2 * MAX_SUBFRAME],
    /// The short-term filter's outputs, unscaled: the last 16 of the frame
    /// before, then room for a frame behind them.
    pub(super) lpc_q14: [i32; MAX_ORDER + MAX_FRAME],
    /// The last decoded frame's excitation. Concealment and comfort noise
    /// draw their noise from it.
    pub(super) excitation_q14: [i32; MAX_FRAME],
    /// Working room of a frame, kept here so that it is not cleared for
    /// every frame: the whitened past, and the long-term filter's memory
    /// with the frame's residual behind it.
    pub(super) whitened: [i16; MAX_HISTORY],
    pub(super) residual_q15: [i32; MAX_HISTORY + MAX_FRAME],
    pub(super) last_gain_q16: i32,
    pub(super) last_gain_index: i32,
    pub(super) last_nlsf_q15: [i16; MAX_ORDER],
    /// The first frame after a start or a change of rate has no frame
    /// before it to interpolate from.
    pub(super) first: bool,
    /// Frames lost in a row before this one.
    pub(super) lost: u32,
    /// The last decoded frame's kind of signal, and the last frame's lag.
    pub(super) last_signal: u8,
    pub(super) last_lag: usize,
    pub(super) concealment: Concealment,
    pub(super) noise: ComfortNoise,
}

impl Channel {
    pub(crate) fn new() -> Self {
        Self {
            history: [0; MAX_HISTORY + 2 * MAX_SUBFRAME],
            lpc_q14: [0; MAX_ORDER + MAX_FRAME],
            excitation_q14: [0; MAX_FRAME],
            whitened: [0; MAX_HISTORY],
            residual_q15: [0; MAX_HISTORY + MAX_FRAME],
            last_gain_q16: 65_536,
            last_gain_index: 10,
            last_nlsf_q15: [0; MAX_ORDER],
            first: true,
            lost: 0,
            last_signal: 0,
            last_lag: 100,
            concealment: Concealment::new(),
            noise: ComfortNoise::new(),
        }
    }

    /// Starts afresh at another rate. The gain the filter state is scaled
    /// by is kept, as the state is all zeros.
    pub(crate) fn restart(&mut self) {
        self.history.fill(0);
        self.lpc_q14[..MAX_ORDER].fill(0);
        self.last_gain_index = 10;
        self.first = true;
        self.last_signal = 0;
        self.last_lag = 100;
    }

    /// The gains, filters and lags a frame's indices stand for.
    pub(crate) fn control(
        &mut self,
        band: &Band,
        subframes: usize,
        indices: &mut Indices,
        coding: Coding,
    ) -> Control {
        let mut control = Control {
            gains_q16: [0; MAX_SUBFRAMES],
            coefficients_q12: [[0; MAX_ORDER]; 2],
            lags: [0; MAX_SUBFRAMES],
            ltp_q14: [[0; LTP_TAPS]; MAX_SUBFRAMES],
            ltp_scale_q14: 0,
        };
        let order = band.order;

        // Gains: 64 steps of about 1.4 dB. The first of an independent
        // frame is absolute, though not more than 16 steps below the last;
        // all others are steps, twice as large above a threshold.
        const STEP_Q16: i32 = (65_536 * (((88 - 2) * 128) / 6)) / 63;
        const FLOOR_Q7: i32 = (2 * 128) / 6 + 16 * 128;
        for (at, gain) in control.gains_q16[..subframes].iter_mut().enumerate() {
            let index = i32::from(indices.gains[at]);
            if at == 0 && coding != Coding::Conditional {
                self.last_gain_index = index.max(self.last_gain_index - 16);
            } else {
                let step = index - 4;
                let double_above = 8 + self.last_gain_index;
                self.last_gain_index += if step > double_above {
                    (step << 1) - double_above
                } else {
                    step
                };
            }
            self.last_gain_index = self.last_gain_index.clamp(0, 63);
            *gain = exp2_q7((mul_w16(STEP_Q16, self.last_gain_index) + FLOOR_Q7).min(3967));
        }

        // The short-term filter, and for the first half of the frame one
        // between the last frame's and this one's if the frame says so.
        let nlsf = band.book.frequencies(&indices.nlsf);
        coefficients(&nlsf[..order], &mut control.coefficients_q12[1]);
        if self.first {
            indices.interpolation = 4;
        }
        if indices.interpolation < 4 {
            let weight = i32::from(indices.interpolation);
            let mut between = [0i16; MAX_ORDER];
            for ((mid, &old), &new) in between.iter_mut().zip(&self.last_nlsf_q15).zip(&nlsf) {
                let old = i32::from(old);
                *mid = (old + ((weight * (i32::from(new) - old)) >> 2)) as i16;
            }
            coefficients(&between[..order], &mut control.coefficients_q12[0]);
        } else {
            control.coefficients_q12[0] = control.coefficients_q12[1];
        }
        self.last_nlsf_q15 = nlsf;
        if self.lost > 0 {
            // After a loss the filter's state is a guess; a filter with a
            // little less gain rings less on it.
            const AFTER_LOSS_Q16: i32 = 63_570;
            for coefficients in &mut control.coefficients_q12 {
                widen16(&mut coefficients[..order], AFTER_LOSS_Q16);
            }
        }

        if indices.signal == VOICED {
            // A lag for the frame and a contour of small offsets over its
            // subframes.
            let lowest = 2 * band.khz as i32;
            let highest = 18 * band.khz as i32;
            let lag = lowest + i32::from(indices.lag);
            let contour = usize::from(indices.contour);
            for (at, out) in control.lags[..subframes].iter_mut().enumerate() {
                let offset = match (band.khz == 8, subframes == MAX_SUBFRAMES) {
                    (true, true) => t::PITCH_CONTOURS_NB[at][contour],
                    (true, false) => t::PITCH_CONTOURS_10MS_NB[at][contour],
                    (false, true) => t::PITCH_CONTOURS[at][contour],
                    (false, false) => t::PITCH_CONTOURS_10MS[at][contour],
                };
                *out = (lag + i32::from(offset)).clamp(lowest, highest) as usize;
            }
            let filters: &[[i8; LTP_TAPS]] = match indices.periodicity {
                0 => &t::LTP_FILTER_0_Q7,
                1 => &t::LTP_FILTER_1_Q7,
                _ => &t::LTP_FILTER_2_Q7,
            };
            for (taps, &index) in control.ltp_q14[..subframes].iter_mut().zip(&indices.ltp) {
                for (tap, &value) in taps.iter_mut().zip(&filters[usize::from(index)]) {
                    *tap = i16::from(value) << 7;
                }
            }
            control.ltp_scale_q14 = i32::from(t::LTP_SCALES_Q14[usize::from(indices.ltp_scale)]);
        }
        control
    }

    /// Runs a frame's excitation through its filters into `out`.
    pub(crate) fn synthesize(
        &mut self,
        band: &Band,
        subframes: usize,
        indices: &Indices,
        control: &mut Control,
        pulses: &[i16],
        out: &mut [i16],
    ) {
        let order = band.order;
        let subframe = 5 * band.khz;
        let frame = subframes * subframe;
        let memory = 20 * band.khz;
        let voiced = indices.signal == VOICED;
        let interpolated = indices.interpolation < 4;

        let offset_q14 = i32::from(
            t::QUANTIZATION_OFFSETS_Q10[usize::from(indices.signal >> 1)]
                [usize::from(indices.offset)],
        ) << 4;
        excite(
            &mut self.excitation_q14[..frame],
            pulses,
            offset_q14,
            indices.seed,
        );

        // The long-term filter's memory holds the whitened past, then this
        // frame's residual as it is made.
        let mut residual_at = memory;
        let mut residual = [0i32; MAX_SUBFRAME];

        for k in 0..subframes {
            // The first half of an unvoiced frame after the loss of voiced
            // speech goes on with a little of the pitch that was lost.
            let mut voiced = voiced;
            if self.lost > 0 && self.last_signal == VOICED && !voiced && k < 2 && self.last_lag > 2
            {
                control.ltp_q14[k] = [0, 0, 1 << 12, 0, 0];
                control.lags[k] = self.last_lag;
                voiced = true;
            }
            let a_q12 = &control.coefficients_q12[k >> 1][..order];
            let gain_q16 = control.gains_q16[k];
            let gain_q10 = gain_q16 >> 6;
            let mut inverse_gain_q31 = inverse_q(gain_q16, 47);
            let start = k * subframe;

            // The filter states are kept without the gain, so a change of
            // gain rescales them.
            let rescale_q16 = if gain_q16 == self.last_gain_q16 {
                1 << 16
            } else {
                let scale = divide_q(self.last_gain_q16, gain_q16, 16);
                for state in &mut self.lpc_q14[start..start + MAX_ORDER] {
                    *state = mul_w32(scale, *state);
                }
                scale
            };
            self.last_gain_q16 = gain_q16;

            let excitation = &self.excitation_q14[start..start + subframe];
            let source: &[i32] = if voiced {
                let lag = control.lags[k];
                let reach = lag + LTP_TAPS / 2;
                if k == 0 || (k == 2 && interpolated) {
                    // The past output is whitened anew with this half's
                    // filter, as far back as the lag reaches.
                    let from = memory - reach - order;
                    if k == 2 {
                        self.history[memory..memory + 2 * subframe]
                            .copy_from_slice(&out[..2 * subframe]);
                    }
                    whiten(
                        &mut self.whitened[from..memory],
                        &self.history[from + start..memory + start],
                        a_q12,
                    );
                    if k == 0 {
                        // Less of the past is used after a frame that may
                        // have been lost.
                        inverse_gain_q31 = mul_w16(inverse_gain_q31, control.ltp_scale_q14) << 2;
                    }
                    for (scaled, &sample) in self.residual_q15[residual_at - reach..residual_at]
                        .iter_mut()
                        .zip(&self.whitened[memory - reach..memory])
                    {
                        *scaled = mul_w16(inverse_gain_q31, i32::from(sample));
                    }
                } else if rescale_q16 != 1 << 16 {
                    for scaled in &mut self.residual_q15[residual_at - reach..residual_at] {
                        *scaled = mul_w32(rescale_q16, *scaled);
                    }
                }
                long_term(
                    &mut self.residual_q15[residual_at - reach..residual_at + subframe],
                    &mut residual[..subframe],
                    excitation,
                    &control.ltp_q14[k],
                    lag,
                );
                residual_at += subframe;
                &residual[..subframe]
            } else {
                excitation
            };

            // The short-term filter, and the gain on its output.
            let state = &mut self.lpc_q14[start..start + MAX_ORDER + subframe];
            let out = &mut out[start..start + subframe];
            if order == MAX_ORDER {
                short_term::<16, 12>(state, a_q12, source, out, gain_q10);
            } else {
                short_term::<10, 6>(state, a_q12, source, out, gain_q10);
            }
        }
        self.lpc_q14.copy_within(frame..frame + MAX_ORDER, 0);

        // The newest 20 ms of output are the next frame's history.
        self.history.copy_within(frame..memory, 0);
        self.history[memory - frame..memory].copy_from_slice(&out[..frame]);
        self.first = false;
    }
}

/// The excitation from the pulses: each pulse scaled, moved a little
/// towards zero and offset, and its sign flipped by a generator that the
/// pulses themselves feed.
///
/// The generator's state for a sample is a multiple of its state for the
/// sample before plus that sample's pulse, so sample by sample each would
/// wait for a multiplication of the one before. Written out over a block,
/// the value drawn for sample `j` is the block's first state times a fixed
/// power, plus a term of the block's pulses alone; so the blocks' values
/// are found first, with one multiplication from block to block, and the
/// samples after them, none waiting for another. All of it wraps at 32
/// bits, as the generator does, so the values are the same.
fn excite(out: &mut [i32], pulses: &[i16], offset_q14: i32, seed: u8) {
    const A: u32 = 196_314_165;
    const B: u32 = 907_633_515;
    const BLOCK: usize = 8;
    const POWERS: [u32; BLOCK] = {
        let mut powers = [A; BLOCK];
        let mut at = 1;
        while at < BLOCK {
            powers[at] = powers[at - 1].wrapping_mul(A);
            at += 1;
        }
        powers
    };
    let mut state = u32::from(seed);
    for (drawn, pulses) in out.chunks_exact_mut(BLOCK).zip(pulses.chunks_exact(BLOCK)) {
        let mut fed = B;
        let mut last = 0;
        for at in 0..BLOCK {
            let value = state.wrapping_mul(POWERS[at]).wrapping_add(fed);
            let pulse = i32::from(pulses[at]) as u32;
            drawn[at] = value as i32;
            fed = fed.wrapping_add(pulse).wrapping_mul(A).wrapping_add(B);
            last = value.wrapping_add(pulse);
        }
        state = last;
    }
    // Every SILK frame is whole blocks; this is for any other length.
    let rest = out.len() - out.len() % BLOCK;
    for (drawn, &pulse) in out[rest..]
        .iter_mut()
        .zip(&pulses[rest.min(pulses.len())..])
    {
        state = state.wrapping_mul(A).wrapping_add(B);
        *drawn = state as i32;
        state = state.wrapping_add(i32::from(pulse) as u32);
    }
    for (value, &pulse) in out.iter_mut().zip(pulses) {
        let pulse = i32::from(pulse);
        let sample = (pulse << 14) - pulse.signum() * (80 << 4) + offset_q14;
        *value = if *value < 0 { -sample } else { sample };
    }
}

/// The long-term filter over one subframe: each sample of the residual is
/// its excitation plus a prediction from five samples around one lag back.
/// `memory` is the residual's past, as far back as the filter reaches
/// (`lag + 2`), with room for the subframe behind it, doubled as it is
/// kept; `residual` gets the subframe as the short-term filter takes it.
///
/// The filter reads at least 14 samples behind where it writes, so it is
/// run in pieces that long, in which nothing read is written: that lets
/// the compiler work on several samples at once.
fn long_term(
    memory: &mut [i32],
    residual: &mut [i32],
    excitation: &[i32],
    taps_q14: &[i16; LTP_TAPS],
    lag: usize,
) {
    let reach = lag + LTP_TAPS / 2;
    let piece = lag - LTP_TAPS / 2;
    let taps = taps_q14.map(i64::from);
    let mut done = 0;
    while done < residual.len() {
        let count = (residual.len() - done).min(piece);
        let (past, new) = memory[done..].split_at_mut(reach);
        let outputs = residual[done..done + count]
            .iter_mut()
            .zip(&mut new[..count]);
        let inputs = past.windows(LTP_TAPS).zip(&excitation[done..]);
        for ((value, kept), (window, &excitation)) in outputs.zip(inputs) {
            let mut predicted = 2i32;
            for (&sample, &tap) in window.iter().rev().zip(&taps) {
                predicted = predicted.wrapping_add(((i64::from(sample) * tap) >> 16) as i32);
            }
            *value = excitation.wrapping_add(predicted << 1);
            *kept = *value << 1;
        }
        done += count;
    }
}

/// The short-term filter over one subframe: each sample is its source plus
/// a prediction from the `N` before it, and goes out times the gain.
/// `state` holds the filter's past, unscaled, in its first 16 places and
/// takes the subframe behind them.
///
/// Each sample waits for the one before it, so that path is kept short:
/// one multiplication and one addition.
///
/// - What a sample's prediction takes from all but the newest sample is
///   worked out a step ahead, and from the samples five and more back two
///   steps ahead. Carried from step to step, these sums cannot be merged
///   by the compiler into one long chain behind the newest sample.
/// - The three newest samples stay in registers: read back from `state`
///   they would come late for the steps right after them.
/// - `FAR` is `N` less the four newest samples: the samples whose products
///   are summed two steps ahead. (Summing them in vector lanes was tried
///   and was no faster.)
/// - The two saturations, which no sound stream reaches, are a test the
///   processor predicts, not arithmetic that every sample pays for. Sums
///   are kept in 64 bits, where they cannot wrap, so the test is whether
///   they fit: the prediction in 28 bits, the sample in 32.
#[inline(never)]
pub(super) fn short_term<const N: usize, const FAR: usize>(
    state: &mut [i32],
    a_q12: &[i16],
    source: &[i32],
    out: &mut [i16],
    gain_q10: i32,
) {
    /// Samples kept in registers, the newest of them apart.
    const KEPT: usize = 4;
    let (Some(&a1), Some(&a2), Some(&a3), Some(&a4)) =
        (a_q12.first(), a_q12.get(1), a_q12.get(2), a_q12.get(3))
    else {
        return;
    };
    // Shifted up so that the high half of the product is the product
    // shifted down by 16.
    let newest_tap = i128::from(i64::from(a1) << 48);
    let kept_taps = [i64::from(a2), i64::from(a3), i64::from(a4)];
    // For the samples five and more back, oldest first, as they lie. Their
    // sum is kept in 32 bits and may wrap, as the format's own does.
    let mut taps = [0i32; FAR];
    for (tap, &coefficient) in taps.iter_mut().zip(a_q12[KEPT..].iter().rev()) {
        *tap = i32::from(coefficient);
    }
    let first = MAX_ORDER - N;
    let far = |state: &[i32], step: usize| -> i64 {
        let mut sum = (N >> 1) as i32;
        if let Some(past) = state[first + step..].first_chunk::<FAR>() {
            for (&sample, &tap) in past.iter().zip(&taps) {
                sum = sum.wrapping_add(((i64::from(sample) * i64::from(tap)) >> 16) as i32);
            }
        }
        i64::from(sum)
    };
    let near = |far: i64, kept: [i64; 3]| -> i64 {
        far + ((kept[0] * kept_taps[0]) >> 16)
            + ((kept[1] * kept_taps[1]) >> 16)
            + ((kept[2] * kept_taps[2]) >> 16)
    };

    let mut newest = i64::from(state[MAX_ORDER - 1]);
    let mut kept = [
        i64::from(state[MAX_ORDER - 2]),
        i64::from(state[MAX_ORDER - 3]),
        i64::from(state[MAX_ORDER - 4]),
    ];
    // All of the prediction but the newest sample's share, for this step,
    // and the far samples' part of it for the next.
    let mut partial = near(far(state, 0), kept);
    let mut far_next = far(state, 1);
    for (at, &input) in source.iter().enumerate() {
        let share = ((i128::from(newest) * newest_tap) >> 64) as i64;
        let predicted = partial + share;
        let sum = i64::from(input) + (partial << 4) + (share << 4);
        let sample = if ((predicted + (1 << 27)) as u64) < 1 << 28 && i64::from(sum as i32) == sum {
            sum
        } else {
            i64::from(saturating_prediction(input, predicted as i32))
        };
        // The next steps; nothing here waits for `sample`.
        kept = [newest, kept[0], kept[1]];
        partial = near(far_next, kept);
        far_next = far(state, at + 2);
        newest = sample;
        if let Some(next) = state.get_mut(MAX_ORDER + at) {
            *next = sample as i32;
        }
    }
    for (out, &sample) in out.iter_mut().zip(&state[MAX_ORDER..]) {
        *out = saturate16(round_shift(mul_w32(sample, gain_q10), 8));
    }
}

/// `input` plus sixteen times `predicted`, both steps stopping at the ends
/// of 32 bits: the short-term filter's step when it runs out of range.
#[cold]
#[inline(never)]
fn saturating_prediction(input: i32, predicted: i32) -> i32 {
    input.saturating_add(shift_up_saturating(predicted, 4))
}

/// Takes the short-term prediction out of `input`. The first samples, as
/// many as the filter is long, have no past here and come out as zero.
pub(super) fn whiten(out: &mut [i16], input: &[i16], a_q12: &[i16]) {
    let order = a_q12.len();
    out[..order].fill(0);
    for at in order..input.len() {
        let mut predicted = 0i32;
        for (&sample, &coefficient) in input[at - order..at].iter().rev().zip(a_q12) {
            predicted = predicted.wrapping_add(i32::from(sample) * i32::from(coefficient));
        }
        let value = (i32::from(input[at]) << 12).wrapping_sub(predicted);
        out[at] = saturate16(round_shift(value, 12));
    }
}
