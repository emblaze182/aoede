//! What the decoder gives for a frame that was lost or not sent.
//!
//! - **Concealment** carries the last speech on: its filter, a little
//!   wider; for voiced speech its pitch, slowly falling off; and noise
//!   drawn from the last frame's excitation. Each lost frame is quieter
//!   than the one before.
//! - **Comfort noise** is the background the decoder heard in frames
//!   without voice, smoothed. It is mixed in under a concealed frame, so
//!   that a long gap, such as a sender that stops in a pause, sounds like
//!   the room and not like a dead line.
//! - **The first frame after a gap** is faded in when it is louder than
//!   the concealment was.
//!
//! None of this is fixed by the format. It is the reference decoder's, to
//! the bit: that makes it checkable sample for sample, and it is the
//! concealment the format's authors tuned.

use super::frame::{Indices, VOICED};
use super::math::{inverse_q, mla_w16, mul_w16, mul_w32, round_shift, saturate16};
use super::nlsf::{coefficients, inverse_gain_q30, widen16};
use super::synth::{short_term, whiten, Channel, Control, MAX_HISTORY};
use super::{Band, MAX_FRAME, MAX_ORDER, MAX_SUBFRAMES};

const LTP_TAPS: usize = 5;
/// The noise of a concealed frame is drawn from this many samples of the
/// last excitation.
const NOISE_SPAN: usize = 128;

/// What concealment keeps from the last decoded frame, and between lost
/// frames.
#[derive(Clone)]
pub(crate) struct Concealment {
    /// The rate it was last set up for, in kHz; 0 before any.
    khz: usize,
    lag_q8: i32,
    ltp_q14: [i16; LTP_TAPS],
    coefficients_q12: [i16; MAX_ORDER],
    ltp_scale_q14: i32,
    gains_q16: [i32; 2],
    subframes: usize,
    subframe: usize,
    seed: i32,
    noise_scale_q14: i16,
    /// Whether the frame before was concealed, and how loud it was.
    was_lost: bool,
    energy: i32,
    energy_shift: i32,
}

impl Concealment {
    pub(crate) fn new() -> Self {
        Self {
            khz: 0,
            lag_q8: 0,
            ltp_q14: [0; LTP_TAPS],
            coefficients_q12: [0; MAX_ORDER],
            ltp_scale_q14: 0,
            gains_q16: [1 << 16; 2],
            subframes: 2,
            subframe: 20,
            seed: 0,
            noise_scale_q14: 0,
            was_lost: false,
            energy: 0,
            energy_shift: 0,
        }
    }
}

/// The background noise as the decoder last heard it.
#[derive(Clone)]
pub(crate) struct ComfortNoise {
    khz: usize,
    excitation_q14: [i32; MAX_FRAME],
    nlsf_q15: [i16; MAX_ORDER],
    state_q14: [i32; MAX_ORDER],
    gain_q16: i32,
    seed: i32,
}

impl ComfortNoise {
    pub(crate) fn new() -> Self {
        Self {
            khz: 0,
            excitation_q14: [0; MAX_FRAME],
            nlsf_q15: [0; MAX_ORDER],
            state_q14: [0; MAX_ORDER],
            gain_q16: 0,
            seed: 3_176_576,
        }
    }
}

impl Channel {
    /// After a frame was decoded into `frame`: keeps what concealment
    /// would need, learns the background from a frame without voice, and
    /// fades the frame in if it follows a gap.
    pub(crate) fn decoded(
        &mut self,
        band: &Band,
        subframes: usize,
        indices: &Indices,
        control: &Control,
        frame: &mut [i16],
    ) {
        self.set_up(band, frame.len());
        self.remember(band, subframes, indices, control);
        self.lost = 0;
        self.last_signal = indices.signal;
        self.comfort_noise(band, subframes, Some(control), frame);
        self.join(frame);
        self.last_lag = control.lags[subframes - 1];
    }

    /// A frame that was lost or not sent, made up into `frame`.
    pub(crate) fn lost(&mut self, band: &Band, subframes: usize, frame: &mut [i16]) {
        self.set_up(band, frame.len());
        let lag = self.conceal(band, subframes, frame);
        self.lost += 1;
        let (memory, length) = (20 * band.khz, frame.len());
        self.history.copy_within(length..memory, 0);
        self.history[memory - length..memory].copy_from_slice(frame);
        self.comfort_noise(band, subframes, None, frame);
        self.join(frame);
        self.last_lag = lag;
        // A gain is no longer held to what came before the gap.
        self.last_gain_index = 10;
    }

    /// Starts concealment's state afresh when the rate has changed.
    fn set_up(&mut self, band: &Band, frame: usize) {
        let state = &mut self.concealment;
        if state.khz != band.khz {
            state.khz = band.khz;
            state.lag_q8 = (frame as i32) << 7;
            state.gains_q16 = [1 << 16; 2];
            state.subframe = 20;
            state.subframes = 2;
        }
    }

    /// Keeps from a decoded frame what a lost frame after it would be made
    /// from.
    fn remember(&mut self, band: &Band, subframes: usize, indices: &Indices, control: &Control) {
        let state = &mut self.concealment;
        let subframe = 5 * band.khz;
        if indices.signal == VOICED {
            // The long-term filter of the last subframe that holds a pitch
            // pulse, as one tap of its whole gain.
            let mut gain = 0i32;
            for back in 0..subframes {
                if back * subframe >= control.lags[subframes - 1] {
                    break;
                }
                let at = subframes - 1 - back;
                let sum: i32 = control.ltp_q14[at].iter().map(|&tap| i32::from(tap)).sum();
                if sum > gain {
                    gain = sum;
                    state.lag_q8 = (control.lags[at] as i32) << 8;
                }
            }
            state.ltp_q14 = [0; LTP_TAPS];
            state.ltp_q14[LTP_TAPS / 2] = gain as i16;
            // Kept between 0.7 and 0.95.
            const LEAST_Q14: i32 = 11_469;
            const MOST_Q14: i32 = 15_565;
            let scaled = |shift: u32, bound: i32, taps: &mut [i16; LTP_TAPS]| {
                let scale = ((bound << shift) / gain.max(1)) as i16;
                for tap in taps {
                    *tap = ((i32::from(*tap) * i32::from(scale)) >> shift) as i16;
                }
            };
            if gain < LEAST_Q14 {
                scaled(10, LEAST_Q14, &mut state.ltp_q14);
            } else if gain > MOST_Q14 {
                scaled(14, MOST_Q14, &mut state.ltp_q14);
            }
        } else {
            state.lag_q8 = (18 * band.khz as i32) << 8;
            state.ltp_q14 = [0; LTP_TAPS];
        }
        state.coefficients_q12[..band.order]
            .copy_from_slice(&control.coefficients_q12[1][..band.order]);
        state.ltp_scale_q14 = control.ltp_scale_q14;
        state.gains_q16 = [
            control.gains_q16[subframes - 2],
            control.gains_q16[subframes - 1],
        ];
        state.subframe = subframe;
        state.subframes = subframes;
    }

    /// Makes up a frame from the last one. Returns the lag it ended with.
    fn conceal(&mut self, band: &Band, subframes: usize, frame: &mut [i16]) -> usize {
        let order = band.order;
        let subframe = 5 * band.khz;
        let length = subframes * subframe;
        let memory = 20 * band.khz;
        let state = &mut self.concealment;
        let gains_q10 = [state.gains_q16[0] >> 6, state.gains_q16[1] >> 6];
        if self.first {
            state.coefficients_q12 = [0; MAX_ORDER];
        }

        // The noise comes from the quieter of the last two subframes of
        // the last excitation.
        let mut scaled = [0i16; 2 * MAX_FRAME / MAX_SUBFRAMES];
        for half in 0..2 {
            let from = (half + subframes - 2) * subframe;
            for (value, &sample) in scaled[half * subframe..][..subframe]
                .iter_mut()
                .zip(&self.excitation_q14[from..])
            {
                *value = saturate16(mul_w32(sample, gains_q10[half]) >> 8);
            }
        }
        let (first, first_shift) = energy(&scaled[..subframe]);
        let (second, second_shift) = energy(&scaled[subframe..2 * subframe]);
        let span = state.subframes * state.subframe;
        let noise_from = if (first >> second_shift) < (second >> first_shift) {
            (span - state.subframe).saturating_sub(NOISE_SPAN)
        } else {
            span.saturating_sub(NOISE_SPAN)
        };
        let noise = &self.excitation_q14[noise_from.min(MAX_FRAME - NOISE_SPAN)..][..NOISE_SPAN];

        // How fast the pitch and the noise fall off: slower in the first
        // lost frame than in those after it.
        let later = usize::from(self.lost > 0);
        let pitch_fade_q15 = [32_440, 31_130][later];
        let mut noise_fade_q15 = if self.last_signal == VOICED {
            [31_130, 26_214][later]
        } else {
            [32_440, 29_491][later]
        };
        const WIDER_Q16: i32 = 64_881;
        widen16(&mut state.coefficients_q12[..order], WIDER_Q16);
        let a_q12 = state.coefficients_q12;

        let mut noise_scale_q14 = state.noise_scale_q14;
        if self.lost == 0 {
            noise_scale_q14 = 1 << 14;
            if self.last_signal == VOICED {
                // The more of the signal the pitch explains, the less
                // noise.
                for &tap in &state.ltp_q14 {
                    noise_scale_q14 = noise_scale_q14.wrapping_sub(tap);
                }
                noise_scale_q14 = noise_scale_q14.max(3_277);
                noise_scale_q14 = ((i32::from(noise_scale_q14)
                    * i32::from(state.ltp_scale_q14 as i16))
                    >> 14) as i16;
            } else {
                // Less noise where the filter's gain is high.
                let inverse_q30 = inverse_gain_q30(&state.coefficients_q12[..order]);
                let down_q30 = inverse_q30.clamp((1 << 30) >> 8, (1 << 30) >> 3) << 3;
                noise_fade_q15 = mul_w16(down_q30, noise_fade_q15) >> 14;
            }
        }

        // The past output, whitened by the filter, is what the pitch
        // repeats.
        let mut seed = state.seed;
        let mut lag = (round_shift(state.lag_q8, 8).max(3) as usize).min(memory - order - 3);
        let from = memory - lag - order - LTP_TAPS / 2;
        let mut whitened = [0i16; MAX_HISTORY];
        let mut residual = [0i32; MAX_HISTORY + MAX_FRAME];
        whiten(
            &mut whitened[from..memory],
            &self.history[from..memory],
            &a_q12[..order],
        );
        let inverse_gain_q30 = inverse_q(state.gains_q16[1], 46).min(i32::MAX >> 1);
        for (value, &sample) in residual[from + order..memory]
            .iter_mut()
            .zip(&whitened[from + order..memory])
        {
            *value = mul_w16(inverse_gain_q30, i32::from(sample));
        }

        let mut at = memory;
        for _ in 0..subframes {
            for _ in 0..subframe {
                let centre = at - lag;
                let mut predicted = 2i32;
                for (back, &tap) in state.ltp_q14.iter().enumerate() {
                    predicted = mla_w16(predicted, residual[centre + 2 - back], i32::from(tap));
                }
                seed = seed.wrapping_mul(196_314_165).wrapping_add(907_633_515);
                let pick = ((seed >> 25) & (NOISE_SPAN as i32 - 1)) as usize;
                residual[at] =
                    mla_w16(predicted, noise[pick], i32::from(noise_scale_q14)).wrapping_shl(2);
                at += 1;
            }
            for tap in &mut state.ltp_q14 {
                *tap = ((pitch_fade_q15 * i32::from(*tap)) >> 15) as i16;
            }
            noise_scale_q14 =
                ((i32::from(noise_scale_q14) * i32::from(noise_fade_q15 as i16)) >> 15) as i16;
            // The pitch drifts down a little, as a voice's does when it
            // trails off.
            state.lag_q8 = mla_w16(state.lag_q8, state.lag_q8, 655);
            state.lag_q8 = state.lag_q8.min((18 * band.khz as i32) << 8);
            lag = (round_shift(state.lag_q8, 8).max(3) as usize).min(memory - order - 3);
        }

        // The short-term filter, with the last gain.
        let mut excitation = [0i32; MAX_FRAME];
        excitation[..length].copy_from_slice(&residual[memory..memory + length]);
        let filter = &mut self.lpc_q14[..MAX_ORDER + length];
        if order == MAX_ORDER {
            short_term::<16, 12>(
                filter,
                &a_q12[..order],
                &excitation[..length],
                frame,
                gains_q10[1],
            );
        } else {
            short_term::<10, 6>(
                filter,
                &a_q12[..order],
                &excitation[..length],
                frame,
                gains_q10[1],
            );
        }
        self.lpc_q14.copy_within(length..length + MAX_ORDER, 0);
        state.seed = seed;
        state.noise_scale_q14 = noise_scale_q14;
        lag
    }

    /// Learns the background from a frame without voice; under a
    /// concealed frame, mixes it in.
    fn comfort_noise(
        &mut self,
        band: &Band,
        subframes: usize,
        control: Option<&Control>,
        frame: &mut [i16],
    ) {
        let order = band.order;
        let subframe = 5 * band.khz;
        let noise = &mut self.noise;
        if noise.khz != band.khz {
            // A flat spectrum to start from.
            noise.khz = band.khz;
            let step = 32_767 / (order as i32 + 1);
            for (at, value) in noise.nlsf_q15[..order].iter_mut().enumerate() {
                *value = (step * (at as i32 + 1)) as i16;
            }
            noise.gain_q16 = 0;
            noise.seed = 3_176_576;
        }
        if let (0, 0, Some(control)) = (self.lost, self.last_signal, control) {
            const NLSF_SMOOTH_Q16: i32 = 16_348;
            const GAIN_SMOOTH_Q16: i32 = 4_634;
            const FASTER_ABOVE_Q16: i32 = 46_396;
            for (kept, &new) in noise.nlsf_q15[..order].iter_mut().zip(&self.last_nlsf_q15) {
                let step = mul_w16(i32::from(new) - i32::from(*kept), NLSF_SMOOTH_Q16);
                *kept = kept.wrapping_add(step as i16);
            }
            // The excitation of the loudest subframe goes to the front of
            // the store.
            let gains = &control.gains_q16[..subframes];
            let mut loudest = 0;
            let mut most = 0;
            for (at, &gain) in gains.iter().enumerate() {
                if gain > most {
                    most = gain;
                    loudest = at;
                }
            }
            noise
                .excitation_q14
                .copy_within(..(subframes - 1) * subframe, subframe);
            noise.excitation_q14[..subframe]
                .copy_from_slice(&self.excitation_q14[loudest * subframe..][..subframe]);
            for &gain in gains {
                noise.gain_q16 += mul_w16(gain - noise.gain_q16, GAIN_SMOOTH_Q16);
                // Falls at once to a subframe that is 3 dB quieter.
                if mul_w32(noise.gain_q16, FASTER_ABOVE_Q16) > gain {
                    noise.gain_q16 = gain;
                }
            }
        }

        if self.lost == 0 {
            noise.state_q14[..order].fill(0);
            return;
        }
        // As loud as the background was, less what concealment's own
        // noise already gives.
        let concealed = mul_w32(
            i32::from(self.concealment.noise_scale_q14),
            self.concealment.gains_q16[1],
        );
        let gain_q16 = if concealed >= 1 << 21 || noise.gain_q16 > 1 << 23 {
            let own = (concealed >> 16) * (concealed >> 16);
            let background = (noise.gain_q16 >> 16) * (noise.gain_q16 >> 16);
            root(background.wrapping_sub(own.wrapping_shl(5))).wrapping_shl(16)
        } else {
            let own = mul_w32(concealed, concealed);
            let background = mul_w32(noise.gain_q16, noise.gain_q16);
            root(background.wrapping_sub(own.wrapping_shl(5))).wrapping_shl(8)
        };
        let gain_q10 = gain_q16 >> 6;

        // Noise picked from the stored excitation, through the smoothed
        // filter.
        let length = frame.len();
        let mut mask = 255usize;
        while mask > length {
            mask >>= 1;
        }
        let mut excitation = [0i32; MAX_FRAME];
        for value in &mut excitation[..length] {
            noise.seed = noise
                .seed
                .wrapping_mul(196_314_165)
                .wrapping_add(907_633_515);
            *value = noise.excitation_q14[(noise.seed >> 24) as usize & mask];
        }
        let mut a_q12 = [0i16; MAX_ORDER];
        coefficients(&noise.nlsf_q15[..order], &mut a_q12);
        let mut filter = [0i32; MAX_ORDER + MAX_FRAME];
        filter[..MAX_ORDER].copy_from_slice(&noise.state_q14);
        let mut made = [0i16; MAX_FRAME];
        let filter = &mut filter[..MAX_ORDER + length];
        if order == MAX_ORDER {
            short_term::<16, 12>(
                filter,
                &a_q12[..order],
                &excitation[..length],
                &mut made[..length],
                gain_q10,
            );
        } else {
            short_term::<10, 6>(
                filter,
                &a_q12[..order],
                &excitation[..length],
                &mut made[..length],
                gain_q10,
            );
        }
        for (sample, &noise) in frame.iter_mut().zip(&made) {
            *sample = sample.saturating_add(noise);
        }
        noise
            .state_q14
            .copy_from_slice(&filter[length..length + MAX_ORDER]);
    }

    /// Measures a concealed frame; fades in the first frame after a gap
    /// if it is louder than the concealment was.
    fn join(&mut self, frame: &mut [i16]) {
        let state = &mut self.concealment;
        if self.lost > 0 {
            (state.energy, state.energy_shift) = energy(frame);
            state.was_lost = true;
            return;
        }
        if state.was_lost {
            let (mut new, shift) = energy(frame);
            if shift > state.energy_shift {
                state.energy >>= shift - state.energy_shift;
            } else if shift < state.energy_shift {
                new >>= state.energy_shift - shift;
            }
            if new > state.energy {
                let room = state.energy.leading_zeros() as i32 - 1;
                state.energy = state.energy.wrapping_shl(room as u32);
                new >>= (24 - room).max(0);
                let ratio_q24 = state.energy / new.max(1);
                let mut gain_q16 = root(ratio_q24) << 4;
                // Four times as steep as the frame is long, so that an
                // onset after a pause is not lost.
                let slope_q16 = (((1 << 16) - gain_q16) / i32::from(frame.len() as i16)) << 2;
                for sample in frame.iter_mut() {
                    *sample = mul_w16(gain_q16, i32::from(*sample)) as i16;
                    gain_q16 += slope_q16;
                    if gain_q16 > 1 << 16 {
                        break;
                    }
                }
            }
        }
        state.was_lost = false;
    }
}

/// The sum of squares of `samples`, shifted down so far that it fits in
/// 32 bits with two bits to spare, and the shift.
fn energy(samples: &[i16]) -> (i32, i32) {
    let sum = |shift: u32| -> u32 {
        let mut total = 0u32;
        for pair in samples.chunks(2) {
            let mut squares = (i32::from(pair[0]) * i32::from(pair[0])) as u32;
            if let Some(&second) = pair.get(1) {
                squares = squares.wrapping_add((i32::from(second) * i32::from(second)) as u32);
            }
            total = total.wrapping_add(squares >> shift);
        }
        total
    };
    let length = samples.len() as u32;
    // First with the largest shift there could be, which tells the one
    // that is needed.
    let most = 31 - length.max(1).leading_zeros();
    let rough = length.wrapping_add(sum(most)) as i32;
    let shift = (most as i32 + 3 - rough.leading_zeros() as i32).max(0);
    (sum(shift as u32) as i32, shift)
}

/// About the square root of a number above zero; zero for others.
fn root(value: i32) -> i32 {
    if value <= 0 {
        return 0;
    }
    let zeros = value.leading_zeros();
    let fraction_q7 = (value as u32).rotate_right(24u32.wrapping_sub(zeros)) as i32 & 0x7F;
    let rough = if zeros & 1 == 1 { 32_768 } else { 46_214 } >> (zeros >> 1);
    mla_w16(rough, rough, 213 * fraction_q7)
}
