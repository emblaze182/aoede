//! The range encoder (RFC 6716, section 5.1): the counterpart of
//! `RangeDecoder`, which every part of an Opus encoder writes through.
//!
//! Symbols narrow a range of 32-bit values; bytes leave from its top as
//! they settle. A byte that may yet take a carry from below is held back,
//! with a count of the 0xFF bytes behind it. Raw bits are written from the
//! end of the buffer towards the front.

const SYMBOL_BITS: u32 = 8;
const SYMBOL_MAX: u32 = 255;
const TOP: u32 = 1 << 31;
const BOTTOM: u32 = TOP >> SYMBOL_BITS;
const SHIFT: u32 = 23;
const UINT_BITS: u32 = 8;

/// The position of the highest set bit, counted from 1; 0 for 0.
fn ilog(value: u32) -> u32 {
    32 - value.leading_zeros()
}

/// A range encoder into a buffer of the frame's size.
pub struct RangeEncoder<'a> {
    bytes: &'a mut [u8],
    /// Bytes written at the front, and at the back.
    front: usize,
    back: usize,
    /// Raw bits not yet written at the back.
    window: u32,
    window_bits: u32,
    total_bits: u32,
    range: u32,
    low: u32,
    /// The byte held back, if there is one, and the 0xFF bytes behind it.
    held: Option<u32>,
    carried: u32,
    /// The buffer was too small for what was written.
    error: bool,
}

impl<'a> RangeEncoder<'a> {
    pub fn new(bytes: &'a mut [u8]) -> Self {
        Self {
            bytes,
            front: 0,
            back: 0,
            window: 0,
            window_bits: 0,
            total_bits: 33,
            range: TOP,
            low: 0,
            held: None,
            carried: 0,
            error: false,
        }
    }

    fn write_front(&mut self, value: u32) {
        if self.front + self.back >= self.bytes.len() {
            self.error = true;
            return;
        }
        self.bytes[self.front] = value as u8;
        self.front += 1;
    }

    fn write_back(&mut self, value: u32) {
        if self.front + self.back >= self.bytes.len() {
            self.error = true;
            return;
        }
        self.back += 1;
        let at = self.bytes.len() - self.back;
        self.bytes[at] = value as u8;
    }

    /// A settled symbol of nine bits: eight and a carry into what is held.
    fn carry_out(&mut self, symbol: u32) {
        if symbol == SYMBOL_MAX {
            self.carried += 1;
            return;
        }
        let carry = symbol >> SYMBOL_BITS;
        if let Some(held) = self.held {
            self.write_front(held + carry);
        }
        let filler = (SYMBOL_MAX + carry) & SYMBOL_MAX;
        for _ in 0..self.carried {
            self.write_front(filler);
        }
        self.carried = 0;
        self.held = Some(symbol & SYMBOL_MAX);
    }

    fn normalize(&mut self) {
        while self.range <= BOTTOM {
            self.carry_out(self.low >> SHIFT);
            self.low = (self.low << SYMBOL_BITS) & (TOP - 1);
            self.range <<= SYMBOL_BITS;
            self.total_bits += SYMBOL_BITS;
        }
    }

    /// The symbol with frequencies `low..high` of `total`.
    pub fn encode(&mut self, low: u32, high: u32, total: u32) {
        let unit = self.range / total;
        if low > 0 {
            self.low = self
                .low
                .wrapping_add(self.range - unit.wrapping_mul(total - low));
            self.range = unit.wrapping_mul(high - low);
        } else {
            self.range -= unit.wrapping_mul(total - high);
        }
        self.normalize();
    }

    /// One bit that is set with probability 2^-`logp`.
    pub fn encode_bit_logp(&mut self, bit: bool, logp: u32) {
        let split = self.range >> logp;
        let rest = self.range - split;
        if bit {
            self.low = self.low.wrapping_add(rest);
            self.range = split;
        } else {
            self.range = rest;
        }
        self.normalize();
    }

    /// A symbol by its table, as `RangeDecoder::decode_icdf` reads it.
    pub fn encode_icdf(&mut self, symbol: usize, icdf: &[u8], bits: u32) {
        let unit = self.range >> bits;
        let below = u32::from(icdf[symbol]);
        if symbol > 0 {
            let above = u32::from(icdf[symbol - 1]);
            self.low = self.low.wrapping_add(self.range - unit.wrapping_mul(above));
            self.range = unit.wrapping_mul(above - below);
        } else {
            self.range -= unit.wrapping_mul(below);
        }
        self.normalize();
    }

    /// A number below `total`, all equally likely. `total` is at least 2.
    pub fn encode_uint(&mut self, value: u32, total: u32) {
        let most = total - 1;
        let bits = ilog(most);
        if bits > UINT_BITS {
            let raw = bits - UINT_BITS;
            let top = value >> raw;
            self.encode(top, top + 1, (most >> raw) + 1);
            self.encode_bits(value & ((1 << raw) - 1), raw);
        } else {
            self.encode(value, value + 1, most + 1);
        }
    }

    /// `count` raw bits, at most 25.
    pub fn encode_bits(&mut self, value: u32, count: u32) {
        if self.window_bits + count >= 32 {
            while self.window_bits >= SYMBOL_BITS {
                self.write_back(self.window & SYMBOL_MAX);
                self.window >>= SYMBOL_BITS;
                self.window_bits -= SYMBOL_BITS;
            }
        }
        self.window |= value << self.window_bits;
        self.window_bits += count;
        self.total_bits += count;
    }

    /// Bits used so far, rounded up.
    pub fn tell(&self) -> u32 {
        self.total_bits - ilog(self.range)
    }

    /// Bits used so far in eighths of a bit, rounded up.
    pub fn tell_frac(&self) -> u32 {
        let mut log = ilog(self.range);
        let mut range = self.range >> (log - 16);
        for _ in 0..3 {
            range = (range * range) >> 15;
            let bit = range >> 16;
            log = (log << 1) | bit;
            range >>= bit;
        }
        (self.total_bits << 3) - log
    }

    /// The range now; after `finish`, what a decoder ends with.
    pub fn range(&self) -> u32 {
        self.range
    }

    /// Whether the buffer was too small.
    pub fn error(&self) -> bool {
        self.error
    }

    /// Writes out what is still held: the fewest bits that let a decoder
    /// read every symbol whatever follows, then the raw bits. The buffer
    /// between the two ends is zeroed.
    pub fn finish(&mut self) {
        let mut bits = 32 - ilog(self.range) as i32;
        let mut mask = (TOP - 1) >> bits;
        let mut end = self.low.wrapping_add(mask) & !mask;
        if (end | mask) >= self.low.wrapping_add(self.range) {
            bits += 1;
            mask >>= 1;
            end = self.low.wrapping_add(mask) & !mask;
        }
        while bits > 0 {
            self.carry_out(end >> SHIFT);
            end = (end << SYMBOL_BITS) & (TOP - 1);
            bits -= SYMBOL_BITS as i32;
        }
        if self.held.is_some() || self.carried > 0 {
            self.carry_out(0);
        }
        while self.window_bits >= SYMBOL_BITS {
            self.write_back(self.window & SYMBOL_MAX);
            self.window >>= SYMBOL_BITS;
            self.window_bits -= SYMBOL_BITS;
        }
        if self.error {
            return;
        }
        let len = self.bytes.len();
        self.bytes[self.front..len - self.back].fill(0);
        if self.window_bits > 0 {
            if self.back >= len {
                self.error = true;
                return;
            }
            // The last raw bits share a byte with the range coder's last
            // bits when the buffer is full; its own bits come first.
            let spare = (-bits) as u32;
            if self.front + self.back >= len && spare < self.window_bits {
                self.window &= (1 << spare) - 1;
                self.error = true;
            }
            self.bytes[len - self.back - 1] |= self.window as u8;
        }
    }
}
