//! The range decoder (RFC 6716 4.1): every symbol of an Opus frame is read
//! through it.
//!
//! A frame's bytes hold two things. From the front, a range-coded stream:
//! symbols whose probabilities are known to both ends, each taking as
//! many bits as its probability asks. From the back, raw bits, for values
//! with no skew to gain from. The two grow toward each other.
//!
//! The decoder keeps a range `rng` and a value `val` below it. A symbol
//! with frequencies `fl..fh` out of `ft` owns the part `fl/ft..fh/ft` of
//! the range; finding which part `val` lies in gives the symbol, and that
//! part becomes the new range. When the range falls to 2^23 or less, a
//! byte is taken in and the range grows by 2^8.
//!
//! Reading past the end gives zeros, as the standard says: a decoder
//! never fails here, it only sets `error` when a value cannot be what an
//! encoder wrote. All arithmetic is on 32 bits and the same on every CPU.

/// Bits taken in at a time.
use core::hint::select_unpredictable;

const SYMBOL_BITS: u32 = 8;
/// The range is renormalised when it is at most this: 2^23.
const BOTTOM: u32 = 1 << 23;
/// One past the largest value: 2^31.
const TOP: u32 = 1 << 31;
/// Bits of a byte that reach the value one byte late: 32 minus 1, modulo 8,
/// plus one.
const EXTRA: u32 = 7;
/// `decode_uint` splits values of more bits than this into a range-coded
/// top and raw bits below.
const UINT_BITS: u32 = 8;

/// The position of the highest set bit, counted from 1; 0 for 0.
fn ilog(value: u32) -> u32 {
    32 - value.leading_zeros()
}

/// A range decoder over one frame's bytes.
#[derive(Clone, Debug)]
pub struct RangeDecoder<'a> {
    bytes: &'a [u8],
    /// Bytes taken from the front.
    front: usize,
    /// Bytes taken from the back, for raw bits.
    back: usize,
    /// Raw bits taken from the back and not yet given out.
    window: u32,
    window_bits: u32,
    /// Bits taken in so far, with the start-up's share: `tell` counts from
    /// it.
    total_bits: u32,
    range: u32,
    value: u32,
    /// What `decode` divided the range by, for `update`.
    scale: u32,
    /// The last byte taken in: its low bit reaches the value with the next.
    carry: u32,
    /// A value was read that no encoder writes.
    error: bool,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        let mut decoder = Self {
            bytes,
            front: 0,
            back: 0,
            window: 0,
            window_bits: 0,
            // 32 + 1 bits are "used" before the first symbol, less the
            // three bytes the start-up takes in.
            total_bits: 33 - ((32 - EXTRA) / SYMBOL_BITS) * SYMBOL_BITS,
            range: 1 << EXTRA,
            value: 0,
            scale: 0,
            carry: 0,
            error: false,
        };
        decoder.carry = decoder.next_byte();
        decoder.value = decoder.range - 1 - (decoder.carry >> (SYMBOL_BITS - EXTRA));
        decoder.normalize();
        decoder
    }

    /// The next byte from the front, or zero past the end.
    #[inline]
    fn next_byte(&mut self) -> u32 {
        match self.bytes.get(self.front) {
            Some(&byte) => {
                self.front += 1;
                u32::from(byte)
            }
            None => 0,
        }
    }

    /// Takes in bytes until the range is above 2^23 again.
    #[inline]
    fn normalize(&mut self) {
        while self.range <= BOTTOM {
            self.total_bits += SYMBOL_BITS;
            self.range <<= SYMBOL_BITS;
            // The low bit of the byte before, then seven of the new one.
            let before = self.carry;
            self.carry = self.next_byte();
            let symbol = ((before << SYMBOL_BITS) | self.carry) >> (SYMBOL_BITS - EXTRA);
            self.value = ((self.value << SYMBOL_BITS) + (0xff & !symbol)) & (TOP - 1);
        }
    }

    /// Where the value lies among `total` equal parts of the range: a
    /// number the symbol's frequencies `low..high` hold. Follow with
    /// `update`. `total` is at most 2^16.
    #[inline]
    pub fn decode(&mut self, total: u32) -> u32 {
        self.scale = self.range / total;
        let part = self.value / self.scale;
        total - (part + 1).min(total)
    }

    /// `decode` for a total of 2^`bits`.
    #[inline]
    pub fn decode_bin(&mut self, bits: u32) -> u32 {
        self.scale = self.range >> bits;
        let part = self.value / self.scale;
        (1 << bits) - (part + 1).min(1 << bits)
    }

    /// Takes the symbol with frequencies `low..high` of `total`, after
    /// `decode` found it.
    #[inline]
    pub fn update(&mut self, low: u32, high: u32, total: u32) {
        let above = self.scale.wrapping_mul(total - high);
        self.value = self.value.wrapping_sub(above);
        self.range = if low > 0 {
            self.scale.wrapping_mul(high - low)
        } else {
            self.range.wrapping_sub(above)
        };
        self.normalize();
    }

    /// One bit that is set with probability 2^-`logp`.
    #[inline]
    pub fn decode_bit_logp(&mut self, logp: u32) -> bool {
        let split = self.range >> logp;
        let set = self.value < split;
        if set {
            self.range = split;
        } else {
            self.value -= split;
            self.range -= split;
        }
        self.normalize();
        set
    }

    /// A symbol by its table: `icdf[k]` is how much of 2^`bits` lies above
    /// symbol `k`, so the table falls and ends in zero. Every probability
    /// table of Opus has this form.
    #[inline]
    pub fn decode_icdf(&mut self, icdf: &[u8], bits: u32) -> usize {
        let unit = self.range >> bits;
        let mut high = self.range;
        let mut symbol = 0;
        loop {
            // A table that does not end in zero would run off its end;
            // the last entry is then taken, as for a zero.
            let entry = icdf.get(symbol).copied().unwrap_or(0);
            let low = unit.wrapping_mul(u32::from(entry));
            if self.value >= low || symbol + 1 >= icdf.len() {
                self.value = self.value.wrapping_sub(low);
                self.range = high.wrapping_sub(low);
                break;
            }
            high = low;
            symbol += 1;
        }
        self.normalize();
        symbol
    }

    /// A symbol of two by the first entry of its table, `[first, 0]`: 1
    /// with a chance of `first` in 2^`bits`, else 0. The same as
    /// `decode_icdf`, without a branch on the symbol: for a symbol near
    /// even odds, such as a sign, the processor cannot guess it.
    #[inline]
    pub fn decode_icdf_pair(&mut self, first: u8, bits: u32) -> usize {
        let low = (self.range >> bits).wrapping_mul(u32::from(first));
        let one = self.value < low;
        self.value = self.value.wrapping_sub(select_unpredictable(one, 0, low));
        self.range = select_unpredictable(one, low, self.range.wrapping_sub(low));
        self.normalize();
        usize::from(one)
    }

    /// A symbol of up to four by the first three entries of its table,
    /// with zero for the entries a shorter table does not have. The same
    /// as `decode_icdf`, without a branch on the symbol. With all three
    /// zero nothing is read, as from a table of one symbol.
    #[inline]
    pub fn decode_icdf_short(&mut self, entries: [u8; 3], bits: u32) -> usize {
        let unit = self.range >> bits;
        let lows = entries.map(|entry| unit.wrapping_mul(u32::from(entry)));
        // The table falls, so the tests are true up to the symbol.
        let below = lows.map(|low| self.value < low);
        let mut low = lows[0];
        let mut high = self.range;
        for at in 0..3 {
            let next = if at == 2 { 0 } else { lows[at + 1] };
            low = select_unpredictable(below[at], next, low);
            high = select_unpredictable(below[at], lows[at], high);
        }
        self.value = self.value.wrapping_sub(low);
        self.range = high.wrapping_sub(low);
        self.normalize();
        usize::from(below[0]) + usize::from(below[1]) + usize::from(below[2])
    }

    /// A number below `total`, all equally likely. `total` is at least 2.
    /// Its top eight bits go through the range coder and the rest as raw
    /// bits.
    pub fn decode_uint(&mut self, total: u32) -> u32 {
        let last = total.wrapping_sub(1);
        let bits = ilog(last);
        if bits > UINT_BITS {
            let low_bits = bits - UINT_BITS;
            let top = (last >> low_bits) + 1;
            let symbol = self.decode(top);
            self.update(symbol, symbol + 1, top);
            let value = (symbol << low_bits) | self.decode_bits(low_bits);
            if value <= last {
                value
            } else {
                self.error = true;
                last
            }
        } else {
            let symbol = self.decode(total);
            self.update(symbol, symbol + 1, total);
            symbol
        }
    }

    /// `count` raw bits from the back of the frame, at most 25.
    pub fn decode_bits(&mut self, count: u32) -> u32 {
        if self.window_bits < count {
            while self.window_bits <= 32 - SYMBOL_BITS {
                let byte = if self.back < self.bytes.len() {
                    self.back += 1;
                    u32::from(self.bytes[self.bytes.len() - self.back])
                } else {
                    0
                };
                self.window |= byte << self.window_bits;
                self.window_bits += SYMBOL_BITS;
            }
        }
        let value = self.window & ((1u32 << count) - 1);
        self.window >>= count;
        self.window_bits -= count;
        self.total_bits += count;
        value
    }

    /// Bits used so far, rounded up: what an encoder would have needed for
    /// the symbols read. One at the start.
    pub fn tell(&self) -> u32 {
        self.total_bits - ilog(self.range)
    }

    /// Bits used so far in eighths of a bit, rounded up.
    pub fn tell_frac(&self) -> u32 {
        let mut log = ilog(self.range);
        let mut range = self.range >> (log - 16);
        // Three more bits of the logarithm, one squaring each.
        for _ in 0..3 {
            range = (range * range) >> 15;
            let bit = range >> 16;
            log = (log << 1) | bit;
            range >>= bit;
        }
        (self.total_bits << 3) - log
    }

    /// The range now. After a frame's last symbol it equals the encoder's:
    /// the check that the frame was read as it was written.
    pub fn range(&self) -> u32 {
        self.range
    }

    /// Whether a value was read that no encoder writes.
    pub fn error(&self) -> bool {
        self.error
    }

    /// Takes `count` bytes off the frame's end, before any raw bits were
    /// read from it: they belong to something else.
    pub fn shorten(&mut self, count: usize) {
        let kept = self.bytes.len().saturating_sub(count);
        self.bytes = &self.bytes[..kept];
        self.front = self.front.min(kept);
    }

    /// Counts every bit of the frame as used, for a frame that says it
    /// holds nothing more.
    pub fn use_all(&mut self) {
        let all = 8 * self.bytes.len() as u32;
        self.total_bits += all.saturating_sub(self.tell());
    }

    /// The frame's length in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}
