pub mod bandwidth;
pub mod ogg_opus;
pub mod peaks;
pub mod stretch;
pub mod vad;
pub mod wav;
pub mod wsola;

/// Exact `i16 -> f32` PCM normalization factor matching `audio::wav::read_mono_f32`
/// (`hound` integer path), `WavStreamReader`, and `ffmpeg::decode_s16le_stream`:
/// `1.0 / 32768.0` (`2^-15`).
pub const S16_TO_F32_SCALE: f32 = 1.0 / 32_768.0;

/// Convert a single signed 16-bit PCM sample to normalized `f32` using the exact
/// `s as f32 * (1.0 / 32768.0)` multiplication previously applied upfront in
/// `decode_s16le_stream` (bit-identical for every `i16` value).
#[inline(always)]
pub fn i16_to_f32(s: i16) -> f32 {
    s as f32 * S16_TO_F32_SCALE
}

/// Zero-cost abstraction over mono anchor PCM sample storage (`i16` in production
/// `AnchorPcm` buffers to halve RAM and memory bandwidth; `f32` in synthetic unit
/// tests to preserve exact test waveforms without artificial quantization).
pub trait AnchorSample: Copy + Send + Sync {
    fn to_f32(self) -> f32;
}

impl AnchorSample for i16 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        i16_to_f32(self)
    }
}

impl AnchorSample for f32 {
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self
    }
}
