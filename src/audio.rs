//! Minimal WAV decoding plus a windowed-sinc resampler to 16 kHz.
//!
//! ContentVec's training pipeline reads audio with `soundfile` (which scales
//! integer PCM by `2 ** (bits - 1)`) and does *no* utterance normalisation
//! (`normalize: false`), so decoding here just reproduces that: mono
//! down-mixed float samples in `[-1, 1]`.

use std::path::Path;

use crate::error::{Error, Result};

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Decoded mono audio.
#[derive(Debug, Clone)]
pub struct Audio {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

impl Audio {
    /// Reads a RIFF/WAVE file, down-mixes to mono.
    pub fn from_wav(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes)
            .map_err(|e| Error::Audio(format!("{}: {e}", path.display())))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut parser = WavParser::new(bytes)?;
        let raw = parser.data()?;
        let (channels, bits, format, rate) = parser.format;

        let interleaved = decode(raw, format, bits)?;
        let samples = downmix(&interleaved, channels);

        Ok(Self {
            samples,
            sample_rate: rate,
        })
    }

    /// Converts to 16 kHz mono if needed.
    pub fn to_sample_rate(mut self, target: u32) -> Self {
        if self.sample_rate != target && self.sample_rate > 0 {
            self.samples = resample(&self.samples, self.sample_rate, target);
            self.sample_rate = target;
        }
        self
    }
}

struct WavParser<'a> {
    bytes: &'a [u8],
    /// `(channels, bits_per_sample, format_tag, sample_rate)`
    format: (u16, u16, u16, u32),
    data_range: Option<(usize, usize)>,
}

impl<'a> WavParser<'a> {
    fn new(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
            return Err(Error::Audio("not a RIFF/WAVE file".into()));
        }
        Ok(Self {
            bytes,
            format: (0, 0, 0, 0),
            data_range: None,
        })
    }

    fn data(&mut self) -> Result<&'a [u8]> {
        let mut pos = 12usize;
        while pos + 8 <= self.bytes.len() {
            let id = &self.bytes[pos..pos + 4];
            let size = u32::from_le_bytes([
                self.bytes[pos + 4],
                self.bytes[pos + 5],
                self.bytes[pos + 6],
                self.bytes[pos + 7],
            ]) as usize;
            let body_start = pos + 8;
            let body_end = body_start.saturating_add(size).min(self.bytes.len());

            match id {
                b"fmt " => self.parse_fmt(body_start, body_end)?,
                b"data" => self.data_range = Some((body_start, body_end)),
                _ => {}
            }

            if self.data_range.is_some() && self.format.0 > 0 {
                break;
            }
            // Chunks are word aligned.
            pos = body_start + size + (size & 1);
        }

        if self.format.0 == 0 {
            return Err(Error::Audio("missing fmt chunk".into()));
        }
        let (start, end) = self
            .data_range
            .ok_or_else(|| Error::Audio("missing data chunk".into()))?;
        Ok(&self.bytes[start..end])
    }

    fn parse_fmt(&mut self, start: usize, end: usize) -> Result<()> {
        let body = &self.bytes[start..end];
        if body.len() < 16 {
            return Err(Error::Audio("fmt chunk shorter than 16 bytes".into()));
        }
        let mut format = u16::from_le_bytes([body[0], body[1]]);
        let channels = u16::from_le_bytes([body[2], body[3]]);
        let sample_rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
        let bits = u16::from_le_bytes([body[14], body[15]]);

        if format == WAVE_FORMAT_EXTENSIBLE {
            // cbSize (2) + valid bits (2) + channel mask (4) + SubFormat GUID;
            // the first two GUID bytes are the real format tag.
            if body.len() < 26 {
                return Err(Error::Audio("truncated WAVE_FORMAT_EXTENSIBLE fmt".into()));
            }
            format = u16::from_le_bytes([body[24], body[25]]);
        }

        if format != WAVE_FORMAT_PCM && format != WAVE_FORMAT_IEEE_FLOAT {
            return Err(Error::Audio(format!(
                "unsupported WAV format tag 0x{format:04x}"
            )));
        }

        self.format = (channels, bits, format, sample_rate);
        Ok(())
    }
}

fn decode(raw: &[u8], format: u16, bits: u16) -> Result<Vec<f32>> {
    if format == WAVE_FORMAT_IEEE_FLOAT {
        return match bits {
            32 => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()),
            64 => Ok(raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as f32)
                .collect()),
            other => Err(Error::Audio(format!(
                "{other}-bit floating point WAV is not supported"
            ))),
        };
    }

    match bits {
        8 => Ok(raw.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect()),
        16 => Ok(raw
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
            .collect()),
        24 => Ok(raw
            .chunks_exact(3)
            .map(|c| {
                let v = i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8;
                v as f32 / 8_388_608.0
            })
            .collect()),
        32 => Ok(raw
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0)
            .collect()),
        other => Err(Error::Audio(format!(
            "{other}-bit integer PCM WAV is not supported"
        ))),
    }
}

fn downmix(interleaved: &[f32], channels: u16) -> Vec<f32> {
    if channels <= 1 {
        return interleaved.to_vec();
    }
    let ch = channels as usize;
    interleaved
        .chunks_exact(ch)
        .map(|frame| frame.iter().sum::<f32>() / ch as f32)
        .collect()
}

fn kaiser(u: f64) -> f64 {
    // beta = 8.6 gives roughly 90 dB stop-band attenuation.
    const BETA: f64 = 8.6;
    let arg = BETA * (1.0 - u * u).max(0.0).sqrt();
    bessel_i0(arg) / bessel_i0(BETA)
}

fn bessel_i0(x: f64) -> f64 {
    let half_sq = (x * x) / 4.0;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=50 {
        term *= half_sq / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-18 {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let pi_x = std::f64::consts::PI * x;
        pi_x.sin() / pi_x
    }
}

/// Windowed-sinc resampling. When downsampling the low-pass cutoff moves with
/// the ratio so the anti-alias filter stays in place.
pub fn resample(input: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || input.is_empty() || from == 0 || to == 0 {
        return input.to_vec();
    }

    let ratio = to as f64 / from as f64;
    let out_len = ((input.len() as f64) * ratio).round() as usize;
    let cutoff = 0.5 * ratio.min(1.0); // cycles per input sample
    const HALF: i64 = 32;

    let mut out = vec![0.0f32; out_len];
    for (i, slot) in out.iter_mut().enumerate() {
        let center = i as f64 / ratio;
        let lo = (center - HALF as f64).ceil() as i64;
        let hi = (center + HALF as f64).floor() as i64;

        let mut acc = 0.0;
        let mut weight_sum = 0.0;
        for j in lo..=hi {
            if j < 0 || j as usize >= input.len() {
                continue;
            }
            let delta = j as f64 - center;
            let u = delta / HALF as f64;
            if u.abs() >= 1.0 {
                continue;
            }
            let weight = 2.0 * cutoff * sinc(2.0 * cutoff * delta) * kaiser(u);
            acc += input[j as usize] as f64 * weight;
            weight_sum += weight;
        }

        *slot = if weight_sum.abs() > 1e-12 {
            (acc / weight_sum) as f32
        } else {
            0.0
        };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal RIFF/WAVE writer used to exercise the parser.
    fn build_wav(body: &[u8], channels: u16, bits: u16, format: u16, rate: u32) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + body.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&format.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * channels as u32 * bits as u32 / 8).to_le_bytes());
        out.extend_from_slice(&(channels * bits / 8).to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn decodes_16_bit_pcm_like_soundfile() {
        let mut body = Vec::new();
        for sample in [0i16, 16384, -32768, 32767] {
            body.extend_from_slice(&sample.to_le_bytes());
        }
        let audio = Audio::from_bytes(&build_wav(&body, 1, 16, 0x0001, 44100)).unwrap();
        assert_eq!(audio.sample_rate, 44100);
        assert_eq!(audio.samples.len(), 4);
        assert!((audio.samples[1] - 0.5).abs() < 1e-6);
        assert!((audio.samples[2] - (-1.0)).abs() < 1e-6);
        assert!((audio.samples[3] - 32767.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_ieee_float() {
        let mut body = Vec::new();
        for sample in [0.25f32, -0.5, 1.0] {
            body.extend_from_slice(&sample.to_le_bytes());
        }
        let audio = Audio::from_bytes(&build_wav(&body, 1, 32, 0x0003, 16000)).unwrap();
        assert_eq!(audio.samples, vec![0.25, -0.5, 1.0]);
    }

    #[test]
    fn down_mixes_channels_by_averaging() {
        let mut body = Vec::new();
        for (l, r) in [(1000i16, 3000i16), (-2000, 2000)] {
            body.extend_from_slice(&l.to_le_bytes());
            body.extend_from_slice(&r.to_le_bytes());
        }
        let audio = Audio::from_bytes(&build_wav(&body, 2, 16, 0x0001, 16000)).unwrap();
        assert_eq!(audio.samples.len(), 2);
        assert!((audio.samples[0] - 2000.0 / 32768.0).abs() < 1e-6);
        assert!(audio.samples[1].abs() < 1e-6);
    }

    #[test]
    fn rejects_non_wav_input() {
        assert!(Audio::from_bytes(b"not a wave file at all, honest").is_err());
    }

    #[test]
    fn resampler_keeps_dc_gain_and_sample_ratio() {
        let input = vec![1.0f32; 4800];
        let output = resample(&input, 48000, 16000);
        assert_eq!(output.len(), 1600);
        let worst = output.iter().map(|v| (v - 1.0).abs()).fold(0.0, f32::max);
        assert!(worst < 1e-3, "DC deviation {worst}");

        // Upsampling keeps the ratio as well.
        assert_eq!(resample(&input, 16000, 44100).len(), 4800 * 44100 / 16000);

        // Equal rates are a no-op.
        assert_eq!(resample(&input, 16000, 16000), input);
    }
}
