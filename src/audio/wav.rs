//! WAV files: in, to the 16 kHz mono samples that `Trit::transcribe`
//! takes (a file at another rate is resampled); out, from the samples that
//! `Voice::speak` gives.

use std::path::Path;

/// The format codes (WAVE_FORMAT_*) of a `fmt ` chunk.
const PCM: u16 = 1;
const IEEE_FLOAT: u16 = 3;
/// The real format code is in the SubFormat field.
const EXTENSIBLE: u16 = 0xFFFE;

/// A WAV file as 16 kHz mono samples: 16, 24, or 32-bit PCM or 32-bit
/// float, with its channels mixed to one. A file at another rate is
/// resampled (`resample`).
pub fn read_wav(path: &Path) -> Result<Vec<f32>, String> {
    let file = path.display();
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {file}: {e}"))?;
    let (mono, rate) = decode(&bytes).map_err(|e| match e {
        Unreadable::NotWav => format!("{file} is not a WAV file"),
        Unreadable::Format { code, bits } => format!(
            "{file} is {bits}-bit format {code}; Trit reads 16, 24, or 32-bit PCM and 32-bit float. Convert it: ffmpeg -i \"{file}\" -ar 16000 -ac 1 -c:a pcm_s16le out.wav"
        ),
    })?;
    if rate == crate::SAMPLE_RATE {
        return Ok(mono);
    }
    // Free the file before the resampled copy needs memory too.
    drop(bytes);
    super::resample::resample(&mono, rate).map_err(|e| {
        format!("{file}: {e}. Convert it: ffmpeg -i \"{file}\" -ar 16000 -ac 1 out.wav")
    })
}

/// Why `decode` gives no samples.
#[derive(Debug, PartialEq)]
enum Unreadable {
    NotWav,
    Format { code: u16, bits: u16 },
}

/// The samples of a WAV file, its channels mixed to one, and their rate.
fn decode(bytes: &[u8]) -> Result<(Vec<f32>, u32), Unreadable> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Unreadable::NotWav);
    }
    let mut format = None;
    let mut data = None;
    let mut offset = 12usize;
    while offset.checked_add(8).is_some_and(|end| end <= bytes.len()) {
        let id = &bytes[offset..offset + 4];
        let size = le_u32(bytes, offset + 4) as usize;
        let body = offset + 8;
        // A writer that streams sets the data size too large; read what is there.
        let end = body.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end - body >= 16 {
            let field = |at: usize| u16::from_le_bytes([bytes[body + at], bytes[body + at + 1]]);
            let rate = le_u32(bytes, body + 4);
            // The format code is the start of the SubFormat field.
            let code = match field(0) {
                EXTENSIBLE if end - body >= 26 => field(24),
                code => code,
            };
            format = Some((code, field(2), rate, field(14)));
        } else if id == b"data" {
            data = Some(&bytes[body..end]);
        }
        offset = body.saturating_add(size).saturating_add(size % 2);
    }
    let (code, channels, rate, bits) = format.ok_or(Unreadable::NotWav)?;
    let data = data.ok_or(Unreadable::NotWav)?;
    let pcm16 = |b: &[u8]| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32768.0;
    let sample: fn(&[u8]) -> f32 = match (code, bits) {
        (PCM, 16) => pcm16,
        (PCM, 24) => |b| i32::from_le_bytes([0, b[0], b[1], b[2]]) as f32 / 2_147_483_648.0,
        (PCM, 32) => |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
        (IEEE_FLOAT, 32) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        _ => return Err(Unreadable::Format { code, bits }),
    };
    let width = usize::from(bits / 8);
    if channels == 0 {
        return Err(Unreadable::NotWav);
    }
    let channels = usize::from(channels);
    let frame_bytes = width.checked_mul(channels).ok_or(Unreadable::NotWav)?;
    // Fixed frame widths let the compiler vectorize the common PCM16 cases.
    let mono: Vec<f32> = match (code, bits, channels) {
        (PCM, 16, 1) => data.as_chunks::<2>().0.iter().map(|b| pcm16(b)).collect(),
        (PCM, 16, 2) => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|frame| (pcm16(frame) + pcm16(&frame[2..])) * 0.5)
            .collect(),
        _ => data
            .chunks_exact(frame_bytes)
            .map(|frame| frame.chunks_exact(width).map(sample).sum::<f32>() / channels as f32)
            .collect(),
    };
    Ok((mono, rate))
}

pub fn write_wav(path: &Path, samples: &[f32], rate: u32) -> Result<(), String> {
    if rate == 0 {
        return Err("sample rate cannot be 0".into());
    }
    let byte_rate = rate
        .checked_mul(2)
        .ok_or("sample rate is too large for WAV")?;
    let data = samples
        .len()
        .checked_mul(2)
        .and_then(|n| u32::try_from(n).ok())
        .filter(|bytes| *bytes <= u32::MAX - 36)
        .ok_or("the audio is too long for one WAV file")?;
    let mut bytes = Vec::with_capacity(44 + data as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
    bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
    bytes.extend_from_slice(&rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes()); // bytes per second
    bytes.extend_from_slice(&2u16.to_le_bytes()); // bytes per frame
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    for sample in samples {
        let value = (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    std::fs::write(path, bytes).map_err(|e| format!("cannot write {}: {e}", path.display()))
}

/// The caller has checked that four bytes are there.
fn le_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 16 kHz file with one `fmt ` and one `data` chunk.
    fn wav_file(code: u16, channels: u16, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut bytes = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        bytes.extend(16u32.to_le_bytes());
        bytes.extend(code.to_le_bytes());
        bytes.extend(channels.to_le_bytes());
        bytes.extend(16_000u32.to_le_bytes());
        bytes.extend([0; 6]); // bytes per second and per frame, which the reader skips
        bytes.extend(bits.to_le_bytes());
        bytes.extend(b"data");
        bytes.extend((data.len() as u32).to_le_bytes());
        bytes.extend(data);
        bytes
    }

    fn pcm16_file(channels: u16, samples: &[i16]) -> Vec<u8> {
        let data: Vec<u8> = samples.iter().flat_map(|x| x.to_le_bytes()).collect();
        wav_file(PCM, channels, 16, &data)
    }

    fn at_rate(rate: u32, mut file: Vec<u8>) -> Vec<u8> {
        file[24..28].copy_from_slice(&rate.to_le_bytes());
        file
    }

    #[test]
    fn decode_16_bit_mono() {
        assert_eq!(
            decode(&pcm16_file(1, &[i16::MIN, i16::MAX, 1, -1])),
            Ok((
                vec![-1.0, 32767.0 / 32768.0, 1.0 / 32768.0, -1.0 / 32768.0],
                16_000
            ))
        );
    }

    #[test]
    fn decode_16_bit_stereo() {
        let frames = [i16::MIN, i16::MAX, 1, -1, i16::MIN, i16::MIN, 123, 456];
        let (mono, _) = decode(&pcm16_file(2, &frames)).unwrap();
        let bits = |samples: &[f32]| samples.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // -0.0 equals 0.0, and is not the same sample.
        assert_eq!(
            bits(&mono),
            bits(&[-1.0 / 65536.0, 0.0, -1.0, 579.0 / 65536.0])
        );
    }

    #[test]
    fn decode_16_bit_with_three_channels() {
        assert_eq!(
            decode(&pcm16_file(3, &[8192, 16384, 24576])),
            Ok((vec![0.5], 16_000))
        );
    }

    #[test]
    fn decode_drops_a_frame_that_is_cut_off() {
        assert_eq!(
            decode(&pcm16_file(2, &[16384, 16384, 16384])),
            Ok((vec![0.5], 16_000))
        );
    }

    #[test]
    fn decode_24_bit() {
        assert_eq!(
            decode(&wav_file(PCM, 1, 24, &[0, 0, 0xC0])),
            Ok((vec![-0.5], 16_000))
        );
    }

    #[test]
    fn decode_32_bit() {
        assert_eq!(
            decode(&wav_file(PCM, 1, 32, &(1i32 << 30).to_le_bytes())),
            Ok((vec![0.5], 16_000))
        );
    }

    #[test]
    fn decode_float() {
        assert_eq!(
            decode(&wav_file(IEEE_FLOAT, 1, 32, &0.25f32.to_le_bytes())),
            Ok((vec![0.25], 16_000))
        );
    }

    #[test]
    fn decode_an_extensible_header() {
        let mut bytes = wav_file(EXTENSIBLE, 1, 16, &16384i16.to_le_bytes());
        bytes[16] = 26; // the size of `fmt ` up to the format code
        bytes.splice(36..36, [0, 0, 0, 0, 0, 0, 0, 0, 1, 0]);
        assert_eq!(decode(&bytes), Ok((vec![0.5], 16_000)));
    }

    #[test]
    fn decode_a_file_at_another_rate() {
        assert_eq!(
            decode(&at_rate(48_000, pcm16_file(1, &[16384]))),
            Ok((vec![0.5], 48_000))
        );
    }

    #[test]
    fn decode_a_file_with_no_samples() {
        assert_eq!(decode(&pcm16_file(1, &[])), Ok((vec![], 16_000)));
    }

    #[test]
    fn decode_a_data_size_past_the_end_of_the_file() {
        let mut bytes = pcm16_file(1, &[16384]);
        bytes[40..44].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode(&bytes), Ok((vec![0.5], 16_000)));
    }

    #[test]
    fn decode_a_file_with_another_chunk_of_odd_size() {
        let mut bytes = pcm16_file(1, &[16384]);
        bytes.splice(12..12, *b"LIST\x03\0\0\0abc\0");
        assert_eq!(decode(&bytes), Ok((vec![0.5], 16_000)));
    }

    #[test]
    fn decode_a_file_that_ends_before_the_data() {
        assert_eq!(decode(&pcm16_file(1, &[])[..36]), Err(Unreadable::NotWav));
    }

    #[test]
    fn decode_a_file_that_ends_before_the_format() {
        assert_eq!(decode(b"RIFF\0\0\0\0WAVE"), Err(Unreadable::NotWav));
    }

    #[test]
    fn decode_a_format_that_trit_does_not_read() {
        assert_eq!(
            decode(&wav_file(PCM, 1, 8, &[0])),
            Err(Unreadable::Format { code: PCM, bits: 8 })
        );
    }

    #[test]
    fn decode_a_file_with_no_channels() {
        assert_eq!(decode(&pcm16_file(0, &[0])), Err(Unreadable::NotWav));
    }

    #[test]
    fn decode_a_file_that_is_not_riff() {
        assert_eq!(decode(b"not a WAV file"), Err(Unreadable::NotWav));
    }

    /// What `read_wav` gives for a file of `bytes`, and the path of the file.
    fn read_file(name: &str, bytes: &[u8]) -> (Result<Vec<f32>, String>, String) {
        let path = std::env::temp_dir().join(format!("trit-{name}-{}.wav", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let samples = read_wav(&path);
        std::fs::remove_file(&path).unwrap();
        (samples, path.display().to_string())
    }

    #[test]
    fn read_wav_at_16_khz() {
        let (samples, _) = read_file("16-khz", &pcm16_file(1, &[16384, -16384]));
        assert_eq!(samples, Ok(vec![0.5, -0.5]));
    }

    #[test]
    fn read_wav_at_another_rate() {
        let (samples, _) = read_file("48-khz", &at_rate(48_000, pcm16_file(1, &[0; 300])));
        assert_eq!(samples, Ok(vec![0.0; 100]));
    }

    #[test]
    fn read_wav_at_a_rate_that_trit_cannot_resample() {
        let (error, file) = read_file("1-hz", &at_rate(1, pcm16_file(1, &[0])));
        let error = error.unwrap_err();
        assert!(error.starts_with(&format!("{file}: 1 Hz is not a sample rate of audio")));
        assert!(error.ends_with(&format!(
            "Convert it: ffmpeg -i \"{file}\" -ar 16000 -ac 1 out.wav"
        )));
    }

    #[test]
    fn read_wav_of_a_file_that_is_no_wav() {
        let (error, file) = read_file("text", b"not a WAV file");
        assert_eq!(error, Err(format!("{file} is not a WAV file")));
    }

    #[test]
    fn read_wav_of_a_format_that_trit_does_not_read() {
        let (error, file) = read_file("8-bit", &wav_file(PCM, 1, 8, &[0]));
        assert_eq!(
            error,
            Err(format!("{file} is 8-bit format 1; Trit reads 16, 24, or 32-bit PCM and 32-bit float. Convert it: ffmpeg -i \"{file}\" -ar 16000 -ac 1 -c:a pcm_s16le out.wav"))
        );
    }

    #[test]
    fn read_wav_of_a_missing_file() {
        let error = read_wav(Path::new("no-such-file.wav")).unwrap_err();
        assert!(error.starts_with("cannot read no-such-file.wav: "));
    }

    #[test]
    fn write_wav_at_a_rate_of_zero() {
        assert_eq!(
            write_wav(Path::new("never-written.wav"), &[0.0], 0),
            Err("sample rate cannot be 0".into())
        );
    }
}
