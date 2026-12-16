//! Just enough of the `.npy` format (version 1.0, little-endian `float32`,
//! C order) to hand results back to Python tooling.

use std::io::Write;
use std::path::Path;

use crate::error::{Error, Result};

const MAGIC: [u8; 6] = [0x93, b'N', b'U', b'M', b'P', b'Y'];
const ALIGNMENT: usize = 64;

/// Writes `data` as a C-ordered float32 `.npy` array.
pub fn write_f32(path: &Path, data: &[f32], shape: &[usize]) -> Result<()> {
    let expected: usize = shape.iter().product();
    if expected != data.len() {
        return Err(Error::Npy(format!(
            "shape {shape:?} holds {expected} values but {} were given",
            data.len()
        )));
    }

    let mut shape_str = String::new();
    match shape.len() {
        0 => shape_str.push_str("()"),
        1 => shape_str.push_str(&format!("({},)", shape[0])),
        _ => {
            shape_str.push('(');
            for (i, &d) in shape.iter().enumerate() {
                if i > 0 {
                    shape_str.push_str(", ");
                }
                shape_str.push_str(&d.to_string());
            }
            shape_str.push_str(")");
        }
    }

    let body = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}"
    );

    // magic + version + u16 length prefix must land on an alignment boundary.
    let mut header_len = body.len() + 1; // trailing newline
    let remainder = (10 + header_len) % ALIGNMENT;
    if remainder != 0 {
        header_len += ALIGNMENT - remainder;
    }
    let padding = header_len - body.len() - 1;

    let mut file = std::fs::File::create(path)?;
    file.write_all(&MAGIC)?;
    file.write_all(&[1, 0])?; // version 1.0
    file.write_all(&(header_len as u16).to_le_bytes())?;
    file.write_all(body.as_bytes())?;
    file.write_all(&vec![b' '; padding])?;
    file.write_all(b"\n")?;
    file.write_all(&as_le_bytes(data))?;
    Ok(())
}

fn as_le_bytes(data: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for value in data {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Reads a float32 `.npy` file written by [`write_f32`] (or NumPy).
pub fn read_f32(path: &Path) -> Result<(Vec<f32>, Vec<usize>)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 10 || bytes[0..6] != MAGIC {
        return Err(Error::Npy(format!("{} is not a .npy file", path.display())));
    }

    let major = bytes[6];
    let header_len = match major {
        1 => u16::from_le_bytes([bytes[8], bytes[9]]) as usize,
        2 | 3 => u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
        v => return Err(Error::Npy(format!("unsupported .npy version {v}"))),
    };

    let header_start = if major == 1 { 10 } else { 12 };
    let header_end = header_start + header_len;
    if bytes.len() < header_end {
        return Err(Error::Npy("truncated .npy header".into()));
    }
    let header = String::from_utf8_lossy(&bytes[header_start..header_end]);

    let descr = header
        .split("'descr'")
        .nth(1)
        .and_then(|rest| rest.split('\'').nth(1))
        .ok_or_else(|| Error::Npy("missing descr field".into()))?;
    if descr != "<f4" && descr != "=f4" {
        return Err(Error::Npy(format!("expected a little-endian f32 array, got '{descr}'")));
    }

    let shape_str = header
        .split("'shape'")
        .nth(1)
        .ok_or_else(|| Error::Npy("missing shape field".into()))?;
    let mut shape = Vec::new();
    let mut current = String::new();
    for ch in shape_str.chars() {
        if ch.is_ascii_digit() {
            current.push(ch);
        } else if !current.is_empty() {
            shape.push(current.parse::<usize>().unwrap_or(0));
            current.clear();
        }
        if ch == ')' {
            break;
        }
    }

    let expected: usize = shape.iter().product();
    let raw = &bytes[header_end..];
    if raw.len() < expected * 4 {
        return Err(Error::Npy(format!(
            "expected {expected} values ({} bytes), found {}",
            expected * 4,
            raw.len()
        )));
    }

    let mut values = Vec::with_capacity(expected);
    for chunk in raw[..expected * 4].chunks_exact(4) {
        values.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok((values, shape))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("contentvec_rs_{}_{}", std::process::id(), name))
    }

    #[test]
    fn round_trips_a_matrix() {
        let path = scratch("roundtrip.npy");
        let data: Vec<f32> = (0..100).map(|i| (i as f32 - 50.0) * 0.37).collect();
        write_f32(&path, &data, &[4, 25]).unwrap();
        let (values, shape) = read_f32(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(shape, vec![4, 25]);
        assert_eq!(values, data);
    }

    #[test]
    fn round_trips_a_vector() {
        // Single-element shapes are written as `(n,)`, which is what NumPy
        // insists on for rank-1 arrays.
        let path = scratch("vector.npy");
        write_f32(&path, &[1.5, -2.5, 3.0], &[3]).unwrap();
        let (values, shape) = read_f32(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(shape, vec![3]);
        assert_eq!(values, vec![1.5, -2.5, 3.0]);
    }

    #[test]
    fn rejects_a_shape_that_does_not_fit_the_data() {
        let path = scratch("bad.npy");
        assert!(write_f32(&path, &[1.0, 2.0], &[3]).is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn rejects_non_npy_files() {
        let path = scratch("notnpy.npy");
        std::fs::write(&path, b"hello world, definitely not numpy").unwrap();
        assert!(read_f32(&path).is_err());
        std::fs::remove_file(&path).ok();
    }
}
