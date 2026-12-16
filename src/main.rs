//! `contentvec-rs` command line: wav file(s) in, `.npy` feature matrix out.

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData};
use contentvec_rs::audio::Audio;
use contentvec_rs::npy;
use contentvec_rs::weights;
use contentvec_rs::{ContentVecConfig, Error, Result};

const USAGE: &str = "\
contentvec-rs — ContentVec feature extraction (inference only)

USAGE:
    contentvec-rs --config <config.json> --checkpoint <model.safetensors>
                  --wav <input.wav> [--wav <more.wav> ...]
                  --spk-emb <speaker.npy|speaker.f32|speaker.txt>
                  --output <features.npy> [OPTIONS]

OPTIONS:
    --gpu               Use Burn's default (wgpu) device instead of the CPU
                        backend; requires a working GPU adapter
    --spk-dim <N>       Dimension of a raw/text speaker embedding (default: taken
                        from config.json)
    --layer <N>         Stop after the N-th encoder layer (1-based)
    -h, --help          Show this help

The output is a little-endian float32 .npy array shaped [frames, channels] for a
single input, or [batch, frames, channels] when several --wav flags are given
(the batch is padded and masked exactly like fairseq does it).
";

#[derive(Debug)]
struct Args {
    config: PathBuf,
    checkpoint: PathBuf,
    wavs: Vec<PathBuf>,
    spk_emb: PathBuf,
    output: PathBuf,
    spk_dim: Option<usize>,
    gpu: bool,
    layer: Option<usize>,
}

fn parse_args() -> std::result::Result<Option<Args>, String> {
    let mut args = Args {
        config: PathBuf::new(),
        checkpoint: PathBuf::new(),
        wavs: Vec::new(),
        spk_emb: PathBuf::new(),
        output: PathBuf::new(),
        spk_dim: None,
        gpu: false,
        layer: None,
    };

    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        let mut take = |name: &str| {
            iter.next()
                .ok_or_else(|| format!("{name} expects a value"))
        };
        match flag.as_str() {
            "-h" | "--help" => return Ok(None),
            "--config" => args.config = PathBuf::from(take("--config")?),
            "--checkpoint" => args.checkpoint = PathBuf::from(take("--checkpoint")?),
            "--wav" => args.wavs.push(PathBuf::from(take("--wav")?)),
            "--spk-emb" => args.spk_emb = PathBuf::from(take("--spk-emb")?),
            "--output" => args.output = PathBuf::from(take("--output")?),
            "--spk-dim" => {
                args.spk_dim = Some(
                    take("--spk-dim")?
                        .parse()
                        .map_err(|_| "--spk-dim expects an integer".to_string())?,
                );
            }
            "--layer" => {
                args.layer = Some(
                    take("--layer")?
                        .parse()
                        .map_err(|_| "--layer expects an integer".to_string())?,
                );
            }
            "--gpu" => args.gpu = true,
            other => return Err(format!("unknown argument '{other}' (try --help)")),
        }
    }

    if args.config.as_os_str().is_empty() {
        return Err("--config is required".into());
    }
    if args.checkpoint.as_os_str().is_empty() {
        return Err("--checkpoint is required".into());
    }
    if args.spk_emb.as_os_str().is_empty() {
        return Err("--spk-emb is required".into());
    }
    if args.output.as_os_str().is_empty() {
        return Err("--output is required".into());
    }
    if args.wavs.is_empty() {
        return Err("at least one --wav is required".into());
    }

    Ok(Some(args))
}

fn main() {
    let args = match parse_args() {
        Ok(Some(args)) => args,
        Ok(None) => {
            print!("{USAGE}");
            return;
        }
        Err(msg) => {
            eprintln!("error: {msg}\n\n{USAGE}");
            std::process::exit(2);
        }
    };

    if let Err(err) = run(&args) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run(args: &Args) -> Result<()> {
    // CPU (`flex`) is the default: `Device::default()` resolves to wgpu when
    // that feature is compiled in, and a missing or broken GPU adapter takes
    // the process down rather than returning an error.
    let device = if args.gpu {
        Device::default()
    } else {
        Device::flex()
    };
    println!("device: {device:?}");

    let cfg = ContentVecConfig::from_path(&args.config)?;
    let started = Instant::now();
    let model = weights::from_paths(&args.config, &args.checkpoint, device.clone())?;
    println!(
        "loaded {} layers ({}) in {:.2}s",
        cfg.encoder_layers + cfg.encoder_layers_1,
        args.checkpoint.display(),
        started.elapsed().as_secs_f32()
    );

    // Audio -> [batch, max_samples] + valid lengths.
    let mut batch = Vec::with_capacity(args.wavs.len());
    let mut lengths = Vec::with_capacity(args.wavs.len());
    for path in &args.wavs {
        let audio = Audio::from_wav(path)?.to_sample_rate(cfg.sample_rate as u32);
        println!(
            "  {}: {} samples @ {} Hz -> {:.2}s",
            path.file_name().unwrap_or_default().to_string_lossy(),
            audio.samples.len(),
            audio.sample_rate,
            audio.samples.len() as f64 / cfg.sample_rate as f64
        );
        lengths.push(audio.samples.len());
        batch.push(audio.samples);
    }

    let max_len = lengths.iter().copied().max().unwrap_or(0);
    if max_len == 0 {
        return Err(Error::Audio("input audio is empty".into()));
    }
    let mut flat = vec![0.0f32; batch.len() * max_len];
    for (i, samples) in batch.iter().enumerate() {
        flat[i * max_len..i * max_len + samples.len()].copy_from_slice(samples);
    }

    let source = Tensor::from_data(
        TensorData::new(flat, [batch.len(), max_len]),
        &device,
    );

    // Speaker embedding, replicated across the batch when a single one is given.
    let spk_dim = args.spk_dim.unwrap_or(cfg.speaker_embedding_dim);
    let spk = read_vector(&args.spk_emb)?;
    if spk.len() != spk_dim {
        return Err(Error::Message(format!(
            "{} holds {} values, expected {spk_dim} (pass --spk-dim to override)",
            args.spk_emb.display(),
            spk.len()
        )));
    }
    let mut spk_flat = Vec::with_capacity(batch.len() * spk_dim);
    for _ in 0..batch.len() {
        spk_flat.extend_from_slice(&spk);
    }
    let spk_emb = Tensor::from_data(TensorData::new(spk_flat, [batch.len(), spk_dim]), &device);

    let started = Instant::now();
    let (features, _) = model.extract_features(source, spk_emb, Some(&lengths), args.layer)?;
    let elapsed = started.elapsed();

    let shape = features.dims();
    let values: Vec<f32> = features
        .into_data()
        .as_slice::<f32>()
        .map_err(|e| Error::Message(format!("cannot read results: {e}")))?
        .to_vec();

    let out_shape: Vec<usize> = if batch.len() == 1 {
        shape[1..].to_vec()
    } else {
        shape.to_vec()
    };

    npy::write_f32(&args.output, &values, &out_shape)?;
    println!(
        "wrote {} ({out_shape:?}) in {:.2}s ({:.1}x real time)",
        args.output.display(),
        elapsed.as_secs_f32(),
        (max_len as f64 / cfg.sample_rate as f64) / elapsed.as_secs_f64().max(1e-9),
    );

    Ok(())
}

/// Reads a speaker embedding from `.npy`, raw `.f32`, or a text file.
fn read_vector(path: &Path) -> Result<Vec<f32>> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "npy" => Ok(npy::read_f32(path)?.0),
        "txt" | "csv" => {
            let text = std::fs::read_to_string(path)?;
            let values: std::result::Result<Vec<f32>, _> = text
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse())
                .collect();
            values.map_err(|e| Error::Message(format!("{}: {e}", path.display())))
        }
        _ => {
            let bytes = std::fs::read(path)?;
            if bytes.len() % 4 != 0 {
                return Err(Error::Message(format!(
                    "{}: {} bytes is not a whole number of f32 values",
                    path.display(),
                    bytes.len()
                )));
            }
            Ok(bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
    }
}
