//! Golden tests: the Rust port is compared against outputs produced by real
//! PyTorch operators (`tools/gen_fixtures.py`).

use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor, TensorData};
use contentvec_rs::{ContentVecConfig, weights};

#[derive(Debug, serde::Deserialize)]
struct Manifest {
    config: String,
    checkpoint: String,
    spk: FileRef,
    tolerance: f64,
    cases: Vec<Case>,
}

#[derive(Debug, serde::Deserialize)]
struct FileRef {
    file: String,
    shape: Vec<usize>,
}

#[derive(Debug, serde::Deserialize)]
struct Case {
    name: String,
    input: String,
    input_shape: Vec<usize>,
    spk_rows: Vec<usize>,
    lengths: Option<Vec<usize>>,
    layer: Option<usize>,
    expected: String,
    expected_shape: Vec<usize>,
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "{} is not f32 aligned", path.display());
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_manifest() -> (Manifest, PathBuf) {
    let dir = fixtures();
    let raw = std::fs::read_to_string(dir.join("manifest.json"))
        .expect("run `python tools/gen_fixtures.py` first");
    (serde_json::from_str(&raw).expect("malformed manifest"), dir)
}

#[test]
fn matches_pytorch_reference() {
    let (manifest, dir) = read_manifest();

    let cfg = ContentVecConfig::from_path(&dir.join(&manifest.config)).expect("config");
    let bytes = std::fs::read(dir.join(&manifest.checkpoint)).expect("checkpoint");
    let model = weights::load(cfg, &bytes, Device::flex()).expect("weights");

    let spk_all = read_f32(&dir.join(&manifest.spk.file));
    let spk_dim = *manifest.spk.shape.last().expect("spk shape");

    for case in &manifest.cases {
        let source = read_f32(&dir.join(&case.input));
        let expected = read_f32(&dir.join(&case.expected));

        // Speaker embedding rows selected by the fixture.
        let mut spk = Vec::with_capacity(case.spk_rows.len() * spk_dim);
        for &row in &case.spk_rows {
            let start = row * spk_dim;
            spk.extend_from_slice(&spk_all[start..start + spk_dim]);
        }

        let device = Device::flex();
        let source = Tensor::from_data(
            TensorData::new(source, case.input_shape.clone()),
            &device,
        );
        let spk = Tensor::from_data(
            TensorData::new(spk, [case.spk_rows.len(), spk_dim]),
            &device,
        );

        let (output, _) = model
            .extract_features(source, spk, case.lengths.as_deref(), case.layer)
            .unwrap_or_else(|e| panic!("[{}]: {e}", case.name));

        let shape = output.dims();
        assert_eq!(
            shape.to_vec(),
            case.expected_shape,
            "[{}] output shape",
            case.name
        );

        let actual: Vec<f32> = output
            .into_data()
            .as_slice::<f32>()
            .unwrap_or_else(|e| panic!("[{}]: {e}", case.name))
            .to_vec();

        assert_eq!(actual.len(), expected.len(), "[{}] length", case.name);

        let mut worst = 0.0f64;
        let mut worst_at = 0usize;
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            let diff = (a as f64 - e as f64).abs();
            if diff > worst {
                worst = diff;
                worst_at = i;
            }
        }
        assert!(
            worst <= manifest.tolerance,
            "[{}] max |Δ| = {worst:.3e} at index {worst_at} (got {}, want {}), tolerance {}",
            case.name,
            actual[worst_at],
            expected[worst_at],
            manifest.tolerance
        );
        println!("[{}] max |Δ| = {worst:.3e}", case.name);
    }
}

#[test]
fn missing_checkpoint_key_is_reported() {
    let (manifest, dir) = read_manifest();
    let mut cfg = ContentVecConfig::from_path(&dir.join(&manifest.config)).expect("config");
    cfg.encoder_layers += 1;

    let bytes = std::fs::read(dir.join(&manifest.checkpoint)).expect("checkpoint");
    let err = weights::load(cfg, &bytes, Device::flex()).expect_err("should fail");
    let msg = err.to_string();
    assert!(
        msg.contains("encoder.layers.2"),
        "expected a helpful missing-key error, got: {msg}"
    );
}
