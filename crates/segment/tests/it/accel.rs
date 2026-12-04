//! A backbone accelerator that fails leaves the work to candle, with the real checkpoint.
//!
//! Needs the model: `$LIGHTCRAFT_SAM3_DIR`, else the desktop app's folder (`~/.config/lightcraft/models/sam3` on
//! Linux). Skipped when it is missing. Runs the candle backbone once on the CPU (about half a minute in release).

use std::path::PathBuf;

use lightcraft_segment::{BackboneAccel, Click, Device, Sam3, WeightReader};

fn model_dir() -> Option<PathBuf> {
    // only `$LIGHTCRAFT_SAM3_DIR`, as the GPU tests: never whatever is in the user's model folder
    let dir = std::env::var_os("LIGHTCRAFT_SAM3_DIR").filter(|v| !v.is_empty()).map(PathBuf::from)?;
    lightcraft_segment::is_model_dir(&dir).then_some(dir)
}

/// Fails on every photo, as a GPU that lost its device would.
struct Lost;

impl BackboneAccel for Lost {
    fn forward(&self, _: &[f32]) -> Result<Vec<f32>, String> {
        Err("device lost".into())
    }
    fn device(&self) -> String {
        "Lost GPU (Vulkan)".into()
    }
}

#[test]
fn an_accelerator_failing_on_a_photo_falls_back_to_candle() {
    let Some(dir) = model_dir() else {
        lightcraft_testkit::skip!(Model, "SAM 3 not installed (set LIGHTCRAFT_SAM3_DIR)");
        return;
    };
    let m = Sam3::load_accelerated(&dir, Device::Cpu, |_: &WeightReader| Ok(Box::new(Lost) as Box<dyn BackboneAccel>)).unwrap();
    assert!(m.accelerated());
    assert_eq!(m.backbone_device(), "Lost GPU (Vulkan)");
    let (w, h) = (64, 48);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
    let enc = m.encode(&rgb, w, h).unwrap();
    assert_eq!(enc.backbone().dims(), [1, 1024, 72, 72]);
    let v = enc.backbone().flatten_all().unwrap().to_vec1::<f32>().unwrap();
    assert!(v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0), "candle computed the features");
    assert!(!m.accelerated());
    assert_eq!(m.backbone_device(), "CPU");
    assert_eq!(m.backbone_fallback().as_deref(), Some("Lost GPU (Vulkan) failed: device lost"));
}

#[test]
fn an_accelerator_that_cannot_be_built_loads_candles_backbone() {
    let Some(dir) = model_dir() else {
        lightcraft_testkit::skip!(Model, "SAM 3 not installed (set LIGHTCRAFT_SAM3_DIR)");
        return;
    };
    let m = Sam3::load_accelerated(&dir, Device::Cpu, |_| Err("no GPU adapter".into())).unwrap();
    assert!(!m.accelerated());
    assert_eq!(m.backbone_device(), "CPU");
    assert_eq!(m.backbone_fallback().as_deref(), Some("no GPU adapter"));
}

#[test]
fn quantized_checkpoint_runs_masks_on_cpu() {
    let Some(dir) = std::env::var_os("LIGHTCRAFT_SAM3_QUANTIZED_DIR").map(PathBuf::from) else {
        lightcraft_testkit::skip!(Model, "set LIGHTCRAFT_SAM3_QUANTIZED_DIR to an 8-bit model");
        return;
    };
    let called = std::sync::atomic::AtomicBool::new(false);
    let mut m = Sam3::load_accelerated(&dir, Device::Cpu, |_| {
        called.store(true, std::sync::atomic::Ordering::Relaxed);
        Err("the 8-bit model must not use the GPU".into())
    })
    .unwrap();
    assert!(!called.load(std::sync::atomic::Ordering::Relaxed));
    assert!(!m.accelerated());
    assert_eq!(m.backbone_device(), "CPU");
    assert!(m.backbone_fallback().is_some());
    let (w, h) = (64, 48);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
    let started = std::time::Instant::now();
    let mut enc = m.encode(&rgb, w, h).unwrap();
    eprintln!("8-bit CPU backbone: {:?}", started.elapsed());
    let click = m.segment_clicks(&mut enc, &[Click { x: 0.5, y: 0.5, positive: true }]).unwrap();
    assert!(click.logits.iter().all(|v| v.is_finite()));
    let text = m.detect(&mut enc, "person").unwrap();
    assert!(text.logits.iter().all(|v| v.is_finite()));
    if let Some(dir) = std::env::var_os("LIGHTCRAFT_SAM3_BASELINE_DIR").map(PathBuf::from) {
        let mut baseline = Sam3::load_cpu(&dir).unwrap();
        let started = std::time::Instant::now();
        let mut baseline_enc = baseline.encode(&rgb, w, h).unwrap();
        eprintln!("F32 CPU backbone: {:?}", started.elapsed());
        let original = baseline.segment_clicks(&mut baseline_enc, &[Click { x: 0.5, y: 0.5, positive: true }]).unwrap();
        assert_eq!(click.logits.len(), original.logits.len());
        let disagreement = click.logits.iter().zip(&original.logits).filter(|(a, b)| (**a > 0.0) != (**b > 0.0)).count();
        eprintln!("Click-mask disagreement: {disagreement}/{}", click.logits.len());
        assert!(disagreement < click.logits.len() / 100, "quantized and original click masks differ substantially");
        let original_text = baseline.detect(&mut baseline_enc, "person").unwrap();
        assert_eq!(text.logits.len(), original_text.logits.len());
        let scale = original_text.logits.iter().fold(1e-6f32, |a, b| a.max(b.abs()));
        let error = text.logits.iter().zip(&original_text.logits).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("Text logits max relative error: {}", error / scale);
        assert!(error < 0.25 * scale, "quantized and original text detections differ substantially");
    }
}
