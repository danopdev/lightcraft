//! Instance segmentation for user-converted YOLO ONNX models.

use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::Deserialize;
use std::sync::Arc;
use tract_onnx::prelude::{Framework, InferenceModelExt, IntoRunnable, IntoTValue, Tensor, TypedRunnableModel, onnx};
use tract_onnx::tract_core::internal::tvec;

use crate::{Click, Error, MASK_SIDE, Prediction, Result};

const MODEL_FILE: &str = "model.onnx";
const MANIFEST_FILE: &str = "lightcraft-yolo.json";
const SCHEMA: &str = "lightcraft-yolo-seg";
const MAX_MANIFEST_BYTES: u64 = 1 << 20;
const MAX_MODEL_BYTES: u64 = 1 << 30;
const MIN_IMAGE_SIZE: usize = 32;
const MAX_IMAGE_SIZE: usize = 2048;
const MAX_INPUT_BYTES: usize = 256 << 20;
const MAX_OUTPUT_VALUES: usize = 20_000_000;
const MAX_LABELS: usize = 1024;
const MAX_DESCRIPTION_BYTES: usize = 4096;
const MAX_DETECTIONS: usize = 300;
const CONFIDENCE: f32 = 0.25;
const NMS_IOU: f32 = 0.5;
const OUTSIDE_LOGIT: f32 = -16.0;

// Mask tuning. Logits are positive inside an object, so these only move or smooth the final outline.
/// Logit offset subtracted from every mask logit: positive tightens masks, negative loosens them (0.0 keeps the model's 50 % boundary).
const MASK_BIAS: f32 = 0.0;
/// Pixels, in model-input space, by which a detection box is grown before its mask is cropped to it (0.0 = exact box).
const BOX_MARGIN: f32 = 0.0;
/// Upsample the mask prototypes with a Catmull-Rom bicubic filter instead of a bilinear one for smoother outlines.
const MASK_BICUBIC: bool = true;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    version: u32,
    #[serde(alias = "image_side")]
    image_size: usize,
    labels: Vec<String>,
}

struct Output {
    shape: Vec<usize>,
    values: Vec<f32>,
}

struct Prototypes {
    values: Vec<f32>,
    channels: usize,
    height: usize,
    width: usize,
}

#[derive(Clone, Copy)]
enum RawLayout {
    ChannelsFirst,
    ChannelsLast,
}

#[derive(Clone)]
struct Detection {
    label: usize,
    score: f32,
    bounds: [f32; 4],
    coefficients: Vec<f32>,
}

struct Transform {
    source_width: usize,
    source_height: usize,
    scale_x: f32,
    scale_y: f32,
    pad_x: usize,
    pad_y: usize,
    edge: usize,
}

/// A YOLO image inference cached for prompt and click selection.
pub struct Encoded {
    detections: Vec<Detection>,
    prototypes: Vec<f32>,
    mask_channels: usize,
    mask_height: usize,
    mask_width: usize,
    transform: Transform,
}

/// CPU inference from a fixed-size ONNX instance-segmentation export.
pub struct Yolo {
    runner: Arc<TypedRunnableModel>,
    labels: Vec<String>,
    input_edge: usize,
}

pub type Model = Yolo;

/// Whether `dir` contains the converted model and its LightCraft manifest.
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join(MODEL_FILE).is_file() && dir.join(MANIFEST_FILE).is_file()
}

/// Whether the directory looks like an incomplete or complete YOLO model installation.
pub fn is_candidate_dir(dir: &Path) -> bool {
    dir.join(MODEL_FILE).exists() || dir.join(MANIFEST_FILE).exists()
}

impl Yolo {
    /// Whether `dir` contains the converted model and its LightCraft manifest.
    pub fn can_load(dir: &Path) -> bool {
        is_model_dir(dir)
    }

    /// Whether the directory looks like an incomplete or complete YOLO model installation.
    pub fn is_candidate_dir(dir: &Path) -> bool {
        is_candidate_dir(dir)
    }

    /// Load a model exported as a fixed square ONNX graph whose side is the manifest's `image_size`, plus its labels.
    pub fn load(dir: &Path) -> Result<Self> {
        let manifest_path = dir.join(MANIFEST_FILE);
        let manifest_file = File::open(&manifest_path).map_err(|e| Error::Yolo(format!("{}: {e}", manifest_path.display())))?;
        if manifest_file.metadata().map_err(|e| Error::Yolo(format!("{}: {e}", manifest_path.display())))?.len() > MAX_MANIFEST_BYTES {
            return Err(Error::Yolo("model manifest is too large".into()));
        }
        let mut manifest_bytes = Vec::new();
        manifest_file
            .take(MAX_MANIFEST_BYTES + 1)
            .read_to_end(&mut manifest_bytes)
            .map_err(|e| Error::Yolo(format!("{}: {e}", manifest_path.display())))?;
        if manifest_bytes.len() as u64 > MAX_MANIFEST_BYTES {
            return Err(Error::Yolo("model manifest is too large".into()));
        }
        let manifest: Manifest = serde_json::from_slice(&manifest_bytes).map_err(|e| Error::Yolo(format!("{}: {e}", manifest_path.display())))?;
        validate_manifest(&manifest)?;
        let edge = manifest.image_size;

        let model_path = dir.join(MODEL_FILE);
        let model_file = File::open(&model_path).map_err(|e| Error::Yolo(format!("{}: {e}", model_path.display())))?;
        let model_bytes = model_file.metadata().map_err(|e| Error::Yolo(format!("{}: {e}", model_path.display())))?.len();
        if model_bytes == 0 || model_bytes > MAX_MODEL_BYTES {
            return Err(Error::Yolo(format!("ONNX model size must be between 1 byte and {MAX_MODEL_BYTES} bytes")));
        }

        // Reading without a path resolver rejects external tensor files and prevents an ONNX
        // graph from making the runtime open files outside this model directory.
        let mut bounded_model_file = model_file.take(MAX_MODEL_BYTES + 1);
        let model = onnx()
            .model_for_read(&mut bounded_model_file)
            .map_err(|e| Error::Yolo(format!("invalid ONNX model: {e}")))?
            .into_optimized()
            .map_err(|e| Error::Yolo(format!("unsupported ONNX model: {e}")))?;
        let inputs = model.input_outlets().map_err(|e| Error::Yolo(format!("could not read ONNX inputs: {e}")))?;
        let outputs = model.output_outlets().map_err(|e| Error::Yolo(format!("could not read ONNX outputs: {e}")))?;
        if inputs.len() != 1 || outputs.len() != 2 {
            return Err(Error::Yolo("expected one image input and two segmentation outputs".into()));
        }
        let input_shape = model
            .input_fact(0)
            .map_err(|e| Error::Yolo(format!("could not read ONNX input shape: {e}")))?
            .shape
            .as_concrete()
            .ok_or_else(|| Error::Yolo("ONNX input dimensions must be fixed".into()))?;
        if input_shape != [1, 3, edge, edge] {
            return Err(Error::Yolo(format!("expected an ONNX input of [1, 3, {edge}, {edge}] (manifest image_size), got {input_shape:?}")));
        }
        for output in 0..outputs.len() {
            let shape = model
                .output_fact(output)
                .map_err(|e| Error::Yolo(format!("could not read ONNX output shape: {e}")))?
                .shape
                .as_concrete()
                .ok_or_else(|| Error::Yolo("ONNX output dimensions must be fixed".into()))?;
            let count = shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d)).ok_or_else(|| Error::Yolo("ONNX output shape overflows".into()))?;
            if count > MAX_OUTPUT_VALUES {
                return Err(Error::Yolo("ONNX output is too large".into()));
            }
        }
        let runner = model.into_runnable().map_err(|e| Error::Yolo(format!("could not prepare ONNX model: {e}")))?;
        Ok(Self { runner, labels: manifest.labels, input_edge: edge })
    }

    /// Run one image through the ONNX graph and cache its detections and mask prototypes.
    pub fn encode(&self, rgb: &[u8], width: usize, height: usize) -> Result<Encoded> {
        let (input, transform) = preprocess(rgb, width, height, self.input_edge)?;
        let tensor = Tensor::from_shape(&[1, 3, self.input_edge, self.input_edge], &input)
            .map_err(|e| Error::Yolo(format!("could not prepare the image: {e}")))?;
        let outputs = self.runner.run(tvec!(tensor.into_tvalue())).map_err(|e| Error::Yolo(format!("YOLO inference failed: {e}")))?;
        if outputs.len() != 2 {
            return Err(Error::Yolo(format!("expected two segmentation outputs, got {}", outputs.len())));
        }
        let mut parsed = Vec::with_capacity(outputs.len());
        for value in outputs {
            let shape = value.shape().to_vec();
            let count = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| Error::Yolo("ONNX output shape overflows".into()))?;
            if count > MAX_OUTPUT_VALUES {
                return Err(Error::Yolo("ONNX output is too large".into()));
            }
            let plain = value.as_plain_ram().ok_or_else(|| Error::Yolo("ONNX output is not in CPU memory".into()))?;
            let values = plain.as_slice::<f32>().map_err(|e| Error::Yolo(format!("ONNX output must be float32: {e}")))?.to_vec();
            if values.len() != count || values.iter().any(|v| !v.is_finite()) {
                return Err(Error::Yolo("ONNX output has an invalid shape or non-finite values".into()));
            }
            parsed.push(Output { shape, values });
        }
        let (detections, prototypes, mask_channels, mask_height, mask_width) = decode_outputs(&parsed, &self.labels, self.input_edge)?;
        Ok(Encoded { detections, prototypes, mask_channels, mask_height, mask_width, transform })
    }

    /// Select detected instance masks that contain the positive clicks and not the excluded clicks.
    pub fn segment_clicks(&self, encoded: &Encoded, clicks: &[Click]) -> Result<Option<Prediction>> {
        select_clicks(encoded, clicks)
    }

    /// Merge masks whose fixed class labels match any phrase in `text`.
    pub fn segment_text(&self, encoded: &Encoded, text: &str) -> Result<Option<Prediction>> {
        segment_text_for(&self.labels, encoded, text)
    }

    /// Merge masks whose fixed class labels match focus.
    pub fn segment_subject(&self, encoded: &Encoded, focus: Option<(f32, f32)>) -> Result<Option<Prediction>> {
        segment_subject_for(encoded, focus)
    }
}

fn select_clicks(encoded: &Encoded, clicks: &[Click]) -> Result<Option<Prediction>> {
    if clicks.is_empty() || !clicks.iter().any(|click| click.positive) {
        return Err(Error::Yolo("click an object to include it first".into()));
    }
    if clicks.iter().any(|click| !click.x.is_finite() || !click.y.is_finite() || !(0.0..=1.0).contains(&click.x) || !(0.0..=1.0).contains(&click.y)) {
        return Err(Error::Yolo("click coordinates must be finite and normalized".into()));
    }

    let mut selected = HashSet::new();
    for click in clicks.iter().filter(|click| click.positive) {
        if let Some((index, _)) = encoded
            .detections
            .iter()
            .enumerate()
            .filter(|(_, detection)| mask_logit_at(encoded, detection, click.x, click.y) > 0.0)
            .max_by(|(_, a), (_, b)| a.score.total_cmp(&b.score))
        {
            selected.insert(index);
        }
    }
    selected.retain(|&index| {
        let Some(detection) = encoded.detections.get(index) else { return false };
        !clicks.iter().filter(|click| !click.positive).any(|click| mask_logit_at(encoded, detection, click.x, click.y) > 0.0)
    });
    prediction_for(encoded, selected.into_iter().filter_map(|index| encoded.detections.get(index)))
}

fn validate_manifest(manifest: &Manifest) -> Result<()> {
    if manifest.format != SCHEMA || manifest.version != 1 {
        return Err(Error::Yolo(format!("unsupported model manifest (expected {SCHEMA} v1)")));
    }
    if !(MIN_IMAGE_SIZE..=MAX_IMAGE_SIZE).contains(&manifest.image_size) {
        return Err(Error::Yolo(format!("manifest image_size must be between {MIN_IMAGE_SIZE} and {MAX_IMAGE_SIZE} px")));
    }
    if manifest.labels.is_empty() || manifest.labels.len() > MAX_LABELS {
        return Err(Error::Yolo(format!("model must contain between 1 and {MAX_LABELS} labels")));
    }
    let mut seen = HashSet::new();
    for label in &manifest.labels {
        let normalized = label.trim().to_lowercase();
        if normalized.is_empty() || normalized.len() > 256 || normalized.chars().any(char::is_control) || !seen.insert(normalized) {
            return Err(Error::Yolo("model labels must be unique, non-empty text of at most 256 bytes".into()));
        }
    }
    Ok(())
}

fn preprocess(rgb: &[u8], width: usize, height: usize, edge: usize) -> Result<(Vec<f32>, Transform)> {
    let source_len = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .filter(|&n| n <= MAX_INPUT_BYTES)
        .ok_or_else(|| Error::Yolo("image dimensions are zero, overflowed, or too large".into()))?;
    if width == 0 || height == 0 || rgb.len() != source_len {
        return Err(Error::Yolo("RGB buffer does not match image dimensions".into()));
    }
    let scale = (edge as f64 / width as f64).min(edge as f64 / height as f64);
    let resized_width = ((width as f64 * scale).round() as usize).clamp(1, edge);
    let resized_height = ((height as f64 * scale).round() as usize).clamp(1, edge);
    let pad_x = (edge - resized_width) / 2;
    let pad_y = (edge - resized_height) / 2;
    let mut input = vec![114.0 / 255.0; 3 * edge * edge];
    for y in 0..resized_height {
        let source_y = ((y as f64 + 0.5) * height as f64 / resized_height as f64 - 0.5).clamp(0.0, height.saturating_sub(1) as f64);
        let y0 = source_y.floor() as usize;
        let y1 = (y0 + 1).min(height - 1);
        let fy = (source_y - y0 as f64) as f32;
        for x in 0..resized_width {
            let source_x = ((x as f64 + 0.5) * width as f64 / resized_width as f64 - 0.5).clamp(0.0, width.saturating_sub(1) as f64);
            let x0 = source_x.floor() as usize;
            let x1 = (x0 + 1).min(width - 1);
            let fx = (source_x - x0 as f64) as f32;
            for channel in 0..3 {
                let at = |sx: usize, sy: usize| {
                    sy.checked_mul(width)
                        .and_then(|n| n.checked_add(sx))
                        .and_then(|n| n.checked_mul(3))
                        .and_then(|n| n.checked_add(channel))
                        .and_then(|n| rgb.get(n))
                        .copied()
                        .map(f32::from)
                        .map(|v| v / 255.0)
                };
                let pixel = |sx, sy| at(sx, sy).ok_or_else(|| Error::Yolo("RGB image is truncated".into()));
                let top = pixel(x0, y0)? * (1.0 - fx) + pixel(x1, y0)? * fx;
                let bottom = pixel(x0, y1)? * (1.0 - fx) + pixel(x1, y1)? * fx;
                let index = channel * edge * edge + (y + pad_y) * edge + x + pad_x;
                if let Some(pixel) = input.get_mut(index) {
                    *pixel = top * (1.0 - fy) + bottom * fy;
                }
            }
        }
    }
    Ok((
        input,
        Transform {
            source_width: width,
            source_height: height,
            scale_x: resized_width as f32 / width as f32,
            scale_y: resized_height as f32 / height as f32,
            pad_x,
            pad_y,
            edge,
        },
    ))
}

fn decode_outputs(outputs: &[Output], labels: &[String], edge: usize) -> Result<(Vec<Detection>, Vec<f32>, usize, usize, usize)> {
    let proto_index = outputs.iter().position(|output| output.shape.len() == 4);
    let pred_index = outputs.iter().position(|output| output.shape.len() == 3);
    let (Some(proto_index), Some(pred_index)) = (proto_index, pred_index) else {
        return Err(Error::Yolo("expected rank-3 detections and rank-4 mask prototypes".into()));
    };
    if proto_index == pred_index {
        return Err(Error::Yolo("ONNX segmentation outputs are ambiguous".into()));
    }
    let proto = outputs.get(proto_index).ok_or_else(|| Error::Yolo("missing mask prototypes".into()))?;
    let [1, mask_channels, mask_height, mask_width] = proto.shape.as_slice() else {
        return Err(Error::Yolo(format!("invalid mask prototype shape: {:?}", proto.shape)));
    };
    if *mask_channels == 0 || *mask_channels > 128 || *mask_height == 0 || *mask_height > 1024 || *mask_width == 0 || *mask_width > 1024 {
        return Err(Error::Yolo("mask prototype dimensions are outside the supported limits".into()));
    }
    let Some(mask_values) = mask_channels.checked_mul(*mask_height).and_then(|n| n.checked_mul(*mask_width)) else {
        return Err(Error::Yolo("mask prototype shape overflows".into()));
    };
    if proto.values.len() != mask_values {
        return Err(Error::Yolo("mask prototype data does not match its shape".into()));
    }

    let pred = outputs.get(pred_index).ok_or_else(|| Error::Yolo("missing detections".into()))?;
    let prototypes = Prototypes { values: proto.values.clone(), channels: *mask_channels, height: *mask_height, width: *mask_width };
    let detections = match pred.shape.as_slice() {
        [1, candidates, features] if *features == 6 + *mask_channels => decode_end_to_end(pred, *candidates, &prototypes, labels.len(), edge)?,
        [1, channels, candidates] if *channels == 4 + labels.len() + *mask_channels => {
            decode_raw(pred, *candidates, RawLayout::ChannelsFirst, &prototypes, labels.len(), edge)?
        }
        [1, candidates, channels] if *channels == 4 + labels.len() + *mask_channels => {
            decode_raw(pred, *candidates, RawLayout::ChannelsLast, &prototypes, labels.len(), edge)?
        }
        _ => {
            return Err(Error::Yolo(format!(
                "unsupported YOLO segmentation output: detections {:?}, prototypes {:?}, {} labels",
                pred.shape,
                proto.shape,
                labels.len()
            )));
        }
    };
    Ok((detections, prototypes.values, prototypes.channels, prototypes.height, prototypes.width))
}

fn decode_end_to_end(pred: &Output, candidates: usize, prototypes: &Prototypes, labels: usize, edge: usize) -> Result<Vec<Detection>> {
    if candidates > 100_000 {
        return Err(Error::Yolo("too many ONNX detections".into()));
    }
    let features = 6 + prototypes.channels;
    let mut detections = Vec::new();
    for row in pred.values.chunks_exact(features).take(candidates) {
        let score = row.get(4).copied().unwrap_or(0.0);
        let class = row.get(5).copied().unwrap_or(-1.0);
        if score < CONFIDENCE || class < 0.0 || class >= labels as f32 || (class.fract()).abs() > 0.01 {
            continue;
        }
        let bounds = [
            row.first().copied().unwrap_or(0.0),
            row.get(1).copied().unwrap_or(0.0),
            row.get(2).copied().unwrap_or(0.0),
            row.get(3).copied().unwrap_or(0.0),
        ];
        let Some(bounds) = valid_bounds(bounds, edge) else {
            continue;
        };
        let coefficients = row.get(6..features).ok_or_else(|| Error::Yolo("detection is missing mask coefficients".into()))?.to_vec();
        detections.push(Detection { label: class as usize, score, bounds, coefficients });
    }
    Ok(finish_detections(detections, false))
}

fn decode_raw(pred: &Output, candidates: usize, layout: RawLayout, prototypes: &Prototypes, labels: usize, edge: usize) -> Result<Vec<Detection>> {
    if candidates > 100_000 {
        return Err(Error::Yolo("too many ONNX detections".into()));
    }
    let channels = 4 + labels + prototypes.channels;
    let mut detections = Vec::new();
    for candidate in 0..candidates {
        let value = |channel: usize| -> Option<f32> {
            let index = if matches!(layout, RawLayout::ChannelsFirst) {
                channel.checked_mul(candidates)?.checked_add(candidate)?
            } else {
                candidate.checked_mul(channels)?.checked_add(channel)?
            };
            pred.values.get(index).copied()
        };
        let mut best = (0usize, CONFIDENCE);
        for label in 0..labels {
            let score = value(4 + label).ok_or_else(|| Error::Yolo("detection output is truncated".into()))?;
            if score > best.1 {
                best = (label, score);
            }
        }
        if best.1 < CONFIDENCE {
            continue;
        }
        let (cx, cy, width, height) = (
            value(0).ok_or_else(|| Error::Yolo("detection output is truncated".into()))?,
            value(1).ok_or_else(|| Error::Yolo("detection output is truncated".into()))?,
            value(2).ok_or_else(|| Error::Yolo("detection output is truncated".into()))?,
            value(3).ok_or_else(|| Error::Yolo("detection output is truncated".into()))?,
        );
        let bounds = [cx - width / 2.0, cy - height / 2.0, cx + width / 2.0, cy + height / 2.0];
        let Some(bounds) = valid_bounds(bounds, edge) else {
            continue;
        };
        let mut coefficients = Vec::with_capacity(prototypes.channels);
        for channel in 0..prototypes.channels {
            coefficients.push(value(4 + labels + channel).ok_or_else(|| Error::Yolo("mask coefficients are truncated".into()))?);
        }
        detections.push(Detection { label: best.0, score: best.1, bounds, coefficients });
    }
    Ok(finish_detections(detections, true))
}

fn finish_detections(mut detections: Vec<Detection>, nms: bool) -> Vec<Detection> {
    detections.sort_by(|a, b| b.score.total_cmp(&a.score));
    if nms {
        let mut kept: Vec<Detection> = Vec::new();
        for candidate in detections {
            if kept.iter().any(|prior| prior.label == candidate.label && iou(prior.bounds, candidate.bounds) > NMS_IOU) {
                continue;
            }
            kept.push(candidate);
            if kept.len() == MAX_DETECTIONS {
                break;
            }
        }
        kept
    } else {
        detections.truncate(MAX_DETECTIONS);
        detections
    }
}

fn valid_bounds(mut bounds: [f32; 4], edge: usize) -> Option<[f32; 4]> {
    if bounds.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let edge = edge as f32;
    for coordinate in &mut bounds {
        *coordinate = coordinate.clamp(0.0, edge);
    }
    (bounds[2] > bounds[0] && bounds[3] > bounds[1]).then_some(bounds)
}

fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let width = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let height = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let intersection = width * height;
    let area_a = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let area_b = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    let union = area_a + area_b - intersection;
    if union > 0.0 { intersection / union } else { 0.0 }
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric()).filter(|word| !word.is_empty()).map(str::to_lowercase).collect()
}

fn significant(words: &[String]) -> Vec<&str> {
    words.iter().map(String::as_str).filter(|word| !matches!(*word, "a" | "an" | "the")).collect()
}

fn one_edit(a: &str, b: &str) -> bool {
    if a.len().abs_diff(b.len()) > 4 {
        return false;
    }
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.len().min(b.len()) < 3 || a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    let (mut i, mut j, mut edits) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            i += 1;
            j += 1;
        } else {
            edits += 1;
            if edits > 1 {
                return false;
            }
            if a.len() > b.len() {
                i += 1;
            } else if b.len() > a.len() {
                j += 1;
            } else if a.get(i + 1) == b.get(j) && a.get(i) == b.get(j + 1) {
                i += 2;
                j += 2;
            } else {
                i += 1;
                j += 1;
            }
        }
    }
    edits + usize::from(i < a.len() || j < b.len()) == 1
}

struct SynonymGroup {
    equivalent: bool,
    words: Vec<&'static str>,
}

fn synonyms() -> Result<Vec<SynonymGroup>> {
    parse_synonyms(include_str!("yolo-synonyms.txt"))
}

fn parse_synonyms(data: &'static str) -> Result<Vec<SynonymGroup>> {
    let mut groups = Vec::new();
    let mut seen = HashSet::new();
    for (line_number, line) in data.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let equivalent = match parts.next() {
            Some("equivalent") => true,
            Some("generalize") => false,
            _ => return Err(Error::Yolo(format!("invalid synonym dictionary rule on line {}", line_number + 1))),
        };
        let words: Vec<_> = parts.collect();
        if words.len() < 2 || words.iter().any(|word| !word.chars().all(|c| c.is_alphanumeric() && !c.is_uppercase()) || !seen.insert(*word)) {
            return Err(Error::Yolo(format!("invalid synonym dictionary words on line {}", line_number + 1)));
        }
        groups.push(SynonymGroup { equivalent, words });
    }
    if groups.is_empty() {
        return Err(Error::Yolo("the synonym dictionary is empty".into()));
    }
    Ok(groups)
}

/// Return (typos, synonyms), so exact matches beat synonyms and synonyms beat guesses.
fn word_match(query: &str, label: &str, synonyms: &[SynonymGroup]) -> Option<(usize, usize)> {
    if query == label {
        return Some((0, 0));
    }
    for group in synonyms {
        let applies = if group.equivalent { group.words.contains(&label) } else { group.words.first() == Some(&label) };
        if applies && group.words.contains(&query) {
            return Some((0, 1));
        }
    }
    if one_edit(query, label) {
        return Some((1, 0));
    }
    for group in synonyms {
        let applies = if group.equivalent { group.words.contains(&label) } else { group.words.first() == Some(&label) };
        if applies && group.words.iter().any(|word| one_edit(query, word)) {
            return Some((1, 1));
        }
    }
    None
}

/// Complete phrase matches only: a tied spelling correction must name the same concept.
fn similar_labels(phrases: &[Vec<String>], labels: &[Vec<String>], synonyms: &[SynonymGroup]) -> HashSet<usize> {
    let mut matched = HashSet::new();
    for phrase in phrases {
        let query = significant(phrase);
        if query.is_empty() {
            continue;
        }
        let mut candidates = Vec::new();
        for (index, label) in labels.iter().enumerate() {
            let label = significant(label);
            if query.len() != label.len() {
                continue;
            }
            let score = query.iter().zip(&label).try_fold((0, 0), |(typos, substitutions), (q, l)| {
                let (t, s) = word_match(q, l, synonyms)?;
                (typos + t <= 1).then_some((typos + t, substitutions + s))
            });
            let Some(score) = score else { continue };
            let concept: Vec<&str> = label
                .iter()
                .map(|word| {
                    synonyms
                        .iter()
                        .find(|group| group.equivalent && group.words.contains(word))
                        .and_then(|group| group.words.first())
                        .copied()
                        .unwrap_or(word)
                })
                .collect();
            candidates.push((index, score, concept));
        }
        if let Some(best) = candidates.iter().map(|(_, score, _)| *score).min() {
            let concepts: HashSet<_> = candidates.iter().filter(|(_, score, _)| *score == best).map(|(_, _, concept)| concept).collect();
            if let Some(concept) = concepts.iter().next().filter(|_| concepts.len() == 1) {
                matched.extend(candidates.iter().filter(|(_, _, candidate)| candidate == *concept).map(|(index, _, _)| *index));
            }
        }
    }
    matched
}

fn segment_text_for(labels: &[String], encoded: &Encoded, text: &str) -> Result<Option<Prediction>> {
    if text.len() > MAX_DESCRIPTION_BYTES {
        return Err(Error::Yolo(format!("description must be at most {MAX_DESCRIPTION_BYTES} bytes")));
    }
    let phrases: Vec<Vec<String>> = text.split([',', ';']).map(words).filter(|words: &Vec<String>| !words.is_empty()).collect();
    if phrases.is_empty() {
        return Err(Error::Yolo("describe a class label to select".into()));
    }
    let labels: Vec<Vec<String>> = labels.iter().map(|label| words(label)).collect();
    let categories: Vec<&[String]> = labels
        .iter()
        .filter(|words| !words.is_empty() && phrases.iter().any(|phrase| phrase.windows(words.len()).any(|window| window == words.as_slice())))
        .map(Vec::as_slice)
        .collect();
    let similar = similar_labels(&phrases, &labels, &synonyms()?);
    let matched = encoded.detections.iter().filter(|detection| {
        similar.contains(&detection.label)
            || labels.get(detection.label).is_some_and(|label| categories.iter().any(|category| label.starts_with(category)))
    });
    prediction_for(encoded, matched)
}

fn segment_subject_for(encoded: &Encoded, focus: Option<(f32, f32)>) -> Result<Option<Prediction>> {
    let matched =
        encoded.detections.iter().filter(|detection| focus.is_none() || focus.map_or(false, |(x, y)| mask_logit_at(encoded, detection, x, y) > 0.0));
    prediction_for(encoded, matched)
}

fn prediction_for<'a>(encoded: &Encoded, detections: impl Iterator<Item = &'a Detection>) -> Result<Option<Prediction>> {
    let mut logits = vec![OUTSIDE_LOGIT; MASK_SIDE * MASK_SIDE];
    let mut score: f32 = 0.0;
    let mut found = false;
    for detection in detections {
        found = true;
        score = score.max(detection.score);
        let mask = mask_logits(encoded, detection)?;
        for (out, value) in logits.iter_mut().zip(mask) {
            *out = out.max(value);
        }
    }
    Ok(found.then_some(Prediction { logits, score }))
}

fn mask_logits(encoded: &Encoded, detection: &Detection) -> Result<Vec<f32>> {
    let proto_len = encoded.mask_height.checked_mul(encoded.mask_width).ok_or_else(|| Error::Yolo("mask prototype dimensions overflow".into()))?;
    let mut low_res = vec![0.0f32; proto_len];
    for y in 0..encoded.mask_height {
        for x in 0..encoded.mask_width {
            let mut value = 0.0;
            for channel in 0..encoded.mask_channels {
                let index = channel
                    .checked_mul(proto_len)
                    .and_then(|n| n.checked_add(y.checked_mul(encoded.mask_width)?))
                    .and_then(|n| n.checked_add(x))
                    .ok_or_else(|| Error::Yolo("mask prototype offset overflow".into()))?;
                let proto = encoded.prototypes.get(index).copied().ok_or_else(|| Error::Yolo("mask prototype data is truncated".into()))?;
                let coefficient =
                    detection.coefficients.get(channel).copied().ok_or_else(|| Error::Yolo("mask coefficients are truncated".into()))?;
                value += proto * coefficient;
            }
            low_res[y * encoded.mask_width + x] = value.clamp(-16.0, 16.0);
        }
    }
    let mut logits = vec![OUTSIDE_LOGIT; MASK_SIDE * MASK_SIDE];
    for y in 0..MASK_SIDE {
        let source_y = (y as f32 + 0.5) / MASK_SIDE as f32 * encoded.transform.source_height as f32;
        let model_y = source_y * encoded.transform.scale_y + encoded.transform.pad_y as f32;
        for x in 0..MASK_SIDE {
            let source_x = (x as f32 + 0.5) / MASK_SIDE as f32 * encoded.transform.source_width as f32;
            let model_x = source_x * encoded.transform.scale_x + encoded.transform.pad_x as f32;
            if !inside_box(&detection.bounds, model_x, model_y) {
                continue;
            }
            let px = model_x / encoded.transform.edge as f32 * encoded.mask_width as f32 - 0.5;
            let py = model_y / encoded.transform.edge as f32 * encoded.mask_height as f32 - 0.5;
            if let Some(logit) = sample_mask(&low_res, encoded.mask_width, encoded.mask_height, px, py)
                && let Some(out) = logits.get_mut(y * MASK_SIDE + x)
            {
                *out = (logit - MASK_BIAS).clamp(-16.0, 16.0);
            }
        }
    }
    Ok(logits)
}

fn mask_logit_at(encoded: &Encoded, detection: &Detection, x: f32, y: f32) -> f32 {
    let model_x = x * encoded.transform.source_width as f32 * encoded.transform.scale_x + encoded.transform.pad_x as f32;
    let model_y = y * encoded.transform.source_height as f32 * encoded.transform.scale_y + encoded.transform.pad_y as f32;
    if !inside_box(&detection.bounds, model_x, model_y) {
        return OUTSIDE_LOGIT;
    }
    let proto_len = encoded.mask_height.saturating_mul(encoded.mask_width);
    let px = model_x / encoded.transform.edge as f32 * encoded.mask_width as f32 - 0.5;
    let py = model_y / encoded.transform.edge as f32 * encoded.mask_height as f32 - 0.5;
    let mut logit = 0.0;
    for channel in 0..encoded.mask_channels {
        let Some(start) = channel.checked_mul(proto_len) else {
            return OUTSIDE_LOGIT;
        };
        let Some(end) = start.checked_add(proto_len) else {
            return OUTSIDE_LOGIT;
        };
        let Some(plane) = encoded.prototypes.get(start..end) else {
            return OUTSIDE_LOGIT;
        };
        let Some(value) = sample_mask(plane, encoded.mask_width, encoded.mask_height, px, py) else {
            return OUTSIDE_LOGIT;
        };
        let Some(coefficient) = detection.coefficients.get(channel) else {
            return OUTSIDE_LOGIT;
        };
        logit += value * coefficient;
    }
    (logit - MASK_BIAS).clamp(-16.0, 16.0)
}

/// Whether a model-space point lies inside a detection box grown by `BOX_MARGIN`.
fn inside_box(bounds: &[f32; 4], x: f32, y: f32) -> bool {
    x >= bounds[0] - BOX_MARGIN && y >= bounds[1] - BOX_MARGIN && x < bounds[2] + BOX_MARGIN && y < bounds[3] + BOX_MARGIN
}

fn sample_mask(data: &[f32], width: usize, height: usize, x: f32, y: f32) -> Option<f32> {
    if MASK_BICUBIC { sample_cubic(data, width, height, x, y) } else { sample(data, width, height, x, y) }
}

fn cubic_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]
}

/// Catmull-Rom bicubic sample with edge clamping.
fn sample_cubic(data: &[f32], width: usize, height: usize, x: f32, y: f32) -> Option<f32> {
    if width == 0 || height == 0 || !x.is_finite() || !y.is_finite() {
        return None;
    }
    let x = x.clamp(0.0, (width - 1) as f32);
    let y = y.clamp(0.0, (height - 1) as f32);
    let (x0, y0) = (x.floor() as isize, y.floor() as isize);
    let weights_x = cubic_weights(x - x0 as f32);
    let weights_y = cubic_weights(y - y0 as f32);
    let at = |sx: isize, sy: isize| {
        let sx = sx.clamp(0, width as isize - 1) as usize;
        let sy = sy.clamp(0, height as isize - 1) as usize;
        data.get(sy.checked_mul(width)?.checked_add(sx)?).copied()
    };
    let mut value = 0.0;
    for (j, weight_y) in weights_y.iter().enumerate() {
        let mut row = 0.0;
        for (i, weight_x) in weights_x.iter().enumerate() {
            row += at(x0 + i as isize - 1, y0 + j as isize - 1)? * weight_x;
        }
        value += row * weight_y;
    }
    Some(value)
}

fn sample(data: &[f32], width: usize, height: usize, x: f32, y: f32) -> Option<f32> {
    if width == 0 || height == 0 || !x.is_finite() || !y.is_finite() {
        return None;
    }
    let x = x.clamp(0.0, width.saturating_sub(1) as f32);
    let y = y.clamp(0.0, height.saturating_sub(1) as f32);
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let at = |sx: usize, sy: usize| data.get(sy.checked_mul(width)?.checked_add(sx)?).copied();
    let top = at(x0, y0)? * (1.0 - fx) + at(x1, y0)? * fx;
    let bottom = at(x0, y1)? * (1.0 - fx) + at(x1, y1)? * fx;
    Some(top * (1.0 - fy) + bottom * fy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels() -> Vec<String> {
        ["person", "fire hydrant"].into_iter().map(str::to_string).collect()
    }

    fn encoded() -> Encoded {
        let mut prototypes = vec![0.0; 4 * 4];
        prototypes[5] = 8.0;
        Encoded {
            detections: vec![Detection { label: 1, score: 0.9, bounds: [0.0, 0.0, 640.0, 640.0], coefficients: vec![1.0] }],
            prototypes,
            mask_channels: 1,
            mask_height: 4,
            mask_width: 4,
            transform: Transform { source_width: 640, source_height: 640, scale_x: 1.0, scale_y: 1.0, pad_x: 0, pad_y: 0, edge: 640 },
        }
    }

    fn output(shape: Vec<usize>, values: Vec<f32>) -> Output {
        Output { shape, values }
    }

    #[test]
    fn preprocess_letterboxes_and_rejects_bad_rgb_buffers() {
        let (input, transform) = preprocess(&[255, 0, 0, 0, 255, 0], 2, 1, 640).unwrap();
        assert_eq!(input.len(), 3 * 640 * 640);
        assert_eq!((transform.pad_x, transform.pad_y), (0, 160));
        assert_eq!((transform.source_width, transform.source_height), (2, 1));
        assert!(preprocess(&[0, 1, 2], 2, 1, 640).is_err());
    }

    #[test]
    fn decodes_yolo26_end_to_end_masks_and_filters_invalid_rows() {
        let pred = output(vec![1, 2, 7], vec![10.0, 20.0, 30.0, 40.0, 0.95, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0]);
        let proto = output(vec![1, 1, 1, 1], vec![2.0]);
        let (detections, _, channels, height, width) = decode_outputs(&[pred, proto], &labels(), 640).unwrap();
        assert_eq!((channels, height, width), (1, 1, 1));
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].label, 1);
        assert_eq!(detections[0].bounds, [10.0, 20.0, 30.0, 40.0]);
        assert_eq!(detections[0].coefficients, [1.0]);
    }

    #[test]
    fn decodes_yolo26_raw_predictions_and_keeps_distinct_classes_after_nms() {
        let mut values = vec![0.0; (4 + 2 + 1) * 3];
        let set = |values: &mut [f32], channel: usize, candidate: usize, value: f32| {
            values[channel * 3 + candidate] = value;
        };
        for candidate in 0..3 {
            set(&mut values, 0, candidate, 20.0 + candidate as f32);
            set(&mut values, 1, candidate, 20.0);
            set(&mut values, 2, candidate, 20.0);
            set(&mut values, 3, candidate, 20.0);
            set(&mut values, 6, candidate, 1.0);
        }
        set(&mut values, 4, 0, 0.95);
        set(&mut values, 5, 0, 0.1);
        set(&mut values, 4, 1, 0.8);
        set(&mut values, 5, 1, 0.05);
        set(&mut values, 4, 2, 0.1);
        set(&mut values, 5, 2, 0.99);

        let pred = output(vec![1, 7, 3], values);
        let proto = output(vec![1, 1, 1, 1], vec![1.0]);
        let (detections, _, _, _, _) = decode_outputs(&[pred, proto], &labels(), 640).unwrap();
        assert_eq!(detections.len(), 2);
        assert_eq!(detections.iter().map(|detection| detection.label).collect::<Vec<_>>(), [1, 0]);
    }

    #[test]
    fn decodes_yoloe_raw_outputs_and_suppresses_duplicate_boxes() {
        let mut values = vec![0.0; (4 + 2 + 1) * 3];
        let set = |values: &mut [f32], channel: usize, candidate: usize, value: f32| {
            values[channel * 3 + candidate] = value;
        };
        for candidate in 0..3 {
            set(&mut values, 0, candidate, 20.0 + candidate as f32);
            set(&mut values, 1, candidate, 20.0);
            set(&mut values, 2, candidate, 20.0);
            set(&mut values, 3, candidate, 20.0);
            set(&mut values, 4, candidate, if candidate == 2 { 0.0 } else { 0.8 - candidate as f32 * 0.1 });
            set(&mut values, 5, candidate, if candidate == 2 { 0.0 } else { 0.1 });
            set(&mut values, 6, candidate, 1.0);
        }
        let pred = output(vec![1, 7, 3], values);
        let proto = output(vec![1, 1, 1, 1], vec![1.0]);
        let (detections, _, _, _, _) = decode_outputs(&[proto, pred], &labels(), 640).unwrap();
        assert_eq!(detections.len(), 1);
        assert_eq!(detections[0].label, 0);
    }

    #[test]
    fn text_matches_multiword_fixed_labels_and_clicks_reuse_cached_masks() {
        let encoded = encoded();
        let text = segment_text_for(&labels(), &encoded, "a fire hydrant, road").unwrap().unwrap();
        assert!(text.logits.iter().any(|v| *v > 0.0));
        assert!(segment_text_for(&labels(), &encoded, "street").unwrap().is_none());
        let clicks = [Click { x: 0.5, y: 0.5, positive: true }];
        assert!(select_clicks(&encoded, &clicks).unwrap().is_some());
        assert!(select_clicks(&encoded, &[Click { x: f32::NAN, y: 0.5, positive: true }]).is_err());
    }

    #[test]
    fn text_keeps_category_variants_when_the_model_changes_labels() {
        let labels: Vec<String> = ["person", "person taking a photo", "bag", "dog running"].into_iter().map(str::to_string).collect();
        let mut encoded = encoded();
        encoded.mask_channels = 2;
        encoded.prototypes = vec![-8.0; 2 * 4 * 4];
        encoded.prototypes[5] = 8.0;
        encoded.prototypes[16 + 10] = 8.0;
        encoded.detections = vec![
            Detection { label: 1, score: 0.9, bounds: [0.0, 0.0, 640.0, 640.0], coefficients: vec![1.0, 0.0] },
            Detection { label: 2, score: 0.9, bounds: [0.0, 0.0, 640.0, 640.0], coefficients: vec![0.0, 1.0] },
            Detection { label: 3, score: 0.9, bounds: [0.0, 0.0, 640.0, 640.0], coefficients: vec![1.0, 0.0] },
        ];
        let both = segment_text_for(&labels, &encoded, "person with bag").unwrap().unwrap();
        let bag = segment_text_for(&labels, &encoded, "bag").unwrap().unwrap();
        assert!(bag.logits.iter().any(|logit| *logit > 0.0));
        assert!(both.logits.iter().zip(&bag.logits).all(|(both, bag)| both >= bag));
        assert!(both.logits.iter().zip(&bag.logits).any(|(both, bag)| *both > 0.0 && *bag < 0.0));
        encoded.detections.retain(|detection| detection.label == 3);
        assert!(segment_text_for(&labels, &encoded, "person with bag").unwrap().is_none());
        assert!(segment_text_for(&labels, &encoded, "cat").unwrap().is_none());
    }

    #[test]
    fn descriptions_add_similar_compound_labels_to_existing_matches() {
        let labels: Vec<String> = ["man", "person with bag", "dog"].into_iter().map(str::to_string).collect();
        let mut encoded = encoded();
        encoded.mask_channels = 2;
        encoded.prototypes = vec![-8.0; 2 * 4 * 4];
        encoded.prototypes[5] = 8.0;
        encoded.prototypes[16 + 10] = 8.0;
        encoded.detections = vec![
            Detection { label: 0, score: 0.9, bounds: [0.0, 0.0, 640.0, 640.0], coefficients: vec![1.0, 0.0] },
            Detection { label: 1, score: 0.9, bounds: [0.0, 0.0, 640.0, 640.0], coefficients: vec![0.0, 1.0] },
        ];
        let man = segment_text_for(&labels, &encoded, "man").unwrap().unwrap();
        for description in ["man with bad", "man carring a bag", "man carrying a bag"] {
            let both = segment_text_for(&labels, &encoded, description).unwrap().unwrap();
            assert!(both.logits.iter().zip(&man.logits).all(|(both, man)| both >= man), "{description}");
            assert!(both.logits.iter().zip(&man.logits).any(|(both, man)| *both > 0.0 && *man < 0.0), "{description}");
        }
        assert!(segment_text_for(&labels, &encoded, &"x".repeat(MAX_DESCRIPTION_BYTES + 1)).is_err());
    }

    #[test]
    fn similar_descriptions_do_not_guess_between_distinct_labels() {
        let labels: Vec<Vec<String>> = ["person with bag", "person holding a bag", "person with bed"].iter().map(|label| words(label)).collect();
        let synonyms = synonyms().unwrap();
        assert!(similar_labels(&[words("man with bad")], &labels, &synonyms).is_empty());
        assert_eq!(similar_labels(&[words("man with bag")], &labels, &synonyms), HashSet::from([0, 1]));
        assert!(similar_labels(&[words("man carring a bad")], &labels, &synonyms).is_empty(), "more than one typo");
        assert_eq!(similar_labels(&[words("grey automobile")], &[words("gray car")], &synonyms), HashSet::from([0]));
    }

    #[test]
    fn synonym_dictionary_controls_matching_and_rejects_bad_rules() {
        let synonyms = parse_synonyms("generalize vehicle automobile\nequivalent with carrying\n").unwrap();
        let labels = vec![words("vehicle with bag")];
        assert_eq!(similar_labels(&[words("automobile carrying a bag")], &labels, &synonyms), HashSet::from([0]));
        assert!(similar_labels(&[words("vehicle with bag")], &[words("automobile with bag")], &synonyms).is_empty());
        assert!(parse_synonyms("equivalent with carrying\ngeneralize person carrying\n").is_err());
        assert!(parse_synonyms("unknown person man\n").is_err());
        assert!(parse_synonyms("").is_err());
    }

    #[test]
    fn preprocess_uses_the_requested_edge() {
        let (input, transform) = preprocess(&[255, 0, 0, 0, 255, 0], 2, 1, 1024).unwrap();
        assert_eq!(input.len(), 3 * 1024 * 1024);
        assert_eq!((transform.pad_x, transform.pad_y, transform.edge), (0, 256, 1024));
    }

    #[test]
    fn manifest_image_size_is_validated_and_accepts_the_image_side_alias() {
        let manifest = |size: usize| Manifest { format: SCHEMA.into(), version: 1, image_size: size, labels: vec!["person".into()] };
        assert!(validate_manifest(&manifest(640)).is_ok());
        assert!(validate_manifest(&manifest(1280)).is_ok());
        assert!(validate_manifest(&manifest(0)).is_err());
        assert!(validate_manifest(&manifest(MAX_IMAGE_SIZE + 1)).is_err());
        let json = format!(r#"{{"format":"{SCHEMA}","version":1,"image_side":1024,"labels":["person"]}}"#);
        assert_eq!(serde_json::from_str::<Manifest>(&json).unwrap().image_size, 1024);
    }

    #[test]
    fn cubic_sampling_is_exact_on_grid_points_and_preserves_constants() {
        let data: Vec<f32> = (0..16).map(|v| v as f32).collect();
        assert!((sample_cubic(&data, 4, 4, 2.0, 1.0).unwrap() - 6.0).abs() < 1e-5);
        assert!((sample_cubic(&[3.0; 16], 4, 4, 1.3, 2.7).unwrap() - 3.0).abs() < 1e-5);
        assert!(sample_cubic(&data, 4, 4, f32::NAN, 1.0).is_none());
    }

    #[test]
    fn box_test_applies_the_margin() {
        let bounds = [10.0, 10.0, 20.0, 20.0];
        assert!(inside_box(&bounds, 10.0 - BOX_MARGIN, 15.0));
        assert!(!inside_box(&bounds, 20.0 + BOX_MARGIN, 15.0));
        assert!(!inside_box(&bounds, 9.0 - BOX_MARGIN, 15.0));
    }
}
