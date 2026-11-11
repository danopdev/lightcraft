//! Enabled local AI mask backends, in loading priority order.

use std::path::Path;

struct Model {
    can_load: fn(&Path) -> bool,
}

static MODELS: &[Model] = &[
    #[cfg(feature = "yolo")]
    Model { can_load: lightcraft_segment::Yolo::can_load },
    #[cfg(feature = "sam")]
    Model { can_load: lightcraft_segment::Sam3::can_load },
];

pub(super) const AVAILABLE: bool = !MODELS.is_empty();

fn find(dir: &Path) -> Option<&'static Model> {
    MODELS.iter().find(|model| (model.can_load)(dir))
}

pub(super) fn can_load(dir: &Path) -> bool {
    find(dir).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn detection_uses_only_enabled_backends() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let root = std::env::temp_dir().join(format!("lc-mask-backends-{}-{nonce}", std::process::id()));
        let sam = root.join("sam");
        let yolo = root.join("yolo");
        fs::create_dir_all(&sam).unwrap();
        fs::create_dir_all(&yolo).unwrap();
        for name in ["model.safetensors", "vocab.json", "merges.txt"] {
            fs::write(sam.join(name), b"invalid").unwrap();
        }
        for name in ["model.onnx", "lightcraft-yolo.json"] {
            fs::write(yolo.join(name), b"invalid").unwrap();
        }

        for (dir, enabled) in [(&sam, cfg!(feature = "sam")), (&yolo, cfg!(feature = "yolo"))] {
            assert_eq!(can_load(dir), enabled);
            assert_eq!(super::super::Segmenter { dir: Some(dir.clone()), ..Default::default() }.installed(), enabled);
        }
        assert_eq!(super::super::Segmenter::AVAILABLE, cfg!(feature = "sam") || cfg!(feature = "yolo"));
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(all(feature = "sam", feature = "yolo"))]
    #[test]
    fn yolo_takes_priority_when_both_layouts_are_present() {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("lc-mask-priority-{}-{nonce}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for name in ["model.safetensors", "vocab.json", "merges.txt", "model.onnx", "lightcraft-yolo.json"] {
            fs::write(dir.join(name), b"invalid").unwrap();
        }
        assert!(crate::segment::worker::is_yolo_model(&dir));
        fs::remove_dir_all(dir).unwrap();
    }
}
