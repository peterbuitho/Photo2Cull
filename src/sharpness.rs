use image::{GrayImage, Luma, RgbImage};
use imageproc::filter::laplacian_filter;

use crate::classify::FaceBox;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhotoMode {
    Landscape,
    Portrait,
    Object,
    Animal,
}

impl PhotoMode {
    pub const ALL: [PhotoMode; 4] = [
        PhotoMode::Landscape,
        PhotoMode::Portrait,
        PhotoMode::Object,
        PhotoMode::Animal,
    ];

    pub fn label(&self) -> &'static str {
        match self {
            PhotoMode::Landscape => "Landscape",
            PhotoMode::Portrait => "Portrait",
            PhotoMode::Object => "Object",
            PhotoMode::Animal => "Animal",
        }
    }

    /// Fraction of width/height kept (centered) when scoring; 1.0 = whole frame.
    ///
    /// Used when there's no detected subject box to score instead (see
    /// `score`): landscapes are scored edge-to-edge, while a centered/tighter
    /// crop stands in for "where the subject probably is" for
    /// portraits/objects/animals, so a deliberately blurred background
    /// doesn't tank the score.
    fn region_fraction(&self) -> f32 {
        match self {
            PhotoMode::Landscape => 1.0,
            PhotoMode::Object | PhotoMode::Animal => 0.6,
            PhotoMode::Portrait => 0.45,
        }
    }
}

/// How sharpness is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SharpnessMethod {
    /// A fixed crop per photo type (whole frame for Landscape, the centre
    /// for Object/Animal/Portrait) when no face/animal is found.
    FixedRegion,
    /// The sharpest tiles anywhere in the frame, regardless of type. Suits
    /// shallow depth of field (macro) and off-centre subjects, where the
    /// in-focus part is small and not necessarily in the middle.
    SharpestRegion,
    /// Native 1:1 subject/focus-crop perceptual quality via ARNIQA ONNX
    /// (CoreML Apple NPU/GPU on macOS, CUDA on NVIDIA, CPU fallback) +
    /// empty-sky flatness gate. Scores on a calibrated 0..100 scale.
    AiPerceptual,
    /// Two-stage CUDA pipeline: ARNIQA 1:1 on all photos + 7B VLM
    /// (DeQA-Score-Mix3 or OpenAI URL) referee on borderline/selected shots.
    /// Only available when running on a host with an NVIDIA CUDA GPU.
    AiPerceptualVlm,
}

impl SharpnessMethod {
    pub const ALL: [SharpnessMethod; 4] = [
        SharpnessMethod::FixedRegion,
        SharpnessMethod::SharpestRegion,
        SharpnessMethod::AiPerceptual,
        SharpnessMethod::AiPerceptualVlm,
    ];

    /// Methods available on the current machine (`AiPerceptualVlm` is only
    /// exposed when an NVIDIA CUDA GPU is detected).
    pub fn available() -> Vec<SharpnessMethod> {
        let mut list = vec![
            SharpnessMethod::FixedRegion,
            SharpnessMethod::SharpestRegion,
            SharpnessMethod::AiPerceptual,
        ];
        if crate::vlm::cuda_gpu_info().is_some() {
            list.push(SharpnessMethod::AiPerceptualVlm);
        }
        list
    }

    pub fn is_ai(&self) -> bool {
        matches!(
            self,
            SharpnessMethod::AiPerceptual | SharpnessMethod::AiPerceptualVlm
        )
    }

    pub fn uses_vlm(&self) -> bool {
        matches!(self, SharpnessMethod::AiPerceptualVlm)
    }

    pub fn default_cull_threshold(&self) -> f64 {
        if self.is_ai() { 38.0 } else { 32.0 }
    }

    /// Maps this method's raw score into the 0..=100 space used by Overall.
    pub fn normalize_for_overall(&self, raw: f64) -> f64 {
        if self.is_ai() {
            raw.clamp(0.0, 100.0)
        } else if raw <= 0.0 {
            0.0
        } else {
            100.0 * raw / (raw + 100.0)
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            SharpnessMethod::FixedRegion => "Fixed region",
            SharpnessMethod::SharpestRegion => "Sharpest region",
            SharpnessMethod::AiPerceptual => "AI Perceptual (ARNIQA 1:1)",
            SharpnessMethod::AiPerceptualVlm => "AI + 7B VLM (CUDA)",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            SharpnessMethod::FixedRegion => {
                "When no face or animal is found, scores a fixed crop chosen by photo type (whole frame for Landscape, centre otherwise)."
            }
            SharpnessMethod::SharpestRegion => {
                "When no face or animal is found, scores the sharpest tiles anywhere in the frame. Better for macro and off-centre subjects; scores run higher than Fixed region."
            }
            SharpnessMethod::AiPerceptual => {
                "Native 1:1 subject-crop perceptual blur scoring via ARNIQA ONNX (Apple CoreML NPU/GPU, NVIDIA CUDA, or CPU) with an empty-sky flatness gate. Scores 0-100."
            }
            SharpnessMethod::AiPerceptualVlm => {
                "CUDA-only two-stage pipeline: ARNIQA 1:1 scores all photos fast, then a 7B VLM (DeQA-Score-Mix3 or OpenAI endpoint) referees borderline shots."
            }
        }
    }
}

/// Tiles along the longer edge for [`SharpnessMethod::SharpestRegion`].
const TILE_GRID: u32 = 16;
/// Fraction of tiles (the sharpest ones) averaged into the score. Small
/// enough that a thin in-focus sliver dominates, large enough that one
/// high-contrast tile (a specular highlight, a hard edge) doesn't.
const TOP_TILE_FRACTION: f64 = 0.05;

fn center_crop(img: &GrayImage, fraction: f32) -> GrayImage {
    if fraction >= 1.0 {
        return img.clone();
    }
    let (w, h) = img.dimensions();
    let cw = ((w as f32) * fraction).round().max(1.0) as u32;
    let ch = ((h as f32) * fraction).round().max(1.0) as u32;
    let x = (w - cw) / 2;
    let y = (h - ch) / 2;
    image::imageops::crop_imm(img, x, y, cw, ch).to_image()
}

/// Crop around a detected subject box (a face or an animal), padded out to
/// ~1.7x its size (centered on the box) so the sample includes a bit of
/// surrounding context rather than just the tight rectangle, clamped to
/// the image bounds.
fn face_crop(img: &GrayImage, face: &FaceBox) -> GrayImage {
    let (iw, ih) = img.dimensions();
    if iw == 0 || ih == 0 {
        return GrayImage::new(0, 0);
    }
    let cx = (face.x1 + face.x2) / 2.0;
    let cy = (face.y1 + face.y2) / 2.0;
    let w = ((face.x2 - face.x1) * 1.7).max(1.0);
    let h = ((face.y2 - face.y1) * 1.7).max(1.0);

    let x = (cx - w / 2.0).clamp(0.0, iw as f32 - 1.0);
    let y = (cy - h / 2.0).clamp(0.0, ih as f32 - 1.0);
    let w = w.min(iw as f32 - x).max(1.0) as u32;
    let h = h.min(ih as f32 - y).max(1.0) as u32;
    image::imageops::crop_imm(img, x as u32, y as u32, w, h).to_image()
}

fn variance(values: impl Iterator<Item = i16> + Clone) -> f64 {
    let n = values.clone().count() as f64;
    if n == 0.0 {
        return 0.0;
    }
    let mean = values.clone().map(|v| v as f64).sum::<f64>() / n;
    values
        .map(|v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n
}

fn variance_of_laplacian(region: &GrayImage) -> f64 {
    if region.width() == 0 || region.height() == 0 {
        return 0.0;
    }
    let lap: image::ImageBuffer<Luma<i16>, Vec<i16>> = laplacian_filter(region);
    variance(lap.as_raw().iter().copied())
}

/// Mean Laplacian variance of the sharpest [`TOP_TILE_FRACTION`] of tiles,
/// computed from an existing full-frame Laplacian buffer.
fn sharpest_region_score_from_lap(lap: &image::ImageBuffer<Luma<i16>, Vec<i16>>) -> f64 {
    let (w, h) = lap.dimensions();
    if w == 0 || h == 0 {
        return 0.0;
    }
    let raw = lap.as_raw();
    let tile = (w.max(h) / TILE_GRID).max(8);
    if w < tile || h < tile {
        return variance(raw.iter().copied());
    }

    let mut tile_scores: Vec<f64> = Vec::new();
    for ty in (0..h).step_by(tile as usize) {
        for tx in (0..w).step_by(tile as usize) {
            let (x_end, y_end) = ((tx + tile).min(w), (ty + tile).min(h));
            // Skip thin leftover strips at the right/bottom edge.
            if x_end - tx < tile / 2 || y_end - ty < tile / 2 {
                continue;
            }
            let values = (ty..y_end).flat_map(|y| {
                let row = (y * w) as usize;
                raw[row + tx as usize..row + x_end as usize].iter().copied()
            });
            tile_scores.push(variance(values));
        }
    }
    if tile_scores.is_empty() {
        return variance(raw.iter().copied());
    }
    tile_scores.sort_by(|a, b| b.total_cmp(a));
    let k = ((tile_scores.len() as f64 * TOP_TILE_FRACTION).ceil() as usize).max(1);
    tile_scores[..k].iter().sum::<f64>() / k as f64
}

/// Mean Laplacian variance of the sharpest [`TOP_TILE_FRACTION`] of tiles.
/// The Laplacian is computed once over the whole frame, then variance is
/// taken per tile.
fn sharpest_region_score(gray: &GrayImage) -> f64 {
    if gray.width() == 0 || gray.height() == 0 {
        return 0.0;
    }
    let lap: image::ImageBuffer<Luma<i16>, Vec<i16>> = laplacian_filter(gray);
    sharpest_region_score_from_lap(&lap)
}

/// Variance-of-Laplacian sharpness score using a precomputed `GrayImage`
/// (and optional full-frame Laplacian buffer to avoid recomputing it).
pub(crate) fn score_gray(
    gray: &GrayImage,
    full_lap: Option<&image::ImageBuffer<Luma<i16>, Vec<i16>>>,
    mode: PhotoMode,
    subject: Option<&FaceBox>,
    method: SharpnessMethod,
) -> f64 {
    if let Some(b) = subject {
        return variance_of_laplacian(&face_crop(gray, b));
    }
    match method {
        SharpnessMethod::FixedRegion => match (mode, full_lap) {
            (PhotoMode::Landscape, Some(lap)) => {
                if lap.width() == 0 || lap.height() == 0 {
                    0.0
                } else {
                    variance(lap.as_raw().iter().copied())
                }
            }
            _ => variance_of_laplacian(&center_crop(gray, mode.region_fraction())),
        },
        SharpnessMethod::SharpestRegion
        | SharpnessMethod::AiPerceptual
        | SharpnessMethod::AiPerceptualVlm => match full_lap {
            Some(lap) => sharpest_region_score_from_lap(lap),
            None => sharpest_region_score(gray),
        },
    }
}

/// Variance-of-Laplacian sharpness score. Higher means sharper. If `subject`
/// is given (a face for Portrait, an animal for Animal), scores that box.
/// Otherwise scores per `method`: a centered crop sized per `mode`, or the
/// sharpest tiles anywhere in the frame.
pub fn score(
    rgb: &RgbImage,
    mode: PhotoMode,
    subject: Option<&FaceBox>,
    method: SharpnessMethod,
) -> f64 {
    let gray = image::imageops::grayscale(rgb);
    score_gray(&gray, None, mode, subject, method)
}

/// Variant of [`guess_landscape_or_object`] reusing a precomputed grayscale
/// image and full-frame Laplacian buffer.
pub(crate) fn guess_landscape_or_object_gray(
    gray: &GrayImage,
    full_lap: &image::ImageBuffer<Luma<i16>, Vec<i16>>,
) -> PhotoMode {
    if gray.width() == 0 || gray.height() == 0 {
        return PhotoMode::Landscape;
    }
    let full = variance(full_lap.as_raw().iter().copied());
    if full <= 1.0 {
        return PhotoMode::Landscape;
    }
    let center = variance_of_laplacian(&center_crop(gray, 0.5));
    if center / full > 1.6 {
        PhotoMode::Object
    } else {
        PhotoMode::Landscape
    }
}

/// When no face is found, guess Landscape vs Object from how uniform the
/// sharpness is across the frame. A single object shot with shallow depth
/// of field is much sharper in the center than at the edges; a landscape
/// (typically a small aperture, front-to-back focus) is comparatively
/// uniform. This is a coarse heuristic, not real scene classification.
pub fn guess_landscape_or_object(rgb: &RgbImage) -> PhotoMode {
    let gray = image::imageops::grayscale(rgb);
    if gray.width() == 0 || gray.height() == 0 {
        return PhotoMode::Landscape;
    }
    let full_lap = laplacian_filter(&gray);
    guess_landscape_or_object_gray(&gray, &full_lap)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat mid-gray frame with a small high-contrast checkerboard patch in
    /// the top-left corner: a stand-in for a tiny in-focus subject
    /// off-centre against a smooth (blurred) background.
    fn frame_with_corner_detail() -> RgbImage {
        RgbImage::from_fn(640, 480, |x, y| {
            if x < 80 && y < 80 && (x / 4 + y / 4) % 2 == 0 {
                image::Rgb([230, 230, 230])
            } else {
                image::Rgb([100, 100, 100])
            }
        })
    }

    #[test]
    fn sharpest_region_finds_off_centre_detail_the_center_crop_misses() {
        let img = frame_with_corner_detail();
        let fixed = score(&img, PhotoMode::Object, None, SharpnessMethod::FixedRegion);
        let sharpest = score(&img, PhotoMode::Object, None, SharpnessMethod::SharpestRegion);
        assert!(fixed < 1.0, "centre crop is flat, got {fixed}");
        assert!(sharpest > 100.0, "corner detail should register, got {sharpest}");
    }

    #[test]
    fn sharpest_region_stays_low_for_a_flat_frame() {
        let img = RgbImage::from_pixel(640, 480, image::Rgb([120, 120, 120]));
        let s = score(&img, PhotoMode::Landscape, None, SharpnessMethod::SharpestRegion);
        assert!(s < 1.0, "got {s}");
    }

    #[test]
    fn empty_image_with_subject_does_not_panic() {
        let img = RgbImage::new(0, 0);
        let box_ = FaceBox {
            x1: 0.0,
            y1: 0.0,
            x2: 10.0,
            y2: 10.0,
            score: 0.9,
        };
        assert_eq!(
            score(&img, PhotoMode::Portrait, Some(&box_), SharpnessMethod::FixedRegion),
            0.0
        );
    }
}
