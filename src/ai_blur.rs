//! Native-resolution perceptual sharpness scoring using ARNIQA (ONNX via `ort`)
//! with Apple CoreML (NPU/GPU), NVIDIA CUDA, or CPU fallback, plus a fast
//! denoised-Tenengrad flatness gate to reject featureless sky/wall frames.

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use anyhow::Context;
use image::imageops::FilterType;
use image::{GrayImage, RgbImage};
use ndarray::Array4;
use ort::ep::ExecutionProvider as _;
use ort::session::Session;
use ort::value::TensorRef;

use crate::classify::FaceBox;

pub const CROP_SIZE: u32 = 384;
/// Minimum normalized denoised-Tenengrad structure energy required before
/// trusting NR-IQA; rejects empty sky / flat lens-cap frames that look
/// "distortion-free" to blind quality models.
pub const MIN_STRUCTURE_TENENGRAD_NORM: f64 = 0.15;
const MIN_CROP_SEPARATION_PX: f64 = 256.0;
const MAX_CROPS_PER_PHOTO: usize = 2;

#[derive(Debug, Clone)]
pub struct AiScore {
    /// Perceptual sharpness on a calibrated 0..=100 scale.
    pub score_100: f64,
    /// Native 1:1 crop that produced the winning score (reused by CUDA 7B VLM).
    pub best_crop: Option<RgbImage>,
    /// True when no candidate crop had enough structure to pass the flatness gate.
    pub is_flat: bool,
}

struct ArniqaEngine {
    session: Mutex<Session>,
    backend_label: &'static str,
}

static ENGINE: OnceLock<Result<ArniqaEngine, String>> = OnceLock::new();

pub fn default_arniqa_model_path() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(local_app_data) = std::env::var_os("LOCALAPPDATA") {
            return PathBuf::from(local_app_data)
                .join("photo2cull")
                .join("models")
                .join("arniqa.onnx");
        }
        if let Some(profile) = std::env::var_os("USERPROFILE") {
            return PathBuf::from(profile)
                .join(".cache")
                .join("photo2cull")
                .join("models")
                .join("arniqa.onnx");
        }
    }
    if let Some(xdg) = std::env::var_os("XDG_CACHE_HOME") {
        return PathBuf::from(xdg)
            .join("photo2cull")
            .join("models")
            .join("arniqa.onnx");
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home)
            .join(".cache")
            .join("photo2cull")
            .join("models")
            .join("arniqa.onnx");
    }
    PathBuf::from("assets").join("models").join("arniqa.onnx")
}

/// Locate `arniqa.onnx` across env override, executable neighbors, repo assets,
/// and the user cache directory.
pub fn find_arniqa_model() -> Option<PathBuf> {
    if let Some(env_path) = std::env::var_os("PHOTO2CULL_ARNIQA_ONNX") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }

    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("arniqa.onnx"));
        candidates.push(dir.join("models").join("arniqa.onnx"));
        // macOS .app bundle: Contents/MacOS/../Resources/arniqa.onnx
        candidates.push(dir.join("..").join("Resources").join("arniqa.onnx"));
    }
    candidates.push(PathBuf::from("assets").join("models").join("arniqa.onnx"));
    candidates.push(default_arniqa_model_path());

    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(target_os = "macos")]
fn coreml_cache_dir() -> PathBuf {
    default_arniqa_model_path()
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("coreml_cache")
}

fn init_engine() -> Result<ArniqaEngine, String> {
    let model_path = find_arniqa_model().ok_or_else(|| {
        format!(
            "ARNIQA ONNX model not found at {}. Run `python3 scripts/export_arniqa_onnx.py` to generate it.",
            default_arniqa_model_path().display()
        )
    })?;

    let env = ort::init()
        .with_name("photo2cull")
        .build()
        .map_err(|e| format!("failed to initialize ONNX Runtime: {e}"))?;

    #[cfg(target_os = "macos")]
    {
        let cache_dir = coreml_cache_dir();
        let _ = std::fs::create_dir_all(&cache_dir);
        let mut builder = Session::builder(&env)
            .map_err(|e| format!("failed to create ORT session builder: {e}"))?;
        let ep = ort::ep::CoreML::default()
            .with_model_format(ort::ep::coreml::ModelFormat::MLProgram)
            .with_compute_units(ort::ep::coreml::ComputeUnits::All)
            .with_model_cache_dir(cache_dir.to_string_lossy());
        if ep.register(&mut builder).is_ok()
            && let Ok(session) = builder.commit_from_file(&model_path)
        {
            return Ok(ArniqaEngine {
                session: Mutex::new(session),
                backend_label: "CoreML (Apple NPU/GPU)",
            });
        }
    }

    #[cfg(not(target_os = "macos"))]
    {
        if let Ok(mut builder) = Session::builder(&env) {
            let ep = ort::ep::CUDA::default();
            if ep.register(&mut builder).is_ok()
                && let Ok(session) = builder.commit_from_file(&model_path)
            {
                return Ok(ArniqaEngine {
                    session: Mutex::new(session),
                    backend_label: "CUDA GPU",
                });
            }
        }
    }

    let session = Session::builder(&env)
        .and_then(|mut b| b.commit_from_file(&model_path))
        .map_err(|e| format!("failed to load {}: {e}", model_path.display()))?;
    Ok(ArniqaEngine {
        session: Mutex::new(session),
        backend_label: "CPU",
    })
}

fn engine() -> Result<&'static ArniqaEngine, String> {
    match ENGINE.get_or_init(init_engine) {
        Ok(e) => Ok(e),
        Err(msg) => Err(msg.clone()),
    }
}

/// Returns the active ARNIQA execution backend label if initialized/available,
/// or a human-readable setup message if `arniqa.onnx` is missing or broken.
pub fn arniqa_status() -> Result<&'static str, String> {
    if find_arniqa_model().is_none() {
        return Err(format!(
            "Missing arniqa.onnx (run `python3 scripts/export_arniqa_onnx.py` -> {})",
            default_arniqa_model_path().display()
        ));
    }
    engine().map(|e| e.backend_label)
}

/// Apply 3x3 binomial smoothing `[1,2,1; 2,4,2; 1,2,1]/16` to suppress
/// high-ISO sensor grain before gradient structure checks.
fn smooth_3x3(gray: &GrayImage) -> Vec<f32> {
    let (w, h) = (gray.width() as usize, gray.height() as usize);
    let raw = gray.as_raw();
    let mut out = vec![0.0_f32; w * h];
    if w == 0 || h == 0 {
        return out;
    }
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let sum = raw[ym * w + xm] as f32
                + 2.0 * raw[ym * w + x] as f32
                + raw[ym * w + xp] as f32
                + 2.0 * raw[y * w + xm] as f32
                + 4.0 * raw[y * w + x] as f32
                + 2.0 * raw[y * w + xp] as f32
                + raw[yp * w + xm] as f32
                + 2.0 * raw[yp * w + x] as f32
                + raw[yp * w + xp] as f32;
            out[y * w + x] = sum / 16.0;
        }
    }
    out
}

/// Contrast-normalized denoised Tenengrad energy on a crop.
/// Flat/empty-sky regions typically score `< 0.15`; real focused edges score `>= 0.25`.
pub fn tenengrad_norm(crop: &RgbImage) -> f64 {
    let (w, h) = (crop.width() as usize, crop.height() as usize);
    if w < 3 || h < 3 {
        return 0.0;
    }
    let gray = image::imageops::grayscale(crop);
    let sm = smooth_3x3(&gray);

    let n = sm.len() as f64;
    let mean = sm.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = sm
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt() + 8.0;

    let mut sum_mag = 0.0_f64;
    let mut count = 0_usize;
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let tl = sm[(y - 1) * w + (x - 1)] as f64;
            let tc = sm[(y - 1) * w + x] as f64;
            let tr = sm[(y - 1) * w + (x + 1)] as f64;
            let ml = sm[y * w + (x - 1)] as f64;
            let mr = sm[y * w + (x + 1)] as f64;
            let bl = sm[(y + 1) * w + (x - 1)] as f64;
            let bc = sm[(y + 1) * w + x] as f64;
            let br = sm[(y + 1) * w + (x + 1)] as f64;

            let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            sum_mag += gx * gx + gy * gy;
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    (sum_mag / count as f64) / (std * std)
}

fn crop_384_at(full: &RgbImage, cx: f64, cy: f64) -> RgbImage {
    let (w, h) = full.dimensions();
    if w == 0 || h == 0 {
        return RgbImage::new(CROP_SIZE, CROP_SIZE);
    }
    if w < CROP_SIZE || h < CROP_SIZE {
        let cw = w.min(CROP_SIZE);
        let ch = h.min(CROP_SIZE);
        let x0 = ((cx - cw as f64 / 2.0).round() as i64).clamp(0, (w - cw) as i64) as u32;
        let y0 = ((cy - ch as f64 / 2.0).round() as i64).clamp(0, (h - ch) as i64) as u32;
        let sub = image::imageops::crop_imm(full, x0, y0, cw, ch).to_image();
        return image::imageops::resize(&sub, CROP_SIZE, CROP_SIZE, FilterType::Triangle);
    }

    let half = CROP_SIZE as f64 / 2.0;
    let x0 = ((cx - half).round() as i64).clamp(0, (w - CROP_SIZE) as i64) as u32;
    let y0 = ((cy - half).round() as i64).clamp(0, (h - CROP_SIZE) as i64) as u32;
    image::imageops::crop_imm(full, x0, y0, CROP_SIZE, CROP_SIZE).to_image()
}

/// Returns true if a detected face is a tiny bystander next to a much larger
/// foreground subject (e.g. a spectator face in an airshow/street shot).
fn is_tiny_bystander_face(face: &FaceBox, subject: Option<&FaceBox>, proxy_w: u32, proxy_h: u32) -> bool {
    let Some(subj) = subject else {
        return false;
    };
    let frame_area = (proxy_w as f32 * proxy_h as f32).max(1.0);
    let face_area = (face.x2 - face.x1).max(0.0) * (face.y2 - face.y1).max(0.0);
    let subj_area = (subj.x2 - subj.x1).max(0.0) * (subj.y2 - subj.y1).max(0.0);
    subj_area > face_area * 8.0 && face_area < frame_area * 0.015
}

fn far_enough(candidate: (f64, f64), chosen: &[(f64, f64)], min_dist: f64) -> bool {
    chosen.iter().all(|&(cx, cy)| {
        let dx = candidate.0 - cx;
        let dy = candidate.1 - cy;
        (dx * dx + dy * dy).sqrt() >= min_dist
    })
}

/// Extract 1..=3 native 1:1 `384x384` crops targeting the photo's real subject
/// (eye-line for faces, foreground subject + top denoised-Sobel tiles otherwise).
pub fn extract_focus_crops(
    full: &RgbImage,
    proxy: &RgbImage,
    face: Option<&FaceBox>,
    subject: Option<&FaceBox>,
) -> Vec<RgbImage> {
    let (fw, fh) = full.dimensions();
    let (pw, ph) = proxy.dimensions();
    if fw == 0 || fh == 0 || pw == 0 || ph == 0 {
        return Vec::new();
    }

    let scale_x = fw as f64 / pw as f64;
    let scale_y = fh as f64 / ph as f64;

    if let Some(f) = face
        && !is_tiny_bystander_face(f, subject, pw, ph)
    {
        let cx = ((f.x1 + f.x2) as f64 * 0.5) * scale_x;
        let cy = (f.y1 as f64 + (f.y2 - f.y1) as f64 * 0.35) * scale_y;
        return vec![crop_384_at(full, cx, cy)];
    }

    // Build <=800px grayscale denoised-Sobel energy map to locate real texture.
    let g_max = 800_u32;
    let (gw, gh) = if pw.max(ph) > g_max {
        let s = g_max as f64 / pw.max(ph) as f64;
        (
            ((pw as f64 * s).round() as u32).max(24),
            ((ph as f64 * s).round() as u32).max(24),
        )
    } else {
        (pw.max(24), ph.max(24))
    };
    let small_rgb = if gw != pw || gh != ph {
        image::imageops::resize(proxy, gw, gh, FilterType::Triangle)
    } else {
        proxy.clone()
    };
    let gray = image::imageops::grayscale(&small_rgb);
    let sm = smooth_3x3(&gray);
    let (gw_u, gh_u) = (gw as usize, gh as usize);
    let mut mag = vec![0.0_f64; gw_u * gh_u];
    for y in 1..gh_u - 1 {
        for x in 1..gw_u - 1 {
            let gx = (sm[(y - 1) * gw_u + (x + 1)] + 2.0 * sm[y * gw_u + (x + 1)] + sm[(y + 1) * gw_u + (x + 1)]
                - sm[(y - 1) * gw_u + (x - 1)]
                - 2.0 * sm[y * gw_u + (x - 1)]
                - sm[(y + 1) * gw_u + (x - 1)]) as f64;
            let gy = (sm[(y + 1) * gw_u + (x - 1)] + 2.0 * sm[(y + 1) * gw_u + x] + sm[(y + 1) * gw_u + (x + 1)]
                - sm[(y - 1) * gw_u + (x - 1)]
                - 2.0 * sm[(y - 1) * gw_u + x]
                - sm[(y - 1) * gw_u + (x + 1)]) as f64;
            mag[y * gw_u + x] = gx * gx + gy * gy;
        }
    }

    let tw = (gw_u / 12).max(12).min(gw_u);
    let th = (gh_u / 8).max(12).min(gh_u);
    let step_x = (tw / 2).max(4);
    let step_y = (th / 2).max(4);

    let g_to_proxy_x = pw as f64 / gw as f64;
    let g_to_proxy_y = ph as f64 / gh as f64;

    struct TileCand {
        score: f64,
        full_cx: f64,
        full_cy: f64,
        in_subject: bool,
    }

    let mut tiles = Vec::new();
    let mut ty = 0;
    while ty + th <= gh_u {
        let mut tx = 0;
        while tx + tw <= gw_u {
            let mut sum = 0.0_f64;
            for y in ty..ty + th {
                let row = y * gw_u;
                sum += mag[row + tx..row + tx + tw].iter().sum::<f64>();
            }
            let mean = sum / (tw * th) as f64;
            let gcx = tx as f64 + tw as f64 * 0.5;
            let gcy = ty as f64 + th as f64 * 0.5;
            let dx = (gcx / gw as f64) - 0.5;
            let dy = (gcy / gh as f64) - 0.5;
            let prior = 1.0 - 0.3 * (dx * dx + dy * dy);
            let px = gcx * g_to_proxy_x;
            let py = gcy * g_to_proxy_y;
            let in_subject = subject.is_some_and(|s| {
                let pad_w = (s.x2 - s.x1) as f64 * 0.1;
                let pad_h = (s.y2 - s.y1) as f64 * 0.1;
                px >= s.x1 as f64 - pad_w
                    && px <= s.x2 as f64 + pad_w
                    && py >= s.y1 as f64 - pad_h
                    && py <= s.y2 as f64 + pad_h
            });
            tiles.push(TileCand {
                score: mean * prior,
                full_cx: px * scale_x,
                full_cy: py * scale_y,
                in_subject,
            });
            tx += step_x;
        }
        ty += step_y;
    }
    tiles.sort_by(|a, b| b.score.total_cmp(&a.score));

    let mut centers: Vec<(f64, f64)> = Vec::new();
    let subject_area_frac = subject
        .map(|s| {
            let area = (s.x2 - s.x1).max(0.0) as f64 * (s.y2 - s.y1).max(0.0) as f64;
            area / (pw as f64 * ph as f64).max(1.0)
        })
        .unwrap_or(0.0);
    let subject_tiles: Vec<&TileCand> = if subject.is_some() {
        tiles.iter().filter(|t| t.in_subject).collect()
    } else {
        Vec::new()
    };

    if let Some(s) = subject
        && !subject_tiles.is_empty()
    {
        if subject_area_frac < 0.20 {
            centers.push((subject_tiles[0].full_cx, subject_tiles[0].full_cy));
        } else {
            let core_cx = ((s.x1 + s.x2) as f64 * 0.5) * scale_x;
            let core_cy = (s.y1 as f64 + (s.y2 - s.y1) as f64 * 0.45) * scale_y;
            centers.push((core_cx, core_cy));
            let top = subject_tiles[0];
            if far_enough((top.full_cx, top.full_cy), &centers, MIN_CROP_SEPARATION_PX) {
                centers.push((top.full_cx, top.full_cy));
            }
        }
    } else if !tiles.is_empty() {
        let min_score = tiles[0].score * 0.35;
        for t in &tiles {
            if centers.len() >= MAX_CROPS_PER_PHOTO {
                break;
            }
            if t.score >= min_score
                && far_enough((t.full_cx, t.full_cy), &centers, MIN_CROP_SEPARATION_PX)
            {
                centers.push((t.full_cx, t.full_cy));
            }
        }
    }
    if centers.is_empty() {
        centers.push((fw as f64 * 0.5, fh as f64 * 0.5));
    }

    centers
        .into_iter()
        .map(|(cx, cy)| crop_384_at(full, cx, cy))
        .collect()
}

fn run_arniqa_crop(engine: &ArniqaEngine, crop: &RgbImage) -> anyhow::Result<f64> {
    let crop = if crop.width() != CROP_SIZE || crop.height() != CROP_SIZE {
        std::borrow::Cow::Owned(image::imageops::resize(
            crop,
            CROP_SIZE,
            CROP_SIZE,
            FilterType::Triangle,
        ))
    } else {
        std::borrow::Cow::Borrowed(crop)
    };

    let input = Array4::from_shape_fn((1, 3, CROP_SIZE as usize, CROP_SIZE as usize), |(_, c, y, x)| {
        crop.get_pixel(x as u32, y as u32)[c] as f32 / 255.0
    });
    let tensor = TensorRef::from_array_view(&input)?;
    let mut guard = engine
        .session
        .lock()
        .map_err(|_| anyhow::anyhow!("ARNIQA session mutex poisoned"))?;
    let outputs = guard.run(ort::inputs![tensor])?;
    let (_, slice) = outputs[0].try_extract_tensor::<f32>()?;
    let raw = *slice.first().context("ARNIQA produced an empty output tensor")? as f64;
    Ok((raw * 100.0).clamp(0.0, 100.0))
}

/// Score a photo at native 1:1 resolution using ARNIQA ONNX + the flatness gate.
/// Returns `Ok(AiScore { score_100: 0.0, is_flat: true, .. })` without running
/// ONNX if no extracted crop contains sufficient edge structure.
pub fn score_photo(
    full: &RgbImage,
    proxy: &RgbImage,
    face: Option<&FaceBox>,
    subject: Option<&FaceBox>,
    keep_best_crop: bool,
) -> anyhow::Result<AiScore> {
    let eng = engine().map_err(anyhow::Error::msg)?;
    let crops = extract_focus_crops(full, proxy, face, subject);
    let non_flat: Vec<RgbImage> = crops
        .into_iter()
        .filter(|c| tenengrad_norm(c) >= MIN_STRUCTURE_TENENGRAD_NORM)
        .collect();

    if non_flat.is_empty() {
        return Ok(AiScore {
            score_100: 0.0,
            best_crop: None,
            is_flat: true,
        });
    }

    let mut best_score = -1.0_f64;
    let mut best_crop: Option<RgbImage> = None;
    for crop in non_flat {
        let s = run_arniqa_crop(eng, &crop)?;
        if s > best_score {
            best_score = s;
            if keep_best_crop {
                best_crop = Some(crop);
            }
        }
    }

    Ok(AiScore {
        score_100: best_score.clamp(0.0, 100.0),
        best_crop,
        is_flat: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flatness_gate_rejects_empty_and_accepts_sharp_edges() {
        let flat = RgbImage::from_pixel(384, 384, image::Rgb([115, 145, 190]));
        assert!(
            tenengrad_norm(&flat) < MIN_STRUCTURE_TENENGRAD_NORM,
            "flat sky should fail structure gate"
        );

        let sharp = RgbImage::from_fn(384, 384, |x, y| {
            if (x / 6 + y / 6) % 2 == 0 {
                image::Rgb([230, 230, 230])
            } else {
                image::Rgb([40, 40, 40])
            }
        });
        assert!(
            tenengrad_norm(&sharp) >= MIN_STRUCTURE_TENENGRAD_NORM,
            "sharp checkerboard must pass structure gate"
        );
    }

    #[test]
    fn extract_focus_crops_enforces_crowd_face_guard() {
        let full = RgbImage::from_fn(1200, 800, |x, y| {
            if (600..900).contains(&x) && (200..500).contains(&y) && (x / 4 + y / 4) % 2 == 0 {
                image::Rgb([240, 240, 240])
            } else {
                image::Rgb([100, 100, 100])
            }
        });
        let proxy = image::imageops::resize(&full, 600, 400, FilterType::Triangle);
        // Tiny face in bottom-left crowd (<1.5% of frame), huge jet subject (>8x face).
        let tiny_face = FaceBox {
            x1: 20.0,
            y1: 350.0,
            x2: 40.0,
            y2: 375.0,
            score: 0.9,
        };
        let big_jet = FaceBox {
            x1: 280.0,
            y1: 90.0,
            x2: 480.0,
            y2: 260.0,
            score: 0.95,
        };
        assert!(is_tiny_bystander_face(&tiny_face, Some(&big_jet), 600, 400));
        let crops = extract_focus_crops(&full, &proxy, Some(&tiny_face), Some(&big_jet));
        assert!(!crops.is_empty());
        // Should land on the high-structure jet rather than the flat bottom-left face.
        assert!(crops.iter().any(|c| tenengrad_norm(c) >= MIN_STRUCTURE_TENENGRAD_NORM));
    }

    #[test]
    fn extract_focus_crops_returns_spatially_distinct_patches() {
        // Two sharp patches far apart in a 1600x1000 image.
        let full = RgbImage::from_fn(1600, 1000, |x, y| {
            let patch_a = (150..250).contains(&x) && (200..300).contains(&y);
            let patch_b = (1200..1320).contains(&x) && (650..770).contains(&y);
            if (patch_a || patch_b) && (x / 4 + y / 4) % 2 == 0 {
                image::Rgb([235, 235, 235])
            } else {
                image::Rgb([90, 90, 90])
            }
        });
        let proxy = image::imageops::resize(&full, 800, 500, FilterType::Triangle);
        let crops = extract_focus_crops(&full, &proxy, None, None);
        assert!(crops.len() >= 2 && crops.len() <= MAX_CROPS_PER_PHOTO);
        let sharp_count = crops
            .iter()
            .filter(|c| tenengrad_norm(c) >= MIN_STRUCTURE_TENENGRAD_NORM)
            .count();
        assert!(sharp_count >= 2, "expected both separated patches to be sampled");
    }

    #[test]
    fn extract_focus_crops_stays_inside_subject_when_subject_has_structure() {
        // Strong checkerboard inside subject on left; even stronger distraction on far right.
        let full = RgbImage::from_fn(1600, 1000, |x, y| {
            let in_subj = (160..320).contains(&x) && (360..520).contains(&y);
            let outside = (1200..1450).contains(&x) && (360..600).contains(&y);
            if in_subj && (x / 6 + y / 6) % 2 == 0 {
                image::Rgb([200, 200, 200])
            } else if outside && (x / 4 + y / 4) % 2 == 0 {
                image::Rgb([250, 250, 250])
            } else {
                image::Rgb([90, 90, 90])
            }
        });
        let proxy = image::imageops::resize(&full, 800, 500, FilterType::Triangle);
        let subj = FaceBox {
            x1: 70.0,
            y1: 170.0,
            x2: 170.0,
            y2: 270.0,
            score: 0.9,
        };
        let crops = extract_focus_crops(&full, &proxy, None, Some(&subj));
        assert_eq!(crops.len(), 1, "should not sample outside-subject distraction");
        // Verify crop came from the left subject (intensity max <= 205, not 250 from far right).
        let max_px = crops[0].pixels().map(|p| p[0]).max().unwrap_or(0);
        assert!(max_px <= 210, "expected crop from subject only, got max pixel {max_px}");
    }

    #[test]
    fn live_arniqa_onnx_smoke_test_if_model_present() {
        if find_arniqa_model().is_none() {
            return;
        }
        let sharp = RgbImage::from_fn(600, 600, |x, y| {
            if (x / 6 + y / 6) % 2 == 0 {
                image::Rgb([220, 220, 220])
            } else {
                image::Rgb([40, 40, 40])
            }
        });
        let flat = RgbImage::from_pixel(600, 600, image::Rgb([120, 150, 190]));
        let res_flat = score_photo(&flat, &flat, None, None, false).unwrap();
        assert!(res_flat.is_flat && res_flat.score_100 == 0.0);

        let res_sharp = score_photo(&sharp, &sharp, None, None, true).unwrap();
        assert!(!res_sharp.is_flat);
        assert!(res_sharp.score_100 > 10.0 && res_sharp.score_100 <= 100.0);
        assert!(res_sharp.best_crop.is_some());
    }
}
