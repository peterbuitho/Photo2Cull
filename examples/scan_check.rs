//! Diagnostic tool:
//!   `cargo run --example scan_check -- <folder>`
//!   `cargo run --example scan_check -- --ai <folder> [--limit N] [filter ...]`
use std::env;
use std::path::PathBuf;
use std::time::Instant;

use photo2cull::ai_blur;
use photo2cull::animal::{detect_main_animal, detect_main_foreground_subject};
use photo2cull::classify::detect_main_face;
use photo2cull::metrics::{self, Weights, overall_score};
use photo2cull::photo::{decode_photo, decode_photo_with_full, is_supported_photo};
use photo2cull::sharpness::{PhotoMode, SharpnessMethod, guess_landscape_or_object, score};

fn main() {
    let mut use_ai = false;
    let mut limit: Option<usize> = None;
    let mut folder: Option<String> = None;
    let mut filters: Vec<String> = Vec::new();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--ai" => use_ai = true,
            "--limit" => {
                limit = args.next().and_then(|v| v.parse().ok());
            }
            _ if folder.is_none() => folder = Some(arg),
            _ => filters.push(arg),
        }
    }
    let folder = folder.expect("usage: scan_check [--ai] <folder> [--limit N] [filter ...]");

    if use_ai {
        match ai_blur::arniqa_status() {
            Ok(backend) => println!("AI backend: {backend}"),
            Err(e) => panic!("AI backend unavailable: {e}"),
        }
    }

    let mut files: Vec<PathBuf> = std::fs::read_dir(&folder)
        .expect("read_dir failed")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            !name.starts_with("._") && is_supported_photo(p)
        })
        .filter(|p| {
            if filters.is_empty() {
                true
            } else {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                filters.iter().any(|f| name.contains(f.as_str()))
            }
        })
        .collect();
    files.sort();
    if let Some(n) = limit {
        files.truncate(n);
    }

    for path in files {
        let start = Instant::now();
        if use_ai {
            match decode_photo_with_full(&path, 1600) {
                Ok((full, img)) => {
                    let face = detect_main_face(&img);
                    let animal = if face.is_none() {
                        detect_main_animal(&img)
                    } else {
                        None
                    };
                    let fg = if let Some(a) = animal {
                        Some(a)
                    } else {
                        detect_main_foreground_subject(&img)
                    };
                    let (mode, subject) = if let Some(f) = face {
                        (PhotoMode::Portrait, Some(f))
                    } else if let Some(a) = animal {
                        (PhotoMode::Animal, Some(a))
                    } else {
                        (guess_landscape_or_object(&img), None)
                    };
                    let ai = ai_blur::score_photo(
                        &full,
                        &img,
                        face.as_ref(),
                        fg.as_ref(),
                        false,
                    )
                    .expect("ai scoring failed");
                    let lap_fixed = score(&img, mode, subject.as_ref(), SharpnessMethod::FixedRegion);
                    let m = metrics::compute_normalized(&img, ai.score_100, subject.as_ref());
                    let overall = overall_score(&m, &Weights::default());
                    println!(
                        "{}: OK {}x{} mode={:?} fg={} flat={} ai_1to1={:.1} lap_fixed={:.0} overall={:.0} ({:?})",
                        path.file_name().unwrap().to_string_lossy(),
                        full.width(),
                        full.height(),
                        mode,
                        fg.is_some(),
                        ai.is_flat,
                        ai.score_100,
                        lap_fixed,
                        overall,
                        start.elapsed()
                    );
                }
                Err(e) => println!("{}: ERR {e}", path.file_name().unwrap().to_string_lossy()),
            }
            continue;
        }

        match decode_photo(&path, 1600) {
            Ok(img) => {
                let (mode, subject) = if let Some(face) = detect_main_face(&img) {
                    (PhotoMode::Portrait, Some(face))
                } else if let Some(animal) = detect_main_animal(&img) {
                    (PhotoMode::Animal, Some(animal))
                } else {
                    (guess_landscape_or_object(&img), None)
                };
                let s = score(&img, mode, subject.as_ref(), SharpnessMethod::FixedRegion);
                let s_sharpest =
                    score(&img, mode, subject.as_ref(), SharpnessMethod::SharpestRegion);
                let m = metrics::compute(&img, s, subject.as_ref());
                let overall = overall_score(&m, &Weights::default());
                println!(
                    "{}: OK {}x{} mode={:?} subject={} score={:.0} sharpest_region={:.0} sharp={:.0} exp={:.0} contrast={:.0} color={:.0} comp={:.0} subj={} overall={:.0} ({:?})",
                    path.file_name().unwrap().to_string_lossy(),
                    img.width(),
                    img.height(),
                    mode,
                    subject.is_some(),
                    s,
                    s_sharpest,
                    m.sharpness,
                    m.exposure,
                    m.contrast,
                    m.color,
                    m.composition.unwrap_or(-1.0),
                    m.subject.map(|v| format!("{v:.0}")).unwrap_or_else(|| "-".to_string()),
                    overall,
                    start.elapsed()
                );
            }
            Err(e) => println!("{}: ERR {e}", path.file_name().unwrap().to_string_lossy()),
        }
    }
}
