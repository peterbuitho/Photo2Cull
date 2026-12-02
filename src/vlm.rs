//! Strictly CUDA-gated 7B VLM quality referee (`DeQA-Score-Mix3` via Python
//! sidecar by default, plus optional OpenAI-compatible HTTP endpoint).
//!
//! Never activates on macOS or CPU-only hosts.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use base64::Engine as _;
use image::RgbImage;
use image::codecs::jpeg::JpegEncoder;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VlmBackendKind {
    DeQaSidecar,
    OpenAiCompatible,
}

impl VlmBackendKind {
    pub const ALL: [VlmBackendKind; 2] =
        [VlmBackendKind::DeQaSidecar, VlmBackendKind::OpenAiCompatible];

    pub fn label(&self) -> &'static str {
        match self {
            VlmBackendKind::DeQaSidecar => "DeQA-Score 7B (CUDA)",
            VlmBackendKind::OpenAiCompatible => "OpenAI URL (CUDA)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VlmScope {
    BorderlineOnly,
    AllNonFlat,
}

impl VlmScope {
    pub const ALL: [VlmScope; 2] = [VlmScope::BorderlineOnly, VlmScope::AllNonFlat];

    pub fn label(&self) -> &'static str {
        match self {
            VlmScope::BorderlineOnly => "Borderline (32-56)",
            VlmScope::AllNonFlat => "All non-flat",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct VlmConfig {
    pub backend: VlmBackendKind,
    pub scope: VlmScope,
    pub python_bin: String,
    pub openai_url: String,
    pub openai_model: String,
    pub openai_api_key: String,
    pub borderline_low: f64,
    pub borderline_high: f64,
}

impl Default for VlmConfig {
    fn default() -> Self {
        Self {
            backend: VlmBackendKind::DeQaSidecar,
            scope: VlmScope::BorderlineOnly,
            python_bin: "python3".to_string(),
            openai_url: "http://127.0.0.1:11434/v1/chat/completions".to_string(),
            openai_model: "qwen2.5vl:7b".to_string(),
            openai_api_key: String::new(),
            borderline_low: 32.0,
            borderline_high: 56.0,
        }
    }
}

impl VlmConfig {
    pub fn should_evaluate(&self, arniqa_score: f64, is_flat: bool) -> bool {
        if is_flat {
            return false;
        }
        match self.scope {
            VlmScope::AllNonFlat => true,
            VlmScope::BorderlineOnly => {
                arniqa_score >= self.borderline_low && arniqa_score <= self.borderline_high
            }
        }
    }
}

static CUDA_INFO: OnceLock<Option<String>> = OnceLock::new();

/// Returns `Some("<GPU name, VRAM>")` only when running on a non-macOS host
/// with an NVIDIA CUDA GPU visible to `nvidia-smi`. Always `None` on macOS
/// (unless `PHOTO2CULL_FORCE_CUDA_VLM=1` is set explicitly for testing).
pub fn cuda_gpu_info() -> Option<&'static str> {
    CUDA_INFO
        .get_or_init(|| {
            if std::env::var("PHOTO2CULL_FORCE_CUDA_VLM").as_deref() == Ok("1") {
                return Some("Forced CUDA Dev Mode".to_string());
            }
            if cfg!(target_os = "macos") {
                return None;
            }
            let out = Command::new("nvidia-smi")
                .args(["--query-gpu=name,memory.total", "--format=csv,noheader"])
                .output()
                .ok()?;
            if !out.status.success() {
                return None;
            }
            let first = String::from_utf8_lossy(&out.stdout)
                .lines()
                .next()?
                .trim()
                .to_string();
            if first.is_empty() {
                None
            } else {
                Some(first)
            }
        })
        .as_deref()
}

pub fn blend_arniqa_and_vlm(arniqa_100: f64, vlm_100: f64) -> f64 {
    (0.5 * arniqa_100 + 0.5 * vlm_100).clamp(0.0, 100.0)
}

pub fn find_vlm_worker_script() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("PHOTO2CULL_VLM_SCRIPT") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("scripts").join("vlm_worker.py"));
        candidates.push(dir.join("vlm_worker.py"));
    }
    candidates.push(PathBuf::from("scripts").join("vlm_worker.py"));
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".cache")
                .join("photo2cull")
                .join("scripts")
                .join("vlm_worker.py"),
        );
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[derive(Deserialize)]
struct SidecarReady {
    ready: Option<bool>,
    error: Option<String>,
}

#[derive(Serialize)]
struct SidecarRequest<'a> {
    id: &'a str,
    crop_path: &'a str,
    full_path: &'a str,
}

#[derive(Deserialize)]
struct SidecarResponse {
    score_100: Option<f64>,
    error: Option<String>,
}

struct SidecarProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    temp_dir: PathBuf,
    counter: AtomicUsize,
}

impl SidecarProcess {
    fn spawn(python_bin: &str) -> anyhow::Result<Self> {
        let script = find_vlm_worker_script().ok_or_else(|| {
            anyhow::anyhow!(
                "scripts/vlm_worker.py not found (set PHOTO2CULL_VLM_SCRIPT or run from repo root)"
            )
        })?;
        let temp_dir = std::env::temp_dir().join(format!("photo2cull-vlm-{}", std::process::id()));
        std::fs::create_dir_all(&temp_dir)?;

        let mut child = Command::new(python_bin)
            .arg(&script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| anyhow::anyhow!("failed to start {python_bin} {}: {e}", script.display()))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| anyhow::anyhow!("failed to open VLM sidecar stdin"))?;
        let stdout_raw = child
            .stdout
            .take()
            .ok_or_else(|| anyhow::anyhow!("failed to open VLM sidecar stdout"))?;
        let mut stdout = BufReader::new(stdout_raw);

        let mut line = String::new();
        let n = stdout.read_line(&mut line)?;
        if n == 0 {
            let _ = child.kill();
            let _ = std::fs::remove_dir_all(&temp_dir);
            anyhow::bail!("DeQA-Score CUDA worker exited before ready handshake");
        }
        let ready: SidecarReady = serde_json::from_str(line.trim()).map_err(|e| {
            anyhow::anyhow!("invalid handshake from VLM worker ({}): {e}", line.trim())
        })?;
        if let Some(err) = ready.error {
            let _ = child.kill();
            let _ = std::fs::remove_dir_all(&temp_dir);
            anyhow::bail!("VLM worker failed to initialize: {err}");
        }
        if ready.ready != Some(true) {
            let _ = child.kill();
            let _ = std::fs::remove_dir_all(&temp_dir);
            anyhow::bail!("unexpected VLM worker handshake: {}", line.trim());
        }

        Ok(Self {
            child,
            stdin,
            stdout,
            temp_dir,
            counter: AtomicUsize::new(0),
        })
    }

    fn score(&mut self, crop: &RgbImage, full_512: &RgbImage) -> anyhow::Result<f64> {
        let idx = self.counter.fetch_add(1, Ordering::Relaxed);
        let crop_path = self.temp_dir.join(format!("crop_{idx}.png"));
        let full_path = self.temp_dir.join(format!("full_{idx}.png"));
        crop.save(&crop_path)?;
        full_512.save(&full_path)?;

        let req = SidecarRequest {
            id: &idx.to_string(),
            crop_path: &crop_path.to_string_lossy(),
            full_path: &full_path.to_string_lossy(),
        };
        let payload = serde_json::to_string(&req)?;
        writeln!(self.stdin, "{payload}")?;
        self.stdin.flush()?;

        let mut line = String::new();
        let n = self.stdout.read_line(&mut line)?;
        let _ = std::fs::remove_file(&crop_path);
        let _ = std::fs::remove_file(&full_path);

        if n == 0 {
            anyhow::bail!("DeQA-Score CUDA worker terminated unexpectedly");
        }
        let resp: SidecarResponse = serde_json::from_str(line.trim())
            .map_err(|e| anyhow::anyhow!("bad JSON from VLM worker ({}): {e}", line.trim()))?;
        if let Some(err) = resp.error {
            anyhow::bail!("VLM scoring error: {err}");
        }
        resp.score_100
            .map(|s| s.clamp(0.0, 100.0))
            .ok_or_else(|| anyhow::anyhow!("VLM worker response missing score_100"))
    }
}

impl Drop for SidecarProcess {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "{{\"cmd\":\"quit\"}}");
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.temp_dir);
    }
}

enum SessionInner {
    Sidecar(SidecarProcess),
    OpenAi { agent: ureq::Agent, config: VlmConfig },
}

pub struct VlmSession {
    inner: SessionInner,
}

impl VlmSession {
    pub fn open(config: &VlmConfig) -> anyhow::Result<Self> {
        if cuda_gpu_info().is_none() {
            anyhow::bail!("7B VLM sharpness mode requires an NVIDIA CUDA GPU");
        }
        match config.backend {
            VlmBackendKind::DeQaSidecar => {
                Ok(Self {
                    inner: SessionInner::Sidecar(SidecarProcess::spawn(&config.python_bin)?),
                })
            }
            VlmBackendKind::OpenAiCompatible => {
                let cfg = ureq::Agent::config_builder()
                    .timeout_global(Some(Duration::from_secs(90)))
                    .build();
                Ok(Self {
                    inner: SessionInner::OpenAi {
                        agent: cfg.new_agent(),
                        config: config.clone(),
                    },
                })
            }
        }
    }

    pub fn score(&mut self, crop: &RgbImage, full_512: &RgbImage) -> anyhow::Result<f64> {
        match &mut self.inner {
            SessionInner::Sidecar(proc_) => proc_.score(crop, full_512),
            SessionInner::OpenAi { agent, config } => score_openai(agent, config, crop, full_512),
        }
    }
}

fn encode_jpeg_data_url(img: &RgbImage) -> anyhow::Result<String> {
    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, 92);
    enc.encode_image(img)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(buf);
    Ok(format!("data:image/jpeg;base64,{b64}"))
}

#[derive(Serialize)]
struct OpenAiRequest<'a> {
    model: &'a str,
    temperature: f32,
    messages: Vec<OpenAiMessage>,
}

#[derive(Serialize)]
struct OpenAiMessage {
    role: &'static str,
    content: Vec<OpenAiPart>,
}

#[derive(Serialize)]
#[serde(tag = "type")]
enum OpenAiPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: OpenAiImageUrl },
}

#[derive(Serialize)]
struct OpenAiImageUrl {
    url: String,
}

#[derive(Deserialize)]
struct OpenAiResponse {
    choices: Vec<OpenAiChoice>,
}

#[derive(Deserialize)]
struct OpenAiChoice {
    message: OpenAiRespMessage,
}

#[derive(Deserialize)]
struct OpenAiRespMessage {
    content: String,
}

fn score_openai(
    agent: &ureq::Agent,
    config: &VlmConfig,
    crop: &RgbImage,
    full_512: &RgbImage,
) -> anyhow::Result<f64> {
    let crop_url = encode_jpeg_data_url(crop)?;
    let full_url = encode_jpeg_data_url(full_512)?;
    let prompt = "You are grading photography technical focus sharpness as a human photographer sees it. \
Image 1 is the native 1:1 crop of the main subject; Image 2 is the full frame for context. \
Ignore shallow-depth-of-field background bokeh if the main subject is crisp. Penalize motion blur, \
missed autofocus, and severe optical softness on the subject. \
Respond ONLY with JSON: {\"focus_sharpness\": <integer 0 to 100>}";

    let body = OpenAiRequest {
        model: &config.openai_model,
        temperature: 0.0,
        messages: vec![OpenAiMessage {
            role: "user",
            content: vec![
                OpenAiPart::Text {
                    text: prompt.to_string(),
                },
                OpenAiPart::ImageUrl {
                    image_url: OpenAiImageUrl { url: crop_url },
                },
                OpenAiPart::ImageUrl {
                    image_url: OpenAiImageUrl { url: full_url },
                },
            ],
        }],
    };

    let mut req = agent
        .post(&config.openai_url)
        .header("Content-Type", "application/json");
    if !config.openai_api_key.trim().is_empty() {
        req = req.header("Authorization", &format!("Bearer {}", config.openai_api_key.trim()));
    }
    let json_bytes = serde_json::to_vec(&body)?;
    let resp_text = req.send(json_bytes)?.body_mut().read_to_string()?;
    let parsed: OpenAiResponse = serde_json::from_str(&resp_text)
        .map_err(|e| anyhow::anyhow!("invalid OpenAI response JSON: {e}"))?;
    let content = parsed
        .choices
        .first()
        .map(|c| c.message.content.as_str())
        .ok_or_else(|| anyhow::anyhow!("OpenAI response contained no choices"))?;
    parse_openai_sharpness_json(content)
}

/// Extract `focus_sharpness` from either raw JSON or markdown-fenced JSON text.
pub fn parse_openai_sharpness_json(text: &str) -> anyhow::Result<f64> {
    #[derive(Deserialize)]
    struct Payload {
        focus_sharpness: f64,
    }

    let trimmed = text.trim();
    if let Ok(p) = serde_json::from_str::<Payload>(trimmed) {
        return Ok(p.focus_sharpness.clamp(0.0, 100.0));
    }
    if let (Some(start), Some(end)) = (trimmed.find('{'), trimmed.rfind('}'))
        && start < end
        && let Ok(p) = serde_json::from_str::<Payload>(&trimmed[start..=end])
    {
        return Ok(p.focus_sharpness.clamp(0.0, 100.0));
    }
    anyhow::bail!("could not parse focus_sharpness JSON from: {trimmed}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_gate_is_disabled_on_macos_unless_forced() {
        if cfg!(target_os = "macos") && std::env::var("PHOTO2CULL_FORCE_CUDA_VLM").as_deref() != Ok("1") {
            assert!(cuda_gpu_info().is_none());
        }
    }

    #[test]
    fn vlm_scope_filters_flat_and_borderline_correctly() {
        let borderline = VlmConfig::default();
        assert!(!borderline.should_evaluate(42.0, true));
        assert!(!borderline.should_evaluate(20.0, false));
        assert!(borderline.should_evaluate(42.0, false));
        assert!(!borderline.should_evaluate(72.0, false));

        let all = VlmConfig {
            scope: VlmScope::AllNonFlat,
            ..VlmConfig::default()
        };
        assert!(!all.should_evaluate(42.0, true));
        assert!(all.should_evaluate(20.0, false));
        assert!(all.should_evaluate(80.0, false));
    }

    #[test]
    fn parses_raw_and_fenced_openai_sharpness_json() {
        assert_eq!(
            parse_openai_sharpness_json(r#"{"focus_sharpness": 78}"#).unwrap(),
            78.0
        );
        assert_eq!(
            parse_openai_sharpness_json("```json\n{\"focus_sharpness\": 115}\n```").unwrap(),
            100.0
        );
        assert!(parse_openai_sharpness_json("no json here").is_err());
    }
}
