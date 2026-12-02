#!/usr/bin/env python3
"""
Persistent CUDA-only 7B VLM worker for Photo2Cull using DeQA-Score-Mix3.
Communicates over stdin/stdout using newline-delimited JSON objects.

Requires: torch (with CUDA), transformers, pillow.
Model: zhiyuanyou/DeQA-Score-Mix3 (7B, fp16 on CUDA).
"""
import json
import sys
import traceback


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def score_pair(model, crop_img, full_img):
    with __import__("torch").no_grad():
        try:
            out = model.score([crop_img, full_img])
            vals = out.detach().float().cpu().reshape(-1).tolist()
            if len(vals) == 2:
                return float(vals[0]), float(vals[1])
        except Exception:
            pass
        c = float(model.score([crop_img]).detach().float().cpu().reshape(-1)[0].item())
        f = float(model.score([full_img]).detach().float().cpu().reshape(-1)[0].item())
        return c, f


def main() -> int:
    try:
        import torch
        from PIL import Image
        from transformers import AutoModelForCausalLM
    except Exception as exc:
        emit({"error": f"Missing Python dependencies for DeQA-Score worker: {exc}"})
        return 1

    if not torch.cuda.is_available():
        emit({"error": "CUDA GPU is not available (DeQA-Score 7B requires CUDA)."})
        return 1

    try:
        device_name = torch.cuda.get_device_name(0)
        model = AutoModelForCausalLM.from_pretrained(
            "zhiyuanyou/DeQA-Score-Mix3",
            trust_remote_code=True,
            attn_implementation="eager",
            torch_dtype=torch.float16,
            device_map="auto",
        )
        model.eval()
        emit({"ready": True, "device": device_name})
    except Exception as exc:
        emit({"error": f"Failed to load zhiyuanyou/DeQA-Score-Mix3: {exc}"})
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            if req.get("cmd") == "quit":
                break
            req_id = req["id"]
            with Image.open(req["crop_path"]) as im_c:
                crop_img = im_c.convert("RGB")
            with Image.open(req["full_path"]) as im_f:
                full_img = im_f.convert("RGB")

            crop_score, full_score = score_pair(model, crop_img, full_img)
            score_1_5 = 0.7 * crop_score + 0.3 * full_score
            score_100 = max(0.0, min(100.0, (score_1_5 - 1.0) / 4.0 * 100.0))
            emit({
                "id": req_id,
                "crop_score_1_5": round(crop_score, 4),
                "full_score_1_5": round(full_score, 4),
                "score_1_5": round(score_1_5, 4),
                "score_100": round(score_100, 3),
            })
        except Exception as exc:
            emit({
                "id": req_id,
                "error": f"{exc}",
                "trace": traceback.format_exc(limit=2),
            })

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
