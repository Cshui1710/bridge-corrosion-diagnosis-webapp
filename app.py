from fastapi import FastAPI, File, UploadFile, Request, Form,WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import os
from PIL import Image
from io import BytesIO
import torch
import json
import numpy as np
import cv2
import time
from datetime import datetime
import mimetypes
from pathlib import Path
import imageio.v3 as iio
from contextlib import nullcontext
from pydantic import BaseModel
from typing import Optional, List, Dict, Any


from model_module import (
    model as build_model, norm_transform as build_transform,
    overlay_mask, compute_wds_with_background_correction, classify_damage_level
)
from model_module import*
app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(device=device)
# === CUDA 最適化とウォームアップ ===
if device.type == "cuda":
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    model = model.to(memory_format=torch.channels_last)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):  # ← 修正
        _ = model(torch.zeros(
            1, 3, 512, 512, device=device
        ).to(memory_format=torch.channels_last))

transform = build_transform()

UPLOAD_DIR = "uploaded"
RESULT_DIR = "results"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULT_DIR), name="results")

def _feedback_path(name: str) -> str:
    return os.path.join(RESULT_DIR, f"{name}_feedback.json")

def load_feedback(name: str) -> List[Dict[str, Any]]:
    p = _feedback_path(name)
    if not os.path.exists(p): return []
    try:
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f) or []
    except Exception:
        return []

def save_feedback(name: str, entries: List[Dict[str, Any]]):
    with open(_feedback_path(name), "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)

def feedback_stats(name: str) -> Dict[str, Any]:
    items = load_feedback(name)
    if not items:
        return {"count": 0, "avg": None, "last": None}
    avg = round(sum(e.get("rating", 0) for e in items) / len(items), 2)
    last = max(items, key=lambda e: e.get("created_at", ""))
    return {"count": len(items), "avg": avg, "last": last}


@app.post("/feedback")
async def post_feedback(
    request: Request,
    name: str = Form(...),           # 静止画: {name} / 動画: {name}
    kind: str = Form(...),           # "image" or "video"
    rating: int = Form(...),         # 1〜5
    comment: Optional[str] = Form(None)
):
    # バリデーションとサニタイズ（超簡易）
    rating = int(rating)
    if rating < 1 or rating > 5:
        return HTMLResponse("invalid rating", status_code=400)
    if comment is not None:
        comment = comment.strip()
        if len(comment) > 500:
            comment = comment[:500]

    entry = {
        "kind": kind,
        "rating": rating,
        "comment": comment or "",
        "created_at": datetime.now().isoformat(timespec="seconds")
    }
    items = load_feedback(name)
    items.append(entry)
    save_feedback(name, items)

    # 元の詳細ページへリダイレクト
    return RedirectResponse(
        url=f"/video_result/{name}" if kind == "video" else f"/result/{name}",
        status_code=303
    )

# ===== 追記: GET /api/feedback/{name}（AJAX用）=====
@app.get("/api/feedback/{name}")
async def get_feedback_stats(name: str):
    return feedback_stats(name)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request, file: UploadFile = File(...),bg_correction: bool = Form(False),
                  draw_outline: bool = Form(True)):
    
    fname = os.path.splitext(file.filename)[0]  # 拡張子を除く
    name_no_ext = fname.lower()
    img = Image.open(BytesIO(await file.read())).convert("RGB")

    # 画像保存は必ずPNGにする
    img_path = os.path.join(UPLOAD_DIR, f"{name_no_ext}.png")
    img.save(img_path, format="PNG")
    orig_w, orig_h = img.size

    img_tensor = transform(img).unsqueeze(0).to(device).to(memory_format=torch.channels_last)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()  # ← 修正
    with torch.inference_mode(), amp_ctx:
        logits, _ = model(img_tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    wds = compute_wds_score(pred_mask, use_background_correction=bg_correction)
    level = classify_damage_level(wds)

    # マスク画像も元画像サイズに戻して処理
    mask_img = Image.fromarray(pred_mask.astype('uint8')).resize((orig_w, orig_h), resample=Image.NEAREST)

    overlay_path = os.path.join(RESULT_DIR, f"{name_no_ext}_overlay.png")
    
    overlay_img = overlay_mask(
        img,
        np.array(mask_img),
        mode=None,
        alpha=0.4,
        draw_outline=draw_outline,        # 追加
        outline_color=(255, 255, 255),    # 白
        outline_width=1                   # 太さは1px（必要ならUI化可能）
    )
    
    overlay_img.save(overlay_path)

    result_data = {
        "filename": f"{name_no_ext}.png",  # 拡張子を固定
        "wds": round(wds, 3),
        "level": level,
        "bg_correction": bool(bg_correction)  # ← どちらで計算したか保存
    }
    json_path = os.path.join(RESULT_DIR, f"{name_no_ext}.json")
    with open(json_path, "w") as f:
        json.dump(result_data, f)

    return RedirectResponse(url=f"/result/{name_no_ext}", status_code=303)



def infer_overlay_frame(frame_bgr, bg_correction: bool, draw_outline: bool):
    # BGR → RGB → PIL
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(frame_rgb)

    # ---- 推論（AMP + channels_last）----
    img_tensor = transform(pil_img).unsqueeze(0).to(device)
    # メモリレイアウト最適化
    img_tensor = img_tensor.to(memory_format=torch.channels_last)

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()  # ← 修正
    with torch.inference_mode(), amp_ctx:
        logits, _ = model(img_tensor)
        pred_mask = torch.argmax(logits, dim=1).squeeze(0).to(torch.uint8).cpu().numpy()

    # ---- WDS計算用（モデル解像度のまま）----
    wds_mask = pred_mask

    # ---- オーバーレイ用に「フレーム解像度」へリサイズ（最近傍）----
    H, W = pil_img.height, pil_img.width
    mask_resized = cv2.resize(pred_mask, (W, H), interpolation=cv2.INTER_NEAREST)
    if mask_resized.ndim == 3 and mask_resized.shape[2] == 1:
        mask_resized = mask_resized[..., 0]

    # ---- オーバーレイ作成 ----
    overlay = overlay_mask(
        pil_img,
        mask_resized,
        mode=None,
        alpha=0.4,
        draw_outline=draw_outline,
        outline_color=(255, 255, 255),
        outline_width=1
    )
    out_bgr = cv2.cvtColor(np.array(overlay), cv2.COLOR_RGB2BGR)
    return out_bgr, wds_mask


def _decide_src_fps(fps_raw, meta, n_frames=None, fps_hint=None):
    # 1) クライアントからの fps_hint を最優先（妥当なら）
    if fps_hint and 5 <= fps_hint <= 60:
        return float(fps_hint)

    # 2) imageio/ffmpeg のメタから計算
    #    duration とフレーム数が両方あれば最も正確
    duration = None
    if isinstance(meta, dict):
        duration = meta.get("duration") or meta.get("duration_ts")
        meta_fps = meta.get("fps") or meta.get("r_frame_rate")

        # n_frames は meta.get("n_frames") / ("nb_frames") どちらかに入ることがある
        if n_frames is None:
            n_frames = meta.get("n_frames") or meta.get("nb_frames")

        if duration and n_frames:
            try:
                fps = float(n_frames) / float(duration)
                if 5 <= fps <= 60:
                    return fps
            except Exception:
                pass

        # fps フィールドがそのまま信用できるなら使う
        try:
            if meta_fps:
                fps = float(meta_fps) if isinstance(meta_fps, (int, float)) else float(meta_fps)
                if 5 <= fps <= 60:
                    return fps
        except Exception:
            pass

    # 3) OpenCV の fps_raw
    try:
        fps = float(fps_raw)
        if np.isfinite(fps) and 5 <= fps <= 60:
            return fps
    except Exception:
        pass

    # 4) 最後の手段：30fps とする
    return 30.0

def _safe_out_fps(src_fps, stride):
    try:
        out = float(src_fps) / max(1, int(stride))
        return max(1.0, min(out, 60.0))
    except Exception:
        return 30.0


def process_video_to_overlay(
    in_path: str,
    out_stem: str,
    *,
    max_width: int = 960,
    frame_stride: int = 1,
    bg_correction: bool = True,
    draw_outline: bool = True,
    fps_hint: float | None = None,   # ★ 追加
):
    # ---- まず OpenCV で読み取りを試す ----
    cap = cv2.VideoCapture(in_path)
    if cap.isOpened():
        fps_raw = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        if w > 0 and h > 0:
            # OpenCVルート
            return _process_with_opencv(cap, out_stem, fps_raw, w, h, total,
                max_width=max_width, frame_stride=frame_stride,
                bg_correction=bg_correction, draw_outline=draw_outline,
                fps_hint=fps_hint)
        cap.release()

    # ---- OpenCV でダメなら imageio(FFmpeg) フォールバック ----
    return _process_with_imageio(
        in_path, out_stem,
        max_width=max_width, frame_stride=frame_stride,
        bg_correction=bg_correction, draw_outline=draw_outline,fps_hint=fps_hint
    )

def _even_size(w, h):
    return (int(w) // 2 * 2, int(h) // 2 * 2)

def _safe_fps(fps_raw, stride):
    try:
        fps = float(fps_raw)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25.0
    except Exception:
        fps = 25.0
    return max(1.0, fps / max(1, int(stride)))

def _process_with_opencv(cap, out_stem, fps_raw, w, h, total, *,
                         max_width, frame_stride, bg_correction, draw_outline, fps_hint=None):
    src_fps = _decide_src_fps(fps_raw, meta=None, n_frames=total, fps_hint=fps_hint)
    out_fps = _safe_out_fps(src_fps, frame_stride)
    scale = 1.0 if (not max_width or max_width <= 0 or w <= max_width) else (max_width / float(w))
    out_w = int(round(w * scale)); out_h = int(round(h * scale))
    out_w, out_h = _even_size(out_w, out_h)


    # ライター初期化（コーデックは順次フォールバック）
    fourcc_candidates = [("mp4v", ".mp4"), ("avc1", ".mp4"), ("H264", ".mp4"), ("MJPG", ".avi")]
    writer, out_path = None, None
    for cc, ext in fourcc_candidates:
        trial = f"{out_stem}{ext}"
        vw = cv2.VideoWriter(trial, cv2.VideoWriter_fourcc(*cc), out_fps, (out_w, out_h))
        if vw.isOpened():
            writer, out_path = vw, trial
            break
    if writer is None:
        cap.release()
        raise RuntimeError("VideoWriter初期化に失敗（OpenCV）")

    wds_vals, processed, idx = [], 0, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_stride > 1 and (idx % frame_stride != 0):
            idx += 1; continue
        idx += 1

        if scale != 1.0 or frame.shape[1] != out_w or frame.shape[0] != out_h:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

        over_bgr, pred_mask = infer_overlay_frame(frame, bg_correction, draw_outline)
        writer.write(over_bgr); processed += 1

        try:
            from model_module import compute_wds_score as _wds
            wds = _wds(pred_mask, use_background_correction=bg_correction)
        except Exception:
            wds = 0.0
        wds_vals.append(float(wds))

    cap.release(); writer.release()
    if processed == 0:
        try: os.remove(out_path)
        except: pass
        raise RuntimeError("0フレーム処理（OpenCV decode失敗の可能性）")

    avg = float(np.mean(wds_vals)) if wds_vals else 0.0
    level = classify_damage_level(avg)
    return {
        "frames_total": total, "frames_processed": processed,
        "fps_out": out_fps, "wds_avg": round(avg, 3), "level": level,
        "width": out_w, "height": out_h, "out_path": out_path
    }

def _process_with_imageio(in_path, out_stem, *,
                          max_width, frame_stride, bg_correction, draw_outline, fps_hint=None):
    # メタからfpsを推定（無ければ25）
    meta = iio.immeta(in_path, plugin="FFMPEG") or {}
    n_frames = meta.get("n_frames") or meta.get("nb_frames")
    src_fps = _decide_src_fps(meta.get("fps"), meta, n_frames=n_frames, fps_hint=fps_hint)
    out_fps = _safe_out_fps(src_fps, frame_stride)

    # 1フレーム目でサイズ決定
    it = iio.imiter(in_path, plugin="FFMPEG")  # RGBフレームが返る
    try:
        first = next(it)
    except StopIteration:
        raise RuntimeError("動画を読み込めません（imageio/FFmpeg）")
    H, W = first.shape[0], first.shape[1]
    scale = 1.0 if (not max_width or max_width <= 0 or W <= max_width) else (max_width / float(W))
    out_w = int(round(W * scale)); out_h = int(round(H * scale))
    out_w, out_h = _even_size(out_w, out_h)

    # H.264 で mp4 書き出し（再生互換〇）
    out_path = f"{out_stem}.mp4"
    try:
        writer = iio.imopen(out_path, "w", plugin="FFMPEG", fps=out_fps,
                            codec="libx264", pixelformat="yuv420p")
    except Exception as e:
        # 最終手段：MJPEG/AVI
        out_path = f"{out_stem}.avi"
        writer = iio.imopen(out_path, "w", plugin="FFMPEG", fps=out_fps,
                            codec="mjpeg")

    wds_vals, processed = [], 0

    def _proc_rgb(rgb):
        # 必要なら縮小
        if scale != 1.0 or rgb.shape[1] != out_w or rgb.shape[0] != out_h:
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        over_bgr, pred_mask = infer_overlay_frame(bgr, bg_correction, draw_outline)
        # writer は RGB を想定
        writer.write(cv2.cvtColor(over_bgr, cv2.COLOR_BGR2RGB))
        try:
            from model_module import compute_wds_score as _wds
            wds = _wds(pred_mask, use_background_correction=bg_correction)
        except Exception:
            wds = 0.0
        return float(wds)

    # 先頭フレーム処理
    wds_vals.append(_proc_rgb(first)); processed += 1

    # 残りフレーム
    for idx, rgb in enumerate(it, start=1):
        if frame_stride > 1 and (idx % frame_stride != 0):
            continue
        wds_vals.append(_proc_rgb(rgb)); processed += 1

    writer.close()

    if processed == 0:
        try: os.remove(out_path)
        except: pass
        raise RuntimeError("0フレーム処理（imageioでも失敗）")

    avg = float(np.mean(wds_vals)) if wds_vals else 0.0
    level = classify_damage_level(avg)
    return {
        "frames_total": None, "frames_processed": processed,
        "fps_out": out_fps, "wds_avg": round(avg, 3), "level": level,
        "width": out_w, "height": out_h, "out_path": out_path
    }




# ========= 動画アップロード用エンドポイント =========
@app.post("/predict_video", response_class=HTMLResponse)
async def predict_video(
    request: Request,
    file: UploadFile = File(...),
    bg_correction: bool = Form(False),
    draw_outline: bool = Form(True),
    frame_stride: int = Form(1),        # 2や3にすると高速になる（間引き）
    max_width: int = Form(960),          # 推論前に幅を縮小（0/負値で縮小しない）
    fps_hint: float = Form(None)  # ★ 追加
):
    # 保存名
    base = os.path.splitext(file.filename)[0].lower()
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{base}_{ts}"

    src_suffix = Path(file.filename).suffix.lower()
    if src_suffix not in {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"}:
        guessed = mimetypes.guess_extension(file.content_type or "")
        src_suffix = guessed or ".mp4"  # 最終手段で mp4

    in_path = os.path.join(UPLOAD_DIR, f"{name}{src_suffix}")
    with open(in_path, "wb") as f:
        f.write(await file.read())

    # 出力先
    # /predict_video 内の処理部の一部を置き換え
    out_stem = os.path.join(RESULT_DIR, f"{name}_overlay")  # 拡張子は process 内で決まる
    try:
        stats = process_video_to_overlay(
            in_path,
            out_stem,  # ← ここは "拡張子なしの幹" を渡すイメージ
            max_width=max(320, int(max_width)),
            frame_stride=max(1, int(frame_stride)),
            bg_correction=bool(bg_correction),
            draw_outline=bool(draw_outline),
            fps_hint=fps_hint
        )
    except Exception as e:
        return HTMLResponse(f"<h4>動画処理でエラー:</h4><pre>{e}</pre>", status_code=500)

    # 結果ファイル名（process側が決めた拡張子付きパスを使う）
    overlay_rel = os.path.relpath(stats["out_path"], RESULT_DIR).replace("\\", "/")

    meta = {
        "filename": os.path.basename(in_path),
        "overlay_video": overlay_rel,
        "bg_correction": bool(bg_correction),
        "draw_outline": bool(draw_outline),
        "stats": {k: v for k, v in stats.items() if k != "out_path"},
    }
    json_path = os.path.join(RESULT_DIR, f"{name}_video.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(meta, jf, ensure_ascii=False, indent=2)

    return RedirectResponse(url=f"/video_result/{name}", status_code=303)


# ========= 結果表示 =========
@app.get("/video_result/{name}", response_class=HTMLResponse)
async def video_result(request: Request, name: str):
    json_path = os.path.join(RESULT_DIR, f"{name}_video.json")
    if not os.path.exists(json_path):
        return HTMLResponse("<h4>結果が見つかりませんでした。</h4>", status_code=404)
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_url = f"/results/{data['overlay_video']}"
    return templates.TemplateResponse("video_detail.html", {
        "request": request,
        "name": name,
        "video_url": video_url,
        "bg_correction": data.get("bg_correction", True),
        "draw_outline": data.get("draw_outline", True),
        "stats": data.get("stats", {}),
        "feedback": feedback_stats(name),      # 追加
        "feedback_list": load_feedback(name),  # 追加
    })
    
    
    
@app.get("/result/{name}", response_class=HTMLResponse)
async def result_detail(request: Request, name: str):
    image_url = f"/uploads/{name}.png"                 # ← 変更
    overlay_url = f"/results/{name}_overlay.png"       # ← 変更
    json_path = os.path.join(RESULT_DIR, f"{name}.json")

    if not os.path.exists(json_path):
        return templates.TemplateResponse("detail.html", {
            "request": request,
            "name": name,
            "original_image": image_url,
            "overlay_image": overlay_url,
            "wds": None,
            "level": None,
            "bg_correction": None,   # ← 追加
            "feedback": feedback_stats(name),
            "feedback_list": load_feedback(name) 
        })

    with open(json_path, "r") as f:
        data = json.load(f)

    return templates.TemplateResponse("detail.html", {
        "request": request,
        "name": name,
        "original_image": image_url,
        "overlay_image": overlay_url,
        "wds": data["wds"],
        "level": data["level"],
        "bg_correction": data.get("bg_correction", True),  # ← 追加
        "feedback": feedback_stats(name),
        "feedback_list": load_feedback(name) 
    })




@app.get("/history", response_class=HTMLResponse)
async def history_page(request: Request):
    items = []

    # ---- 静止画履歴（既存 *.json） ----
    for f in os.listdir(RESULT_DIR):
        if not f.endswith(".json") or f.endswith("_video.json"):
            continue
        name = f[:-5]  # ".json" を除去
        json_path = os.path.join(RESULT_DIR, f)
        stats_fb = feedback_stats(name)
        try:
            with open(json_path, "r", encoding="utf-8") as jf:
                data = json.load(jf)
            mtime = os.path.getmtime(json_path)
            items.append({
                "kind": "image",
                "name": name,
                "filename": data.get("filename", f"{name}.png"),
                "overlay_url": f"/results/{name}_overlay.png",
                "detail_url": f"/result/{name}",
                "wds": data.get("wds"),
                "level": data.get("level"),
                "bg_correction": data.get("bg_correction", True),
                "updated_at": mtime,
                "feedback_avg": stats_fb["avg"],
                "feedback_count": stats_fb["count"]
            })
        except Exception:
            continue

    # ---- 動画履歴（*_video.json）----
    for f in os.listdir(RESULT_DIR):
        if not f.endswith("_video.json"):
            continue
        name = f[:-11]  # "_video.json" を除去
        json_path = os.path.join(RESULT_DIR, f)
        stats_fb = feedback_stats(name)
        try:
            with open(json_path, "r", encoding="utf-8") as jf:
                data = json.load(jf)
            mtime = os.path.getmtime(json_path)
            stats = data.get("stats", {}) or {}
            items.append({
                "kind": "video",
                "name": name,
                "filename": data.get("filename"),
                "overlay_url": f"/results/{data.get('overlay_video')}",
                "detail_url": f"/video_result/{name}",
                "wds_avg": stats.get("wds_avg"),
                "level": stats.get("level"),
                "frames_processed": stats.get("frames_processed"),
                "frames_total": stats.get("frames_total"),
                "fps_out": stats.get("fps_out"),
                "width": stats.get("width"),
                "height": stats.get("height"),
                "bg_correction": data.get("bg_correction", True),
                "updated_at": mtime,
                "feedback_avg": stats_fb["avg"],
                "feedback_count": stats_fb["count"]
            })
        except Exception:
            continue

    # 新しい順
    items.sort(key=lambda x: x.get("updated_at", 0), reverse=True)

    return templates.TemplateResponse("history.html", {
        "request": request,
        "items": items
    })

@app.websocket("/ws/segment")
async def ws_segment(ws: WebSocket):
    await ws.accept()
    # 既定設定（クライアントから更新可能）
    settings = {"bg_correction": True, "draw_outline": True, "max_width": 512}

    try:
        # 最初のテキストメッセージで設定（任意）
        try:
            first = await ws.receive_text()
            try:
                cfg = json.loads(first)
                for k in ("bg_correction", "draw_outline", "max_width"):
                    if k in cfg: settings[k] = cfg[k]
            except Exception:
                pass
            await ws.send_text(json.dumps({"ok": True, "settings": settings}))
        except Exception:
            # いきなりバイナリが来てもOK
            pass

        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break

            # 設定更新（任意）
            if "text" in message and message["text"] is not None:
                try:
                    cfg = json.loads(message["text"])
                    for k in ("bg_correction", "draw_outline", "max_width"):
                        if k in cfg: settings[k] = cfg[k]
                    await ws.send_text(json.dumps({"ok": True, "settings": settings}))
                except Exception:
                    await ws.send_text(json.dumps({"error": "bad_settings"}))
                continue

            # フレーム受信（JPEGバイナリ）
            if "bytes" in message and message["bytes"] is not None:
                arr = np.frombuffer(message["bytes"], dtype=np.uint8)
                frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if frame_bgr is None:
                    await ws.send_text(json.dumps({"error": "decode_failed"}))
                    continue

                # 軽量化のため幅を制限
                h, w = frame_bgr.shape[:2]
                mw = int(settings.get("max_width") or 0)
                if mw > 0 and w > mw:
                    scale = mw / float(w)
                    frame_bgr = cv2.resize(frame_bgr, (int(w*scale), int(h*scale)), cv2.INTER_AREA)

                # 既存の関数で重畳
                over_bgr, _ = infer_overlay_frame(
                    frame_bgr,
                    bg_correction=bool(settings["bg_correction"]),
                    draw_outline=bool(settings["draw_outline"])
                )

                ok, buf = cv2.imencode(".jpg", over_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if not ok:
                    await ws.send_text(json.dumps({"error": "encode_failed"}))
                    continue

                await ws.send_bytes(buf.tobytes())
    except WebSocketDisconnect:
        pass
    except Exception as e:
        # 予期せぬ例外も落ちないように
        try:
            await ws.send_text(json.dumps({"error": f"server_exception: {e}"}))
        except Exception:
            pass