import os
import sys
import time
import uuid
import shutil
import base64
import tempfile
from io import BytesIO
from pathlib import Path
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Local imports
from models import ModelRegistry, mask_to_rgb, mask_to_safety, COLORMAP, DEFAULT_CLASS_NAMES, SAFETY_MAP
from gradcam import SegmentationGradCAM, apply_heatmap
from smart_selector import analyze_image
# video_processor is imported locally inside the segment-video endpoint
from preprocessing_viz import generate_preprocessing_steps, preprocess_for_inference, image_to_base64

# ============================================================================
# CONFIGURATION
# ============================================================================
# Resolve paths relative to the backend directory (since run.py changes cwd here)
BACKEND_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = BACKEND_DIR.parent
WEIGHTS_DIR = BACKEND_DIR / "weights"

MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS", None)
if MODEL_WEIGHTS_PATH is None:
    # Check common locations (absolute paths for robustness)
    _candidates = [
        WEIGHTS_DIR / "best_desert_segmentation.pth",
        PROJECT_ROOT / "best_desert_segmentation.pth",
        WEIGHTS_DIR / "best_segformer_model.pth",
        PROJECT_ROOT / "best_segformer_model.pth",
    ]
    for _c in _candidates:
        if _c.exists():
            MODEL_WEIGHTS_PATH = str(_c)
            print(f"  [FOUND] Weights at: {_c}")
            break
        else:
            print(f"  [CHECKED] {_c} — not found")
    if MODEL_WEIGHTS_PATH is None:
        MODEL_WEIGHTS_PATH = str(WEIGHTS_DIR / "best_desert_segmentation.pth")
        print(f"  [DEFAULT] Using: {MODEL_WEIGHTS_PATH}")

NUM_CLASSES = int(os.environ.get("NUM_CLASSES", "10"))  # 10 classes: Landscape, Sky, Trees, Lush Bushes, Dry Grass, Dry Bushes, Rocks, Ground Clutter, Flowers, Logs
IMG_SIZE = 512
UPLOAD_DIR = Path("uploads")
OUTPUT_DIR = Path("outputs")
UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================================
# MODEL LOADING
# ============================================================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
registry = ModelRegistry(num_classes=NUM_CLASSES, device=DEVICE)

@asynccontextmanager
async def lifespan(app):
    # Startup
    print(f"\n[START] TerrainAI starting on {DEVICE}")
    if DEVICE == "cuda":
        print(f"  [GPU] {torch.cuda.get_device_name(0)}")
    else:
        print(f"  [CPU] Running on CPU — CUDA not available")
    weights = Path(MODEL_WEIGHTS_PATH)
    if weights.exists():
        registry.load_model("mit_b3", str(weights))
        print(f"  [OK] Loaded weights: {weights}")
    else:
        registry.load_model("mit_b3")
        print(f"  [WARN] No weights found at {weights}, using ImageNet pre-trained")
    print(f"  Classes: {NUM_CLASSES}")
    print(f"  Device: {DEVICE}")
    print(f"  Ready at http://localhost:8000\n")
    yield
    # Shutdown
    print("\n[STOP] TerrainAI shutting down")

# ============================================================================
# APP INIT
# ============================================================================
app = FastAPI(title="TerrainAI", version="1.0.0",
              description="Intelligent Terrain Analysis for Autonomous UGV Navigation",
              lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# Serve output files
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")

@app.get("/")
async def serve_index():
    """Serve the frontend index.html."""
    index_file = FRONTEND_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file), media_type="text/html")
    return JSONResponse({"error": "Frontend not found"}, status_code=404)


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def read_upload_image(file_bytes):
    """Read uploaded image bytes into RGB numpy array."""
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Invalid image file")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run_inference(image_rgb, model_key=None):
    """Run full inference pipeline on an RGB image."""
    orig_h, orig_w = image_rgb.shape[:2]
    
    # Preprocess with DIP pipeline
    tensor_data = preprocess_for_inference(image_rgb, target_size=IMG_SIZE)
    tensor = torch.from_numpy(tensor_data).unsqueeze(0).to(DEVICE)
    
    # Inference
    start = time.time()
    logits = registry.predict(tensor, key=model_key)
    inference_time = time.time() - start
    
    pred = logits.argmax(dim=1).squeeze(0).cpu().numpy()
    
    # Resize back to original
    pred_full = cv2.resize(pred.astype(np.uint8), (orig_w, orig_h),
                           interpolation=cv2.INTER_NEAREST)
    
    return pred_full, logits, inference_time


def compute_safety_percentages(distribution, num_classes=None):
    """Compute safe/caution/obstacle percentages from class distribution."""
    num_classes = num_classes or NUM_CLASSES
    names = DEFAULT_CLASS_NAMES[:num_classes]
    totals = {'safe': 0, 'caution': 0, 'obstacle': 0, 'neutral': 0}
    for d in distribution:
        name = d['name']
        safety = SAFETY_MAP.get(name, 'neutral')
        totals[safety] += d['percentage']
    return {
        'safe': round(totals['safe'], 1),
        'caution': round(totals['caution'], 1),
        'obstacle': round(totals['obstacle'], 1),
        'neutral': round(totals['neutral'], 1),
    }


def compute_class_distribution(mask, num_classes=None):
    """Compute pixel count per class."""
    num_classes = num_classes or NUM_CLASSES
    names = DEFAULT_CLASS_NAMES[:num_classes]
    total = mask.size
    dist = []
    for c in range(num_classes):
        count = int(np.sum(mask == c))
        dist.append({
            'class_id': c,
            'name': names[c] if c < len(names) else f'Class_{c}',
            'pixels': count,
            'percentage': round(count / total * 100, 2),
            'color': COLORMAP[c].tolist() if c < len(COLORMAP) else [128, 128, 128],
        })
    return dist


# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.get("/")
async def root():
    """Serve the frontend."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "TerrainAI API running. Frontend not found."}


@app.get("/api/health")
async def health():
    return {
        "status": "running",
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
        "models_loaded": list(registry.models.keys()),
        "active_model": registry.active_model_key,
    }


@app.get("/api/models")
async def list_models():
    """List all available models with metadata."""
    return registry.get_info()


@app.post("/api/set-model")
async def set_model(model_key: str = Form(...)):
    """Switch the active model."""
    try:
        registry.set_active(model_key)
        return {"status": "ok", "active_model": model_key}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/segment")
async def segment_image(file: UploadFile = File(...), model_key: str = Form(None)):
    """
    Segment a single image. Returns segmented mask, overlay, safety heatmap,
    class distribution, preprocessing steps, and per-pixel confidence grid.
    """
    file_bytes = await file.read()
    image_rgb = read_upload_image(file_bytes)
    orig_h, orig_w = image_rgb.shape[:2]
    
    # 1. Generate preprocessing steps (for UI carousel)
    steps = generate_preprocessing_steps(image_rgb, target_size=IMG_SIZE)
    
    # 2. Run inference
    pred_mask, logits, inference_time = run_inference(image_rgb, model_key)
    
    # 3. Generate outputs
    mask_rgb = mask_to_rgb(pred_mask, NUM_CLASSES)
    safety_map = mask_to_safety(pred_mask, num_classes=NUM_CLASSES)
    overlay = cv2.addWeighted(image_rgb, 0.5, 
                               cv2.resize(mask_rgb, (orig_w, orig_h)), 0.5, 0)
    
    # 4. Class distribution
    distribution = compute_class_distribution(pred_mask)
    
    # 5. Confidence grid for hover tooltip
    #    Compute softmax probabilities, downsample to grid for efficient transfer
    GRID_SIZE = 64
    probs = torch.softmax(logits, dim=1).squeeze(0)  # (C, H, W) at model resolution
    max_conf, pred_classes = torch.max(probs, dim=0)  # (H, W) each
    
    # Resize to match original image dimensions, then downsample to grid
    max_conf_np = max_conf.cpu().numpy()
    pred_cls_np = pred_classes.cpu().numpy().astype(np.uint8)
    
    max_conf_full = cv2.resize(max_conf_np, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    pred_cls_full = cv2.resize(pred_cls_np, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    
    # Downsample to GRID_SIZE x GRID_SIZE for JSON transfer
    conf_grid = cv2.resize(max_conf_full, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_LINEAR)
    cls_grid = cv2.resize(pred_cls_full, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_NEAREST)
    
    names = DEFAULT_CLASS_NAMES[:NUM_CLASSES]
    confidence_grid = {
        "grid_w": GRID_SIZE,
        "grid_h": GRID_SIZE,
        "img_w": orig_w,
        "img_h": orig_h,
        "cells": []  # flat array: row-major [y][x] -> {class_id, class_name, confidence}
    }
    for y in range(GRID_SIZE):
        for x in range(GRID_SIZE):
            c = int(cls_grid[y, x])
            confidence_grid["cells"].append({
                "c": c,
                "n": names[c] if c < len(names) else f"Class_{c}",
                "p": round(float(conf_grid[y, x]) * 100, 1),
            })
    
    # 6. Confidence heatmap image (visual)
    conf_vis = (max_conf_full * 255).astype(np.uint8)
    conf_colored = cv2.applyColorMap(conf_vis, cv2.COLORMAP_VIRIDIS)
    conf_colored = cv2.cvtColor(conf_colored, cv2.COLOR_BGR2RGB)
    
    # 7. Safety percentages
    safety_percentages = compute_safety_percentages(distribution)
    
    # 8. Encode outputs as base64
    result = {
        "original": image_to_base64(image_rgb),
        "mask": image_to_base64(mask_rgb),
        "overlay": image_to_base64(overlay),
        "safety": image_to_base64(safety_map),
        "confidence": image_to_base64(conf_colored),
        "confidence_grid": confidence_grid,
        "preprocessing_steps": steps,
        "class_distribution": distribution,
        "safety_percentages": safety_percentages,
        "inference_time_ms": round(inference_time * 1000, 1),
        "input_size": f"{orig_w}x{orig_h}",
        "model_used": model_key or registry.active_model_key,
    }
    
    return result


@app.post("/api/explain")
async def explain_prediction(file: UploadFile = File(...)):
    """Generate GradCAM explainability heatmap for the uploaded image."""
    file_bytes = await file.read()
    image_rgb = read_upload_image(file_bytes)
    
    # Preprocess
    tensor_data = preprocess_for_inference(image_rgb, target_size=IMG_SIZE)
    tensor = torch.from_numpy(tensor_data).unsqueeze(0).to(DEVICE)
    tensor.requires_grad_(True)
    
    # Get active model
    model = registry.get_model()
    
    # Generate GradCAM
    gradcam = SegmentationGradCAM(model)
    try:
        cam, target_class = gradcam.generate(tensor)
        
        # Apply heatmap overlay
        resized_img = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE))
        heatmap_overlay = apply_heatmap(resized_img, cam, alpha=0.5)
        
        # Resize back
        heatmap_overlay = cv2.resize(heatmap_overlay, 
                                      (image_rgb.shape[1], image_rgb.shape[0]))
        
        class_name = DEFAULT_CLASS_NAMES[target_class] if target_class < len(DEFAULT_CLASS_NAMES) else f"Class_{target_class}"
        
        return {
            "gradcam": image_to_base64(heatmap_overlay),
            "target_class": target_class,
            "target_class_name": class_name,
            "description": f"Regions most influential for predicting '{class_name}'. Warm colors (red/yellow) indicate high activation.",
        }
    finally:
        gradcam.cleanup()


@app.post("/api/recommend-model")
async def recommend_model(file: UploadFile = File(...)):
    """Analyze image and recommend the best model."""
    file_bytes = await file.read()
    image_rgb = read_upload_image(file_bytes)
    result = analyze_image(image_rgb)
    return result


@app.post("/api/segment-video")
async def segment_video(
    file: UploadFile = File(...),
    interval_ms: int = Form(200),
):
    """
    Segment a video file frame-by-frame.
    
    1. Extract frames at fixed time intervals (100ms or 200ms)
    2. Run each frame through the full DIP + segmentation pipeline
    3. Generate separate videos for: overlay, mask, safety map, GradCAM
    4. Return URLs for all videos + stats
    """
    from video_processor import extract_frames_by_interval, stitch_video, stitch_sidebyside
    
    # Save uploaded video
    video_id = str(uuid.uuid4())[:8]
    input_path = str(UPLOAD_DIR / f"{video_id}_input.mp4")
    with open(input_path, "wb") as f:
        content = await file.read()
        f.write(content)
    
    # Extract frames at fixed intervals
    video_data = extract_frames_by_interval(input_path, interval_ms=interval_ms)
    frames = video_data['frames']
    output_fps = video_data['output_fps']
    
    if not frames:
        os.remove(input_path)
        raise HTTPException(400, "Could not extract frames from video")
    
    # Process each frame through the full pipeline
    overlay_frames = []
    mask_frames = []
    safety_frames = []
    gradcam_frames = []
    total_inference = 0
    
    model = registry.get_model()
    
    for i, frame in enumerate(frames):
        orig_h, orig_w = frame.shape[:2]
        
        # Run inference (same pipeline as single image)
        pred_mask, logits, inf_time = run_inference(frame)
        total_inference += inf_time
        
        # Generate all view types at original frame resolution
        mask_rgb = mask_to_rgb(pred_mask, NUM_CLASSES)
        mask_rgb = cv2.resize(mask_rgb, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        
        safety_rgb = mask_to_safety(pred_mask, num_classes=NUM_CLASSES)
        safety_rgb = cv2.resize(safety_rgb, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        
        overlay = cv2.addWeighted(frame, 0.5, mask_rgb, 0.5, 0)
        
        # GradCAM for each frame
        try:
            tensor_data = preprocess_for_inference(frame, target_size=IMG_SIZE)
            tensor = torch.from_numpy(tensor_data).unsqueeze(0).to(DEVICE)
            tensor.requires_grad_(True)
            gradcam_gen = SegmentationGradCAM(model)
            cam, _ = gradcam_gen.generate(tensor)
            resized_frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            heatmap = apply_heatmap(resized_frame, cam, alpha=0.5)
            heatmap = cv2.resize(heatmap, (orig_w, orig_h))
            gradcam_gen.cleanup()
        except Exception:
            heatmap = frame.copy()
        
        overlay_frames.append(overlay)
        mask_frames.append(mask_rgb)
        safety_frames.append(safety_rgb)
        gradcam_frames.append(heatmap)
    
    # Stitch all video types
    videos = {}
    
    # 1. Side-by-side (original | overlay)
    sbs_path = str(OUTPUT_DIR / f"{video_id}_sidebyside.mp4")
    stitch_sidebyside(frames, overlay_frames, sbs_path, output_fps)
    videos["sidebyside"] = f"/outputs/{video_id}_sidebyside.mp4"
    
    # 2. Overlay only
    overlay_path = str(OUTPUT_DIR / f"{video_id}_overlay.mp4")
    stitch_video(overlay_frames, overlay_path, output_fps)
    videos["overlay"] = f"/outputs/{video_id}_overlay.mp4"
    
    # 3. Mask only
    mask_path = str(OUTPUT_DIR / f"{video_id}_mask.mp4")
    stitch_video(mask_frames, mask_path, output_fps)
    videos["mask"] = f"/outputs/{video_id}_mask.mp4"
    
    # 4. Safety heatmap
    safety_path = str(OUTPUT_DIR / f"{video_id}_safety.mp4")
    stitch_video(safety_frames, safety_path, output_fps)
    videos["safety"] = f"/outputs/{video_id}_safety.mp4"
    
    # 5. GradCAM
    gradcam_path = str(OUTPUT_DIR / f"{video_id}_gradcam.mp4")
    stitch_video(gradcam_frames, gradcam_path, output_fps)
    videos["gradcam"] = f"/outputs/{video_id}_gradcam.mp4"
    
    # Preview images (first frame of each type)
    previews = {
        "overlay": image_to_base64(overlay_frames[0]),
        "mask": image_to_base64(mask_frames[0]),
        "safety": image_to_base64(safety_frames[0]),
        "gradcam": image_to_base64(gradcam_frames[0]),
    }
    
    # Cleanup input video
    os.remove(input_path)
    
    return {
        "videos": videos,
        "previews": previews,
        "frames_processed": len(frames),
        "interval_ms": interval_ms,
        "output_fps": output_fps,
        "total_inference_ms": round(total_inference * 1000, 1),
        "avg_inference_per_frame_ms": round(total_inference / len(frames) * 1000, 1) if frames else 0,
        "avg_fps": round(len(frames) / total_inference, 1) if total_inference > 0 else 0,
        "video_info": {
            "input_fps": video_data['input_fps'],
            "width": video_data['width'],
            "height": video_data['height'],
            "duration_ms": round(video_data['duration_ms'], 1),
            "duration_s": round(video_data['duration_ms'] / 1000, 1),
        }
    }


@app.post("/api/preprocessing-steps")
async def get_preprocessing_steps(file: UploadFile = File(...)):
    """Get DIP preprocessing step visualizations for an image."""
    file_bytes = await file.read()
    image_rgb = read_upload_image(file_bytes)
    steps = generate_preprocessing_steps(image_rgb, target_size=IMG_SIZE)
    return {"steps": steps}


@app.post("/api/compare-models")
async def compare_models(file: UploadFile = File(...)):
    """
    Run the same image through all 3 model variants (MiT-B0, B1, B3)
    and return side-by-side segmentation results with timing info.
    """
    file_bytes = await file.read()
    image_rgb = read_upload_image(file_bytes)
    orig_h, orig_w = image_rgb.shape[:2]
    
    results = {}
    for model_key in ['mit_b0', 'mit_b1', 'mit_b3']:
        try:
            pred_mask, logits, inference_time = run_inference(image_rgb, model_key)
            mask_rgb = mask_to_rgb(pred_mask, NUM_CLASSES)
            overlay = cv2.addWeighted(image_rgb, 0.5,
                                       cv2.resize(mask_rgb, (orig_w, orig_h)), 0.5, 0)
            distribution = compute_class_distribution(pred_mask)
            safety_pcts = compute_safety_percentages(distribution)
            
            results[model_key] = {
                'overlay': image_to_base64(overlay),
                'mask': image_to_base64(mask_rgb),
                'inference_time_ms': round(inference_time * 1000, 1),
                'class_distribution': distribution,
                'safety_percentages': safety_pcts,
            }
        except Exception as e:
            results[model_key] = {'error': str(e)}
    
    return {'results': results}


# ============================================================================
# PERTURBATION HELPER
# ============================================================================
def apply_perturbation(image_rgb, ptype, params):
    """Apply a perturbation to an image for robustness testing."""
    img = image_rgb.copy()
    if ptype == 'noise':
        noise = np.random.normal(0, params['std'], img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    elif ptype == 'blur':
        ksize = params['ksize']
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)
    elif ptype == 'brightness':
        img = np.clip(img.astype(np.float32) * params['factor'], 0, 255).astype(np.uint8)
    return img


@app.post("/api/robustness-test")
async def robustness_test(file: UploadFile = File(...)):
    """
    Run robustness analysis: apply 9 perturbation variants and compare results.
    Returns 3x3 grid: [noise, blur, brightness] x [low, medium, high]
    """
    file_bytes = await file.read()
    image_rgb = read_upload_image(file_bytes)
    orig_h, orig_w = image_rgb.shape[:2]

    perturbation_configs = {
        'noise': {
            'low': {'std': 10}, 'medium': {'std': 25}, 'high': {'std': 50}
        },
        'blur': {
            'low': {'ksize': 3}, 'medium': {'ksize': 7}, 'high': {'ksize': 15}
        },
        'brightness': {
            'low': {'factor': 0.7}, 'medium': {'factor': 0.4}, 'high': {'factor': 1.6}
        },
    }

    orig_mask, _, _ = run_inference(image_rgb)
    orig_dist = compute_class_distribution(orig_mask)
    orig_safety = compute_safety_percentages(orig_dist)

    results = {}
    for ptype, severities in perturbation_configs.items():
        results[ptype] = {}
        for severity, params in severities.items():
            perturbed = apply_perturbation(image_rgb, ptype, params)
            pred_mask, _, inf_time = run_inference(perturbed)
            mask_rgb = mask_to_rgb(pred_mask, NUM_CLASSES)
            overlay = cv2.addWeighted(perturbed, 0.5,
                                      cv2.resize(mask_rgb, (orig_w, orig_h)), 0.5, 0)
            dist = compute_class_distribution(pred_mask)
            safety = compute_safety_percentages(dist)

            results[ptype][severity] = {
                'overlay': image_to_base64(overlay),
                'safety_percentages': safety,
                'inference_time_ms': round(inf_time * 1000, 1),
                'safety_delta': {
                    k: round(safety[k] - orig_safety[k], 1) for k in orig_safety
                },
            }

    return {
        'baseline_safety': orig_safety,
        'results': results,
    }


@app.post("/api/model-disagreement")
async def model_disagreement(file: UploadFile = File(...)):
    """
    Run all 3 models and compute per-pixel class disagreement heatmap.
    """
    file_bytes = await file.read()
    image_rgb = read_upload_image(file_bytes)
    orig_h, orig_w = image_rgb.shape[:2]

    predictions = {}
    for model_key in ['mit_b0', 'mit_b1', 'mit_b3']:
        try:
            pred_mask, _, _ = run_inference(image_rgb, model_key)
            predictions[model_key] = pred_mask
        except Exception as e:
            return JSONResponse({"error": f"Model {model_key} failed: {str(e)}"}, status_code=500)

    masks = list(predictions.values())

    # Pairwise disagreement (max 3 pairs for 3 models)
    disagreement = np.zeros((orig_h, orig_w), dtype=np.float32)
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            disagreement += (masks[i] != masks[j]).astype(np.float32)
    disagreement = disagreement / 3.0  # Normalize to [0, 1]

    # Heatmap visualization
    disagree_uint8 = (disagreement * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(disagree_uint8, cv2.COLORMAP_HOT)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(image_rgb, 0.6, heatmap_colored, 0.4, 0)

    full_agree_pct = round(float(np.mean(disagreement == 0)) * 100, 1)
    partial_disagree_pct = round(float(np.mean((disagreement > 0) & (disagreement < 1))) * 100, 1)
    full_disagree_pct = round(float(np.mean(disagreement >= 1)) * 100, 1)

    return {
        'heatmap': image_to_base64(heatmap_colored),
        'overlay': image_to_base64(overlay),
        'statistics': {
            'full_agreement': full_agree_pct,
            'partial_disagreement': partial_disagree_pct,
            'full_disagreement': full_disagree_pct,
        },
        'per_model_predictions': {
            k: image_to_base64(mask_to_rgb(v, NUM_CLASSES)) for k, v in predictions.items()
        },
    }


# ============================================================================
# RUN
# ============================================================================
if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 60)
    print("  TerrainAI - Intelligent Terrain Analysis Platform")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
