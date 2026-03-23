import os
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------------------
# paths
# ---------------------------
labels_dir = '/Users/anish/cs234-agentic-web/behavior_cloning/screenshots/labeled'
drawing_dir = '/Users/anish/cs234-agentic-web/behavior_cloning/screenshots/drawn_boxes'
annotating_dir = '/Users/anish/cs234-agentic-web/behavior_cloning/screenshots/annotations'

screenshot_path = '/Users/anish/cs234-agentic-web/Screenshot 2026-03-10 at 4.15.45 AM.png'

os.makedirs(drawing_dir, exist_ok=True)
os.makedirs(annotating_dir, exist_ok=True)

# ---------------------------
# tuning knobs
# ---------------------------
MAX_SCREENSHOT_DIM = 2200
MAX_TEMPLATE_DIM = 220

MIN_TEMPLATE_KPS = 4
RATIO_THRESH = 0.85
MIN_GOOD_MATCHES = 6
MIN_INLIERS = 5
MIN_INLIER_RATIO = 0.25

NMS_IOU_THRESH = 0.3
NUM_WORKERS = 8

# hybrid logic
USE_HYBRID_MATCHING = True
TEMPLATE_MIN_SIDE_FOR_FEATURES = 18
TEMPLATE_MIN_AREA_FOR_FEATURES = 18 * 18

# template matching knobs
TM_THRESH = 0.78
TM_SCALES = np.linspace(0.75, 1.35, 13)
TM_USE_EDGES = True
TM_USE_MASK = True
TM_MIN_SIDE = 6
TM_MAX_AREA_RATIO = 8.0
TM_MIN_AREA_RATIO = 0.20

DEBUG = True
DRAW_PROJECTED_QUADS = False


# ---------------------------
# utils
# ---------------------------
def dbg(*args):
    if DEBUG:
        print(*args)


def pil_to_cv_rgb(img):
    return np.array(img.convert("RGB"))


def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / union if union > 0 else 0.0


def nms(detections, iou_thresh=0.3):
    detections = sorted(detections, key=lambda d: d["score"], reverse=True)
    kept = []

    for det in detections:
        keep = True
        for prev in kept:
            if det["label"] == prev["label"]:
                if compute_iou(det["bbox"], prev["bbox"]) > iou_thresh:
                    keep = False
                    break
        if keep:
            kept.append(det)

    return kept


def resize_with_max_dim(img_gray, max_dim=1400):
    h, w = img_gray.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale == 1.0:
        return img_gray, 1.0
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def scale_bbox(bbox, inv_scale):
    x1, y1, x2, y2 = bbox
    return [
        int(round(x1 * inv_scale)),
        int(round(y1 * inv_scale)),
        int(round(x2 * inv_scale)),
        int(round(y2 * inv_scale)),
    ]


def scale_points(points, inv_scale):
    scaled = []
    for x, y in points:
        scaled.append([float(x * inv_scale), float(y * inv_scale)])
    return scaled


def clip_bbox_to_image(bbox, w, h):
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return [x1, y1, x2, y2]


# ---------------------------
# feature pipeline
# ---------------------------
def create_feature_pipeline():
    detector = cv2.ORB_create(
        nfeatures=1800,
        scaleFactor=1.2,
        nlevels=8,
        edgeThreshold=15,
        patchSize=31,
        fastThreshold=8,
    )
    return detector, "ORB"


def get_keypoints_and_descriptors(detector, image_gray):
    keypoints, descriptors = detector.detectAndCompute(image_gray, None)
    return keypoints, descriptors


# ---------------------------
# template loading
# ---------------------------
def prepare_templates(labels_dir, detector, max_template_dim=220, min_template_kps=4):
    templates = []

    if not os.path.isdir(labels_dir):
        raise FileNotFoundError(f"labels_dir does not exist: {labels_dir}")

    for root, _, files in os.walk(labels_dir):
        if os.path.abspath(root) == os.path.abspath(labels_dir):
            dbg(f"Scanning root folder (not a label): {root}")
            continue

        label = os.path.basename(root)
        dbg(f"\nScanning label folder: {root} | label={label} | files={len(files)}")

        for filename in files:
            if not filename.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            template_path = os.path.join(root, filename)

            try:
                template_pil = Image.open(template_path)
                rgba = np.array(template_pil.convert("RGBA"))
                template_rgb = rgba[:, :, :3]
                template_alpha = rgba[:, :, 3]

                template_gray = cv2.cvtColor(template_rgb, cv2.COLOR_RGB2GRAY)

                h0, w0 = template_gray.shape[:2]
                if h0 < 6 or w0 < 6:
                    dbg(f"  Skipping tiny template: {filename} ({w0}x{h0})")
                    continue

                template_gray_small, t_scale = resize_with_max_dim(
                    template_gray,
                    max_dim=max_template_dim
                )

                # resize RGB/alpha in the same way
                if t_scale != 1.0:
                    new_w = template_gray_small.shape[1]
                    new_h = template_gray_small.shape[0]
                    template_rgb_small = cv2.resize(template_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    template_alpha_small = cv2.resize(template_alpha, (new_w, new_h), interpolation=cv2.INTER_AREA)
                else:
                    template_rgb_small = template_rgb
                    template_alpha_small = template_alpha

                kp_t, des_t = get_keypoints_and_descriptors(detector, template_gray_small)
                num_kp = 0 if kp_t is None else len(kp_t)
                th, tw = template_gray_small.shape[:2]

                use_features = (
                    kp_t is not None
                    and des_t is not None
                    and len(kp_t) >= min_template_kps
                    and min(tw, th) >= TEMPLATE_MIN_SIDE_FOR_FEATURES
                    and (tw * th) >= TEMPLATE_MIN_AREA_FOR_FEATURES
                )

                dbg(
                    f"  Template: {filename} | orig={w0}x{h0} | resized={tw}x{th} | "
                    f"kps={num_kp} | use_features={use_features}"
                )

                templates.append({
                    "label": label,
                    "filename": filename,
                    "path": template_path,
                    "gray": template_gray_small,
                    "rgb": template_rgb_small,
                    "alpha": template_alpha_small,
                    "kp": kp_t,
                    "des": des_t,
                    "shape": template_gray_small.shape,
                    "template_scale": t_scale,
                    "use_features": use_features,
                })

            except Exception as e:
                print(f"Error preparing {template_path}: {e}")

    return templates


# ---------------------------
# feature matching
# ---------------------------
def match_one_template_feature(
    template,
    screenshot_gray,
    kp_s,
    des_s,
    ratio_thresh=0.85,
    ransac_reproj_threshold=5.0,
):
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    kp_t = template["kp"]
    des_t = template["des"]
    template_gray = template["gray"]
    label = template["label"]
    filename = template["filename"]

    if des_t is None or des_s is None:
        return None
    if len(kp_t) < 4 or len(kp_s) < 4:
        return None

    try:
        raw_matches = matcher.knnMatch(des_t, des_s, k=2)
    except cv2.error as e:
        dbg(f"[FTR {label}/{filename}] matcher error: {e}")
        return None

    good = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            good.append(m)

    dbg(f"[FTR {label}/{filename}] good_matches={len(good)}")

    if len(good) < MIN_GOOD_MATCHES:
        return None

    src_pts = np.float32([kp_t[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_s[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, ransac_reproj_threshold)
    if H is None or mask is None:
        return None

    inlier_mask = mask.ravel().astype(bool)
    num_inliers = int(inlier_mask.sum())
    inlier_ratio = num_inliers / max(len(good), 1)

    dbg(f"[FTR {label}/{filename}] inliers={num_inliers} inlier_ratio={inlier_ratio:.2f}")

    if num_inliers < MIN_INLIERS or inlier_ratio < MIN_INLIER_RATIO:
        return None

    h_t, w_t = template_gray.shape[:2]
    corners = np.float32([
        [0, 0],
        [w_t - 1, 0],
        [w_t - 1, h_t - 1],
        [0, h_t - 1],
    ]).reshape(-1, 1, 2)

    try:
        projected = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    except cv2.error:
        return None

    if not np.isfinite(projected).all():
        return None

    xs = projected[:, 0]
    ys = projected[:, 1]

    x1 = int(np.floor(xs.min()))
    y1 = int(np.floor(ys.min()))
    x2 = int(np.ceil(xs.max()))
    y2 = int(np.ceil(ys.max()))

    h_s, w_s = screenshot_gray.shape[:2]
    bbox = clip_bbox_to_image([x1, y1, x2, y2], w_s, h_s)
    x1, y1, x2, y2 = bbox

    if x2 <= x1 or y2 <= y1:
        return None

    bbox_w = x2 - x1
    bbox_h = y2 - y1
    if bbox_w < 4 or bbox_h < 4:
        return None

    template_area = w_t * h_t
    bbox_area = bbox_w * bbox_h
    area_ratio = bbox_area / max(template_area, 1)

    if area_ratio < 0.05 or area_ratio > 20.0:
        return None

    score = float(inlier_ratio + 0.01 * num_inliers)

    return {
        "label": label,
        "bbox": bbox,
        "score": score,
        "template": filename,
        "num_good_matches": len(good),
        "num_inliers": num_inliers,
        "inlier_ratio": float(inlier_ratio),
        "projected_corners": projected.tolist(),
        "match_type": "feature",
    }


# ---------------------------
# template matching fallback
# ---------------------------
def masked_match_template(search_img, templ_img, mask=None):
    method = cv2.TM_CCOEFF_NORMED
    try:
        if mask is not None:
            result = cv2.matchTemplate(search_img, templ_img, method, mask=mask)
        else:
            result = cv2.matchTemplate(search_img, templ_img, method)
    except cv2.error:
        # some method/mask combos can fail depending on build
        result = cv2.matchTemplate(search_img, templ_img, method)
    return result


def match_one_template_tm(template, screenshot_gray):
    label = template["label"]
    filename = template["filename"]

    template_gray = template["gray"]
    template_alpha = template["alpha"]

    h_s, w_s = screenshot_gray.shape[:2]
    h_t0, w_t0 = template_gray.shape[:2]

    if h_t0 < TM_MIN_SIDE or w_t0 < TM_MIN_SIDE:
        dbg(f"[TM  {label}/{filename}] template too small")
        return None

    screenshot_edges = cv2.Canny(screenshot_gray, 60, 160) if TM_USE_EDGES else None
    template_edges0 = cv2.Canny(template_gray, 60, 160) if TM_USE_EDGES else None

    best = None

    for scale in TM_SCALES:
        w_t = max(1, int(round(w_t0 * scale)))
        h_t = max(1, int(round(h_t0 * scale)))

        if w_t < TM_MIN_SIDE or h_t < TM_MIN_SIDE:
            continue
        if w_t >= w_s or h_t >= h_s:
            continue

        templ_gray = cv2.resize(template_gray, (w_t, h_t), interpolation=cv2.INTER_LINEAR)

        mask = None
        if TM_USE_MASK and template_alpha is not None:
            mask = cv2.resize(template_alpha, (w_t, h_t), interpolation=cv2.INTER_LINEAR)
            _, mask = cv2.threshold(mask, 20, 255, cv2.THRESH_BINARY)
            if cv2.countNonZero(mask) == 0:
                mask = None

        candidates = []

        # grayscale
        res_gray = masked_match_template(screenshot_gray, templ_gray, mask=mask)
        _, max_val_g, _, max_loc_g = cv2.minMaxLoc(res_gray)
        candidates.append(("gray", float(max_val_g), max_loc_g))

        # edge-based
        if TM_USE_EDGES:
            templ_edges = cv2.resize(template_edges0, (w_t, h_t), interpolation=cv2.INTER_LINEAR)
            res_edge = masked_match_template(screenshot_edges, templ_edges, mask=mask)
            _, max_val_e, _, max_loc_e = cv2.minMaxLoc(res_edge)
            candidates.append(("edge", float(max_val_e), max_loc_e))

        for mode, score, max_loc in candidates:
            if best is None or score > best["score"]:
                x1, y1 = max_loc
                x2, y2 = x1 + w_t, y1 + h_t

                bbox = clip_bbox_to_image([x1, y1, x2, y2], w_s, h_s)
                bw = bbox[2] - bbox[0]
                bh = bbox[3] - bbox[1]
                if bw <= 0 or bh <= 0:
                    continue

                area_ratio = (bw * bh) / max(w_t0 * h_t0, 1)
                if area_ratio < TM_MIN_AREA_RATIO or area_ratio > TM_MAX_AREA_RATIO:
                    continue

                best = {
                    "label": label,
                    "bbox": bbox,
                    "score": score,
                    "template": filename,
                    "num_good_matches": 0,
                    "num_inliers": 0,
                    "inlier_ratio": 0.0,
                    "projected_corners": [
                        [bbox[0], bbox[1]],
                        [bbox[2], bbox[1]],
                        [bbox[2], bbox[3]],
                        [bbox[0], bbox[3]],
                    ],
                    "match_type": f"tm_{mode}",
                    "scale": scale,
                }

    if best is None:
        dbg(f"[TM  {label}/{filename}] no candidate")
        return None

    dbg(f"[TM  {label}/{filename}] best_score={best['score']:.3f} type={best['match_type']}")

    if best["score"] < TM_THRESH:
        return None

    return best


# ---------------------------
# hybrid matching
# ---------------------------
def match_one_template_hybrid(
    template,
    screenshot_gray,
    kp_s,
    des_s,
):
    # Prefer template matching for tiny / low-texture icons.
    if USE_HYBRID_MATCHING:
        if not template["use_features"]:
            det = match_one_template_tm(template, screenshot_gray)
            if det is not None:
                return det
            return None

        # try features first
        det = match_one_template_feature(
            template,
            screenshot_gray,
            kp_s,
            des_s,
            ratio_thresh=RATIO_THRESH,
            ransac_reproj_threshold=5.0,
        )
        if det is not None:
            return det

        # fallback to template matching
        det = match_one_template_tm(template, screenshot_gray)
        if det is not None:
            return det
        return None

    # if hybrid disabled, do features only
    return match_one_template_feature(
        template,
        screenshot_gray,
        kp_s,
        des_s,
        ratio_thresh=RATIO_THRESH,
        ransac_reproj_threshold=5.0,
    )


# ---------------------------
# main generation
# ---------------------------
def generate_annotations_for_screenshot(
    screenshot_path,
    labels_dir,
    max_screenshot_dim=1800,
    num_workers=8,
):
    if not os.path.isfile(screenshot_path):
        raise FileNotFoundError(f"screenshot_path does not exist: {screenshot_path}")

    detector, method_name = create_feature_pipeline()
    print(f"Using feature method: {method_name}")

    screenshot_pil = Image.open(screenshot_path).convert("RGB")
    screenshot_rgb = pil_to_cv_rgb(screenshot_pil)
    screenshot_gray_full = cv2.cvtColor(screenshot_rgb, cv2.COLOR_RGB2GRAY)

    screenshot_gray, screenshot_scale = resize_with_max_dim(
        screenshot_gray_full,
        max_dim=max_screenshot_dim,
    )
    inv_scale = 1.0 / screenshot_scale

    screenshot_width, screenshot_height = screenshot_pil.size
    screenshot_name = os.path.splitext(os.path.basename(screenshot_path))[0]

    dbg(f"Screenshot original size: {screenshot_width}x{screenshot_height}")
    dbg(f"Screenshot resized size: {screenshot_gray.shape[1]}x{screenshot_gray.shape[0]}")
    dbg(f"Screenshot scale: {screenshot_scale:.4f}")

    kp_s, des_s = get_keypoints_and_descriptors(detector, screenshot_gray)
    num_s_kp = 0 if kp_s is None else len(kp_s)
    print(f"Screenshot keypoints: {num_s_kp}")

    if des_s is None or kp_s is None or len(kp_s) < 10:
        print("Not enough screenshot features found.")
        return

    templates = prepare_templates(
        labels_dir,
        detector,
        max_template_dim=MAX_TEMPLATE_DIM,
        min_template_kps=MIN_TEMPLATE_KPS,
    )
    print(f"Prepared {len(templates)} usable templates")

    if len(templates) == 0:
        print("No usable templates found. Check your labeled folders and template images.")
        return

    annotations = {
        "image": os.path.basename(screenshot_path),
        "width": screenshot_width,
        "height": screenshot_height,
        "objects": [],
    }

    image_to_draw_on = screenshot_pil.copy()
    draw = ImageDraw.Draw(image_to_draw_on)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    detections = []

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(
                match_one_template_hybrid,
                template,
                screenshot_gray,
                kp_s,
                des_s,
            )
            for template in templates
        ]

        for future in as_completed(futures):
            try:
                det = future.result()
                if det is not None:
                    det["bbox"] = scale_bbox(det["bbox"], inv_scale)
                    det["projected_corners"] = scale_points(det["projected_corners"], inv_scale)
                    detections.append(det)
            except Exception as e:
                print(f"Worker error: {e}")

    print(f"Raw detections before NMS: {len(detections)}")

    detections = nms(detections, iou_thresh=NMS_IOU_THRESH)

    print(f"Detections after NMS: {len(detections)}")

    for det in detections:
        annotations["objects"].append({
            "label": det["label"],
            "bbox": det["bbox"],
            "score": det["score"],
            "template": det["template"],
            "num_good_matches": det["num_good_matches"],
            "num_inliers": det["num_inliers"],
            "inlier_ratio": det["inlier_ratio"],
            "match_type": det.get("match_type", "unknown"),
        })

        draw.rectangle(det["bbox"], outline="red", width=3)

        if DRAW_PROJECTED_QUADS and "projected_corners" in det:
            pts = det["projected_corners"]
            if len(pts) == 4:
                draw.line(
                    [tuple(pts[0]), tuple(pts[1]), tuple(pts[2]), tuple(pts[3]), tuple(pts[0])],
                    fill="yellow",
                    width=2,
                )

        text = f"{det['label']} {det['score']:.2f} {det.get('match_type', '')}"
        text_pos = (det["bbox"][0], max(0, det["bbox"][1] - 14))
        draw.text(text_pos, text, fill="red", font=font)

    output_json_path = os.path.join(annotating_dir, f"{screenshot_name}.json")
    with open(output_json_path, "w") as f:
        json.dump(annotations, f, indent=2)

    output_image_path = os.path.join(drawing_dir, f"{screenshot_name}_annotated.png")
    image_to_draw_on.save(output_image_path)

    print(f"\n[{screenshot_name}] Saved {len(annotations['objects'])} matches")
    print(f"  -> JSON:  {output_json_path}")
    print(f"  -> Image: {output_image_path}\n")

    if len(annotations["objects"]) == 0:
        print("No matches found.")
        print("Try next:")
        print("  - raise MAX_SCREENSHOT_DIM to 2600")
        print("  - lower TM_THRESH to 0.72")
        print("  - widen TM_SCALES to np.linspace(0.65, 1.5, 18)")
        print("  - use tighter icon crops in labels_dir")
        print("  - keep transparent PNG templates when possible")


if __name__ == "__main__":
    generate_annotations_for_screenshot(
        screenshot_path=screenshot_path,
        labels_dir=labels_dir,
        max_screenshot_dim=MAX_SCREENSHOT_DIM,
        num_workers=NUM_WORKERS,
    )