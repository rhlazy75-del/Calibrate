import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont
import os
from collections import defaultdict, deque

# ===== ตั้งค่า =====
CAM_LEFT   = 1
CAM_RIGHT  = 0
CALIB_FILE = r"C:\GEO\Cali\calibration_14.npz"
MODEL_NAME = "yolo11n.pt"
CORRECTION = 0.484

MIN_DEPTH  = 0.3
MAX_DEPTH  = 10.0

TARGET_CLASSES = {
    0: "person", 2: "car", 9: "traffic light",
    11: "stop sign", 56: "chair", 60: "dining table"
}

# smoothing history per spatial grid/key to reduce fluctuation of measured distance
dist_history = defaultdict(lambda: deque(maxlen=5))
# temporal buffer for visualization
depth_vis_history = deque(maxlen=5)

# ===== ฟังก์ชันวาดข้อความภาษาไทย (ไม่เป็น ???) =====
# หา font ที่มีในระบบ
THAI_FONTS = [
    r"C:\Windows\Fonts\THSarabunNew.ttf",
    r"C:\Windows\Fonts\Tahoma.ttf",
    r"C:\Windows\Fonts\Arial.ttf",
]
_font_path = None
for f in THAI_FONTS:
    if os.path.exists(f):
        _font_path = f
        break

def put_thai(img, text, pos, size=22, color=(255,255,255), bg=None):
    """วาดข้อความรองรับภาษาไทยบน OpenCV image"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype(_font_path, size) if _font_path else ImageFont.load_default()
    except:
        font = ImageFont.load_default()

    x, y = pos
    if bg is not None:
        bbox = draw.textbbox((x, y), text, font=font)
        draw.rectangle([bbox[0]-3, bbox[1]-2, bbox[2]+3, bbox[3]+2], fill=bg)
    draw.text((x, y), text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

# ===== โหลด Calibration =====
print("โหลดไฟล์ calibration...")
try:
    cal = np.load(CALIB_FILE)
    K_l, D_l = cal["K_l"], cal["D_l"]
    K_r, D_r = cal["K_r"], cal["D_r"]
    R_l, R_r = cal["R_l"], cal["R_r"]
    P_l, P_r = cal["P_l"], cal["P_r"]
    Q        = cal["Q"]
    fx          = abs(float(Q[2, 3]))
    Tx          = abs(1.0 / float(Q[3, 2]))
    baseline_mm = Tx * 1000.0 if Tx < 1.0 else Tx
    DEPTH_SCALE = fx * baseline_mm / 1000.0
    print(f"  fx={fx:.1f}px  baseline={baseline_mm/10:.1f}cm  scale={DEPTH_SCALE:.2f}")
except FileNotFoundError:
    print("ไม่พบไฟล์ calibration"); exit()

# ===== Rectification Maps =====
IMG_SIZE = (1280, 720)
map_l1, map_l2 = cv2.initUndistortRectifyMap(K_l, D_l, R_l, P_l, IMG_SIZE, cv2.CV_16SC2)
map_r1, map_r2 = cv2.initUndistortRectifyMap(K_r, D_r, R_r, P_r, IMG_SIZE, cv2.CV_16SC2)

# ===== Stereo Matcher =====
b_size = 5
stereo = cv2.StereoSGBM_create(
    minDisparity=0, numDisparities=128, blockSize=b_size,
    P1=8*3*b_size**2, P2=32*3*b_size**2,
    disp12MaxDiff=1, uniquenessRatio=15,
    speckleWindowSize=200,   # เพิ่มขึ้น → ลด speckle noise
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# WLS filter สำคัญมาก → เติม holes
try:
    wls_filter   = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo)
    stereo_right = cv2.ximgproc.createRightMatcher(stereo)
    wls_filter.setLambda(12000)    # เพิ่มจาก 8000 → edge preserve ดีขึ้น
    wls_filter.setSigmaColor(1.2)
    USE_WLS = True
    print("  WLS filter: ON")
except AttributeError:
    USE_WLS = False
    print("  WLS: OFF — pip install opencv-contrib-python")

# Hole filling เพิ่มเติม (inpainting เฉพาะบริเวณ holes)
def fill_holes(disp):
    """เติม holes ใน disparity map ด้วย inpainting"""
    mask = (disp < 1.0).astype(np.uint8) * 255
    # เฉพาะบริเวณที่รายล้อมด้วย valid pixel (ไม่ใช่ขอบ)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask_inner = cv2.erode(mask, kernel, iterations=1)
    if mask_inner.any():
        disp_u8 = np.clip(disp * 2, 0, 255).astype(np.uint8)
        filled  = cv2.inpaint(disp_u8, mask_inner, 5, cv2.INPAINT_NS)
        disp_out = disp.copy()
        disp_out[mask_inner > 0] = filled[mask_inner > 0].astype(np.float32) / 2.0
        return disp_out
    return disp

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

print(f"โหลดโมเดล {MODEL_NAME}...")
model = YOLO(MODEL_NAME)

# ===== เปิดกล้อง =====
cap_l = cv2.VideoCapture(CAM_LEFT,  cv2.CAP_DSHOW)
cap_r = cv2.VideoCapture(CAM_RIGHT, cv2.CAP_DSHOW)
for cap in [cap_l, cap_r]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_EXPOSURE,     -7)
    cap.set(cv2.CAP_PROP_BRIGHTNESS,   98)
    cap.set(cv2.CAP_PROP_CONTRAST,     98)

print("\nพร้อมแล้ว!  SPACE=ถ่าย  S=บันทึก  Q=ออก")

save_counter = 0
show_result  = False
last_output  = None
last_depth   = None


def get_distance(disp_map, x1, y1, x2, y2, cls_id=None):
    bw, bh = x2-x1, y2-y1
    cx, cy = (x1+x2)//2, (y1+y2)//2
    pw = max(20, int(bw*0.30))
    ph = max(20, int(bh*0.30))
    results = []
    for pcx, pcy in [(cx, cy), (cx, cy+int(bh*0.15)), (cx, cy-int(bh*0.10))]:
        rx1=max(0,pcx-pw//2); rx2=min(disp_map.shape[1],pcx+pw//2)
        ry1=max(0,pcy-ph//2); ry2=min(disp_map.shape[0],pcy+ph//2)
        patch = disp_map[ry1:ry2, rx1:rx2]
        valid = patch[patch > 2.0]
        if len(valid) < 5: continue
        lo, hi = np.percentile(valid, [15, 85])
        filtered = valid[(valid>=lo)&(valid<=hi)]
        if len(filtered) < 3: continue
        d = np.median(filtered)
        if d > 2.0: results.append((DEPTH_SCALE*CORRECTION)/d)
    if not results:
        raw_dist = -1.0
    else:
        raw_dist = float(np.median(results))

    # if class id provided, smooth per spatial grid to reduce jitter
    if cls_id is not None and raw_dist > 0:
        grid_x = cx // 80
        grid_y = cy // 80
        key = f"{cls_id}_{grid_x}_{grid_y}"
        hist = dist_history[key]
        hist.append(raw_dist)
        # compute weighted average (recent values heavier)
        weights = np.arange(1, len(hist)+1, dtype=float)
        weights /= weights.sum()
        smooth = float(np.dot(weights, list(hist)))
        return smooth if MIN_DEPTH <= smooth <= MAX_DEPTH else -1.0

    return raw_dist if MIN_DEPTH <= raw_dist <= MAX_DEPTH else -1.0


def make_depth_colormap(disp):
    """สร้าง depth map สีสวย พร้อม scalebar"""
    with np.errstate(divide='ignore', invalid='ignore'):
        depth_m = np.where(disp > 2.0, (DEPTH_SCALE*CORRECTION)/disp, 0.0)

    valid = (depth_m > MIN_DEPTH) & (depth_m < MAX_DEPTH)
    vis   = np.zeros(disp.shape, np.uint8)
    vis[valid] = np.clip(
        (depth_m[valid]-MIN_DEPTH)/(MAX_DEPTH-MIN_DEPTH)*255, 0, 255
    ).astype(np.uint8)

    colored = cv2.applyColorMap(255-vis, cv2.COLORMAP_JET)
    colored[~valid] = [20, 20, 20]

    # Scale bar ด้านซ้าย
    bar_h = colored.shape[0]
    for i in range(bar_h):
        val = int((1 - i/bar_h) * 255)
        colored[i, :8] = cv2.applyColorMap(np.array([[val]], np.uint8),
                                            cv2.COLORMAP_JET)[0, 0]
    for dist_m, label in [(MIN_DEPTH, f"{MIN_DEPTH:.1f}m"),
                           (MAX_DEPTH/2, f"{MAX_DEPTH/2:.0f}m"),
                           (MAX_DEPTH,   f"{MAX_DEPTH:.0f}m")]:
        pct = (dist_m - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH)
        y   = int((1-pct) * bar_h)
        cv2.putText(colored, label, (12, max(y,10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
    return colored


def get_distance_from_depth(depth_m, x1, y1, x2, y2):
    """Compute median depth (meters) inside bbox using depth map."""
    h, w = depth_m.shape
    rx1 = max(0, x1); rx2 = min(w, x2)
    ry1 = max(0, y1); ry2 = min(h, y2)
    if rx2 <= rx1 or ry2 <= ry1:
        return -1.0
    patch = depth_m[ry1:ry2, rx1:rx2]
    valid = patch[(patch > MIN_DEPTH) & (patch < MAX_DEPTH)]
    if valid.size < 5:
        return -1.0
    lo, hi = np.percentile(valid, [15, 85])
    filtered = valid[(valid >= lo) & (valid <= hi)]
    if filtered.size < 3:
        return -1.0
    d_med = float(np.median(filtered))
    return d_med if MIN_DEPTH <= d_med <= MAX_DEPTH else -1.0


def analyze(frame_l, frame_r):
    rect_l = cv2.remap(frame_l, map_l1, map_l2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, map_r1, map_r2, cv2.INTER_LINEAR)

    gray_l = clahe.apply(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY))
    gray_r = clahe.apply(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY))

    # Disparity
    if USE_WLS:
        dl = stereo.compute(gray_l, gray_r)
        dr = stereo_right.compute(gray_r, gray_l)
        disp_raw = wls_filter.filter(dl, gray_l, None, dr)
    else:
        disp_raw = stereo.compute(gray_l, gray_r)

    disp = disp_raw.astype(np.float32) / 16.0
    disp = cv2.medianBlur(disp.astype(np.float32), 3)
    disp[disp < 2.0] = 0.0
    disp = fill_holes(disp)   # ← เติม holes

    # compute depth map (meters) and visualization (grayscale 0-255)
    with np.errstate(divide='ignore', invalid='ignore'):
        depth_m = np.where(disp > 2.0, (DEPTH_SCALE*CORRECTION)/disp, 0.0)

    valid = (depth_m > MIN_DEPTH) & (depth_m < MAX_DEPTH)
    depth_vis = np.zeros(disp.shape, np.uint8)
    depth_vis[valid] = np.clip(
        (depth_m[valid]-MIN_DEPTH)/(MAX_DEPTH-MIN_DEPTH)*255, 0, 255
    ).astype(np.uint8)

    # prepare output and detection mask
    output = rect_l.copy()
    mask_detect = np.zeros(depth_vis.shape, dtype=np.uint8)
    detections = []

    # YOLO
    results    = model(rect_l, verbose=False, conf=0.4)
    for det in results[0].boxes:
        cls_id = int(det.cls[0])
        if cls_id not in TARGET_CLASSES:
            continue

        x1,y1,x2,y2 = map(int, det.xyxy[0])
        conf  = float(det.conf[0])
        label = TARGET_CLASSES[cls_id]
        cx,cy = (x1+x2)//2, (y1+y2)//2

        # mark mask
        try:
            mask_detect[y1:y2, x1:x2] = 1
        except Exception:
            pass

        # compute distance from depth map
        raw_d = get_distance_from_depth(depth_m, x1, y1, x2, y2)

        # smoothing per-grid (reuse dist_history)
        if raw_d > 0:
            grid_x = cx // 80
            grid_y = cy // 80
            key = f"{cls_id}_{grid_x}_{grid_y}"
            hist = dist_history[key]
            hist.append(raw_d)
            weights = np.arange(1, len(hist)+1, dtype=float)
            weights /= weights.sum()
            dist = float(np.dot(weights, list(hist)))
        else:
            dist = -1.0

        if dist < 0:
            color, dist_text = (128,128,128), "?"
        else:
            dist_text = f"{dist:.2f}m"
            color = (0,0,255) if dist<1.5 else (0,165,255) if dist<4.0 else (0,255,0)

        cv2.rectangle(output, (x1,y1),(x2,y2), color, 2)
        tag = f"{label}  {dist_text}  ({conf:.0%})"
        output = put_thai(output, tag, (x1+2, y1-26), size=20, color=(255,255,255), bg=color)
        cv2.drawMarker(output, (cx,cy), color, cv2.MARKER_CROSS, 15, 2)

        detections.append((label, dist, conf))

    # Mask depth_vis to detected regions only, then temporal smooth visualization
    masked_vis = depth_vis.copy()
    try:
        masked_vis[mask_detect == 0] = 0
    except Exception:
        pass

    try:
        depth_vis_history.append(masked_vis.copy())
    except Exception:
        pass

    if len(depth_vis_history) > 1:
        stacks = [d for d in depth_vis_history if d.shape == masked_vis.shape]
        if stacks:
            stable_vis = np.median(np.stack(stacks, axis=0), axis=0).astype(np.uint8)
        else:
            stable_vis = masked_vis
    else:
        stable_vis = masked_vis

    depth_color = cv2.applyColorMap(255-stable_vis, cv2.COLORMAP_JET)
    depth_color[stable_vis == 0] = [20,20,20]

    # summary in terminal
    print(f"\n{'='*40}")
    print(f"  พบ {len(detections)} วัตถุ")
    for lbl, d, c in sorted(detections, key=lambda x: x[1] if x[1]>0 else 999):
        print(f"  {lbl:<15} {f'{d:.2f}m' if d>0 else 'วัดไม่ได้':<8}  conf={c:.0%}")
    print(f"{'='*40}")

    return output, depth_color


# ===== Main Loop =====
while True:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()
    if not ret_l or not ret_r:
        print("ไม่พบกล้อง"); break

    if not show_result:
        preview = cv2.resize(frame_l, (960, 540))
        # HUD ภาษาอังกฤษ (หน้า preview ไม่จำเป็นต้องไทย)
        cv2.putText(preview, "PREVIEW  |  SPACE=Capture  Q=Quit",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        h,w = preview.shape[:2]
        cv2.rectangle(preview, (w//2-120,h//2-80),(w//2+120,h//2+80),(0,255,255),1)
        cv2.imshow("Stereo Capture + Analyze", preview)

    else:
        if last_output is not None:
            result_show = cv2.resize(last_output, (960,540))
            result_show = put_thai(result_show,
                "ผลลัพธ์  |  SPACE=ถ่ายใหม่   S=บันทึก   Q=ออก",
                (10,8), size=22, color=(0,255,255))
            cv2.imshow("Stereo Capture + Analyze", result_show)
            cv2.imshow("Depth Map", cv2.resize(last_depth, (480,270)))

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord(' '):
        if not show_result:
            print("กำลังวิเคราะห์...")
            flash = np.ones_like(frame_l)*255
            cv2.imshow("Stereo Capture + Analyze", cv2.resize(flash,(960,540)))
            cv2.waitKey(80)
            last_output, last_depth = analyze(frame_l, frame_r)
            show_result = True
        else:
            show_result = False
            cv2.destroyWindow("Depth Map")

    elif key == ord('s') and show_result and last_output is not None:
        save_counter += 1
        cv2.imwrite(f"result_{save_counter:03d}.jpg", last_output)
        cv2.imwrite(f"depth_{save_counter:03d}.jpg",  last_depth)
        print(f"บันทึกแล้ว: result_{save_counter:03d}.jpg")

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()
print("ปิดโปรแกรม")