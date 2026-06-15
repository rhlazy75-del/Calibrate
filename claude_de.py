import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque

# ===== ตั้งค่า =====
CAM_LEFT   = 1
CAM_RIGHT  = 0
CALIB_FILE = r"C:\GEO\Cali\calibration_14.npz"
MODEL_NAME = "yolo11n.pt"

MIN_DEPTH  = 0.3
MAX_DEPTH  = 10.0

TARGET_CLASSES = {
    0: "person", 2: "car", 9: "traffic light",
    11: "stop sign", 56: "chair", 60: "dining table"
}

# ===================================================================
#  CORRECTION FACTOR  ← ปรับตัวนี้จนระยะตรง
#  วิธีหา: วางของที่รู้ระยะ (เช่น 60cm) แล้ว:
#    CORRECTION = ระยะจริง / ระยะที่โปรแกรมแสดง
#    เช่น จริง 0.60m โปรแกรมแสดง 1.24m → CORRECTION = 0.60/1.24 = 0.484
# ===================================================================
CORRECTION = 0.484   # ← แก้ตัวเลขนี้

# ===== โหลด Calibration =====
print("กำลังโหลดไฟล์คาลิเบรต...")
try:
    cal = np.load(CALIB_FILE)
    K_l, D_l = cal["K_l"], cal["D_l"]
    K_r, D_r = cal["K_r"], cal["D_r"]
    R_l, R_r = cal["R_l"], cal["R_r"]
    P_l, P_r = cal["P_l"], cal["P_r"]
    Q        = cal["Q"]

    fx          = abs(float(Q[2, 3]))
    Tx          = abs(1.0 / float(Q[3, 2]))
    if Tx < 1.0:
        baseline_mm = Tx * 1000.0
    else:
        baseline_mm = Tx

    DEPTH_SCALE = fx * baseline_mm / 1000.0

    print(f"  Focal length : {fx:.1f} px")
    print(f"  Baseline     : {baseline_mm:.1f} mm ({baseline_mm/10:.1f} cm)")
    print(f"  DEPTH_SCALE  : {DEPTH_SCALE:.2f}")
    print(f"  CORRECTION   : {CORRECTION:.3f}  →  eff. scale = {DEPTH_SCALE*CORRECTION:.2f}")

except FileNotFoundError:
    print("  ไม่พบไฟล์ calibration")
    exit()

# ===== Rectification Maps =====
img_size = (1280, 720)
map_l1, map_l2 = cv2.initUndistortRectifyMap(K_l, D_l, R_l, P_l, img_size, cv2.CV_16SC2)
map_r1, map_r2 = cv2.initUndistortRectifyMap(K_r, D_r, R_r, P_r, img_size, cv2.CV_16SC2)

# ===== Stereo Matcher =====
b_size = 5
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=b_size,
    P1=8  * 3 * b_size**2,
    P2=32 * 3 * b_size**2,
    disp12MaxDiff=1,
    uniquenessRatio=15,
    speckleWindowSize=100,
    speckleRange=2,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

try:
    wls_filter   = cv2.ximgproc.createDisparityWLSFilter(matcher_left=stereo)
    stereo_right = cv2.ximgproc.createRightMatcher(stereo)
    wls_filter.setLambda(8000)
    wls_filter.setSigmaColor(1.5)
    USE_WLS = True
    print("  WLS filter   : ON")
except AttributeError:
    USE_WLS = False
    print("  WLS filter   : OFF (ติดตั้ง opencv-contrib-python เพื่อเปิดใช้)")

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# ===== โหลด YOLO =====
print(f"กำลังโหลดโมเดล {MODEL_NAME}...")
model = YOLO(MODEL_NAME)
print("ระบบพร้อม!  Q=ออก | R=Rect | D=Debug | C=Calibrate mode")

# ===== เปิดกล้อง =====
cap_l = cv2.VideoCapture(CAM_LEFT,  cv2.CAP_DSHOW)
cap_r = cv2.VideoCapture(CAM_RIGHT, cv2.CAP_DSHOW)
for cap in [cap_l, cap_r]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 5)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_EXPOSURE,     -7)
    cap.set(cv2.CAP_PROP_BRIGHTNESS,   98)
    cap.set(cv2.CAP_PROP_CONTRAST,     98)

frame_count  = 0
last_results = []
show_rect    = False
show_debug   = False
calib_mode   = False   # กด C เพื่อดู raw disparity ตรงกลางภาพ

dist_history = defaultdict(lambda: deque(maxlen=5))
# temporal buffer for disparity frames to reduce frame-to-frame noise
disp_history = deque(maxlen=3)
# temporal buffer for depth visualization to stabilize color flicker
depth_vis_history = deque(maxlen=5)


def get_distance_robust(disp_map, x1, y1, x2, y2):
    bw = x2 - x1
    bh = y2 - y1
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    pw = max(20, int(bw * 0.30))
    ph = max(20, int(bh * 0.30))

    results = []
    patches = []
    # try to use temporal median of disparity frames (reduces noise)
    use_temporal = ('disp_history' in globals() and len(disp_history) > 0)
    median_full = None
    if use_temporal:
        stacked = [d for d in disp_history if d.shape == disp_map.shape]
        if stacked:
            median_full = np.median(np.stack(stacked, axis=0), axis=0)

    for (pcx, pcy) in [(cx, cy),
                       (cx, cy + int(bh * 0.15)),
                       (cx, cy - int(bh * 0.10))]:
        rx1 = max(0, pcx - pw // 2)
        rx2 = min(disp_map.shape[1], pcx + pw // 2)
        ry1 = max(0, pcy - ph // 2)
        ry2 = min(disp_map.shape[0], pcy + ph // 2)
        patches.append((rx1, ry1, rx2, ry2))

        if median_full is not None:
            patch = median_full[ry1:ry2, rx1:rx2]
        else:
            patch = disp_map[ry1:ry2, rx1:rx2]

        valid = patch[patch > 2.0]
        if len(valid) < 5:
            continue

        lo, hi = np.percentile(valid, [15, 85])
        filtered = valid[(valid >= lo) & (valid <= hi)]
        if len(filtered) < 3:
            continue

        d_median = np.median(filtered)
        if d_median > 2.0:
            z = (DEPTH_SCALE * CORRECTION) / d_median
            results.append(z)

    if not results:
        return -1.0, patches, 0.0

    final_dist = float(np.median(results))
    # คืน raw disparity ที่ center ด้วย (ใช้ debug) - ใช้ temporal median ถ้ามี
    if median_full is not None and 0 <= cy < median_full.shape[0] and 0 <= cx < median_full.shape[1]:
        raw_d = float(median_full[cy, cx])
    else:
        raw_d = float(disp_map[cy, cx]) if 0 <= cy < disp_map.shape[0] and 0 <= cx < disp_map.shape[1] else 0.0

    if not (MIN_DEPTH <= final_dist <= MAX_DEPTH):
        return -1.0, patches, raw_d

    return final_dist, patches, raw_d


def smooth_distance(key, new_dist):
    hist = dist_history[key]
    if new_dist > 0:
        hist.append(new_dist)
    if not hist:
        return new_dist
    weights = np.arange(1, len(hist) + 1, dtype=float)
    weights /= weights.sum()
    return float(np.dot(weights, list(hist)))


def get_distance_from_depth(depth_m, x1, y1, x2, y2):
    """Compute distance (meters) directly from depth map inside bbox.
    Returns median depth in bbox after percentile filtering, or -1.0 if invalid."""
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


while True:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()
    if not ret_l or not ret_r:
        print("ไม่พบกล้อง")
        break

    rect_l = cv2.remap(frame_l, map_l1, map_l2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, map_r1, map_r2, cv2.INTER_LINEAR)

    if show_rect:
        stack = np.hstack((rect_l, rect_r))
        for y in range(0, 720, 50):
            cv2.line(stack, (0, y), (2560, y), (0, 255, 0), 1)
        cv2.imshow("Rect Check (R=ปิด)", cv2.resize(stack, (1400, 400)))

    gray_l = clahe.apply(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY))
    gray_r = clahe.apply(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY))

    if USE_WLS:
        disp_left  = stereo.compute(gray_l, gray_r)
        disp_right = stereo_right.compute(gray_r, gray_l)
        disp_raw   = wls_filter.filter(disp_left, gray_l, None, disp_right)
    else:
        disp_raw = stereo.compute(gray_l, gray_r)

    disp = disp_raw.astype(np.float32) / 16.0
    # quick spatial denoise
    disp = cv2.medianBlur(disp, 3)

    # append to temporal buffer (helps get_distance_robust use temporal median)
    try:
        disp_history.append(disp.copy())
    except Exception:
        pass

    # temporal median across last few frames (reduces flicker)
    if len(disp_history) > 1:
        stacked = [d for d in disp_history if d.shape == disp.shape]
        if len(stacked) > 0:
            disp = np.median(np.stack(stacked, axis=0), axis=0).astype(np.float32)

    # invalidate tiny disparities
    disp[disp < 2.0] = 0.0

    # Depth map (meters)
    with np.errstate(divide='ignore', invalid='ignore'):
        depth_m = np.where(disp > 2.0, (DEPTH_SCALE * CORRECTION) / disp, 0.0)

    # spatial smoothing while preserving edges
    try:
        depth_m = cv2.bilateralFilter(depth_m.astype(np.float32), 5, 1.5, 5)
    except Exception:
        pass

    valid_mask = (depth_m > MIN_DEPTH) & (depth_m < MAX_DEPTH)
    depth_vis  = np.zeros(disp.shape, dtype=np.uint8)
    depth_vis[valid_mask] = np.clip(
        (depth_m[valid_mask] - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH) * 255, 0, 255
    ).astype(np.uint8)

    # close small holes to reduce speckle
    try:
        kernel = np.ones((5, 5), np.uint8)
        depth_vis = cv2.morphologyEx(depth_vis, cv2.MORPH_CLOSE, kernel)
    except Exception:
        pass

    # prepare detection mask (filled by YOLO loop)
    mask_detect = np.zeros(depth_vis.shape, dtype=np.uint8)

    # YOLO
    output = rect_l.copy()
    frame_count += 1
    if frame_count % 3 == 0:
        results      = model(rect_l, verbose=False, conf=0.4)
        last_results = results[0].boxes

    for det in last_results:
        cls_id = int(det.cls[0])
        if cls_id not in TARGET_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, det.xyxy[0])
        conf  = float(det.conf[0])
        label = TARGET_CLASSES[cls_id]
        cx    = (x1 + x2) // 2
        cy    = (y1 + y2) // 2

        grid_x = cx // 80
        grid_y = cy // 80
        track_key = f"{cls_id}_{grid_x}_{grid_y}"

        # mark detected area for masked visualization
        try:
            mask_detect[y1:y2, x1:x2] = 1
        except Exception:
            pass

        # compute distance from depth map (meters)
        raw_dist_depth = get_distance_from_depth(depth_m, x1, y1, x2, y2)
        dist = smooth_distance(track_key, raw_dist_depth)

        # if debug requested, also compute disparity-based patches for visualization
        if show_debug:
            raw_dist, patches, raw_d = get_distance_robust(disp, x1, y1, x2, y2)
        else:
            patches = []
            raw_d = 0.0

        if dist < 0 or dist > MAX_DEPTH:
            color     = (128, 128, 128)
            dist_text = "?"
        else:
            dist_text = f"{dist:.2f}m"
            if dist < 1.5:
                color = (0, 0, 255)
            elif dist < 4.0:
                color = (0, 165, 255)
            else:
                color = (0, 255, 0)

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        if show_debug:
            for (px1, py1, px2, py2) in patches:
                cv2.rectangle(output, (px1, py1), (px2, py2), (255, 255, 0), 1)
            cv2.putText(output, f"d={raw_d:.1f}px raw={raw_dist:.2f}m",
                        (x1, y2 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 0), 1)

        tag = f"{label} {dist_text} ({conf:.0%})"
        tw  = len(tag) * 9
        cv2.rectangle(output, (x1, y1 - 24), (x1 + tw, y1), color, -1)
        cv2.putText(output, tag, (x1 + 2, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.drawMarker(output, (cx, cy), color, cv2.MARKER_CROSS, 15, 2)

    # HUD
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

    depth_color = cv2.applyColorMap(255 - stable_vis, cv2.COLORMAP_JET)
    depth_color[stable_vis == 0] = [20, 20, 20]

    hud = f"scale={DEPTH_SCALE:.1f}  corr={CORRECTION:.3f}  eff={DEPTH_SCALE*CORRECTION:.2f}  bl={baseline_mm/10:.1f}cm  fx={fx:.0f}px"
    cv2.putText(output, hud, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    # Calibrate mode: แสดง disparity ตรงกลางภาพ
    if calib_mode:
        h, w = disp.shape
        cy_c, cx_c = h // 2, w // 2
        center_disp = float(disp[cy_c, cx_c])
        center_z    = (DEPTH_SCALE * CORRECTION) / center_disp if center_disp > 2 else -1
        info1 = f"CENTER disp={center_disp:.1f}px  Z={center_z:.3f}m"
        info2 = f"ถ้าจริง=0.60m → CORRECTION={0.60/center_z:.3f}" if center_z > 0 else ""
        cv2.putText(output, info1, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(output, info2, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.drawMarker(output, (cx_c, cy_c), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)

    cv2.imshow("YOLO Stereo Detection", cv2.resize(output, (960, 540)))
    cv2.imshow("Depth Map (ใกล้=แดง  ไกล=น้ำเงิน)", cv2.resize(depth_color, (640, 360)))

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        show_rect = not show_rect
        if not show_rect:
            cv2.destroyWindow("Rect Check (R=ปิด)")
    elif key == ord('d'):
        show_debug = not show_debug
    elif key == ord('c'):
        calib_mode = not calib_mode

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()