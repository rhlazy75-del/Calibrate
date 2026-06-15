import cv2
import numpy as np
from ultralytics import YOLO

# ===== ตั้งค่า =====
CAM_LEFT   = 1
CAM_RIGHT  = 0
CALIB_FILE = "C:\GEO\Cali\calibration_28_1.npz"
MODEL_NAME = "yolo11n.pt"
MIN_DEPTH  = 0.3
MAX_DEPTH  = 10.0

TARGET_CLASSES = {
    0: "person", 2: "car", 9: "traffic light",
    11: "stop sign", 56: "chair", 60: "dining table"
}

# ===== โหลด Calibration =====
print("โหลด calibration...")
try:
    cal = np.load(CALIB_FILE)
    K_l, D_l = cal["K_l"], cal["D_l"]
    K_r, D_r = cal["K_r"], cal["D_r"]
    R_l, R_r = cal["R_l"], cal["R_r"]
    P_l, P_r = cal["P_l"], cal["P_r"]
    Q        = cal["Q"]
    print("  โหลด calibration.npz สำเร็จ")
except FileNotFoundError:
    print("  ไม่พบ calibration.npz → ใช้ค่าประมาณ")
    fx = 1100.0
    K_l = K_r = np.array([[fx,0,640],[0,fx,360],[0,0,1]], dtype=np.float64)
    D_l = D_r = np.zeros(5)
    baseline = 0.141
    Q = np.float64([[1,0,0,-640],
                    [0,1,0,-360],
                    [0,0,0, fx],
                    [0,0,-1/baseline, 0]])
    R_l = R_r = np.eye(3)
    P_l = np.hstack([K_l, np.zeros((3,1))])
    P_r = np.hstack([K_r, np.zeros((3,1))])

# ===== เตรียม Rectification Maps =====
img_size = (1280, 720)
map_l1, map_l2 = cv2.initUndistortRectifyMap(K_l, D_l, R_l, P_l, img_size, cv2.CV_16SC2)
map_r1, map_r2 = cv2.initUndistortRectifyMap(K_r, D_r, R_r, P_r, img_size, cv2.CV_16SC2)

# ===== Stereo Matcher =====
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=256,
    blockSize=11,
    P1=8 * 3 * 11**2,
    P2=32 * 3 * 11**2,
    disp12MaxDiff=1,
    uniquenessRatio=5,
    speckleWindowSize=100,
    speckleRange=32,
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

# CLAHE ช่วยปรับแสง
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))

# ===== โหลด YOLO =====
print(f"โหลด {MODEL_NAME}...")
model = YOLO(MODEL_NAME)
print("พร้อม! กด Q เพื่อออก")

# ===== เปิดกล้อง =====
cap_l = cv2.VideoCapture(CAM_LEFT,  cv2.CAP_DSHOW)
cap_r = cv2.VideoCapture(CAM_RIGHT, cv2.CAP_DSHOW)
for cap in [cap_l, cap_r]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

frame_count = 0
last_results = []

while True:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()
    if not ret_l or not ret_r:
        print("ไม่พบกล้อง")
        break

    # Rectify
    rect_l = cv2.remap(frame_l, map_l1, map_l2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, map_r1, map_r2, cv2.INTER_LINEAR)

    # CLAHE + Disparity
    gray_l = clahe.apply(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY))
    gray_r = clahe.apply(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY))
    disp   = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
    pts3d  = cv2.reprojectImageTo3D(disp, Q)
    depth  = pts3d[:, :, 2]

    # Depth Map
    depth_vis = np.clip(depth, MIN_DEPTH, MAX_DEPTH)
    depth_vis = ((depth_vis - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH) * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(255 - depth_vis, cv2.COLORMAP_JET)

    # YOLO ทุก 3 เฟรม
    output = rect_l.copy()
    frame_count += 1
    if frame_count % 3 == 0:
        results = model(rect_l, verbose=False, conf=0.4)
        last_results = results[0].boxes

    for det in last_results:
        cls_id = int(det.cls[0])
        if cls_id not in TARGET_CLASSES:
            continue

        x1, y1, x2, y2 = map(int, det.xyxy[0])
        conf = float(det.conf[0])
        label = TARGET_CLASSES[cls_id]

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        patch = depth[max(0,cy-10):cy+10, max(0,cx-10):cx+10]
        valid = patch[(patch > MIN_DEPTH) & (patch < MAX_DEPTH)]
        dist = float(np.median(valid)) if len(valid) > 0 else -1

        if dist < 0:
            color = (128, 128, 128)
            dist_text = "?"
        elif dist < 2:
            color = (0, 0, 255)
            dist_text = f"{dist:.1f}m"
        elif dist < 5:
            color = (0, 165, 255)
            dist_text = f"{dist:.1f}m"
        else:
            color = (0, 255, 0)
            dist_text = f"{dist:.1f}m"

        cv2.rectangle(output, (x1,y1), (x2,y2), color, 2)
        tag = f"{label} {dist_text} ({conf:.0%})"
        cv2.rectangle(output, (x1, y1-22), (x1+len(tag)*9, y1), color, -1)
        cv2.putText(output, tag, (x1+2, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1)
        cv2.drawMarker(output, (cx, cy), color, cv2.MARKER_CROSS, 15, 2)

    cv2.imshow("Left Frame + Detection", cv2.resize(output, (960, 540)))
    cv2.imshow("Depth Map", cv2.resize(depth_color, (640, 360)))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()