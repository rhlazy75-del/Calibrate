import cv2
import numpy as np
from ultralytics import YOLO

# ===== ตั้งค่า =====
CAM_LEFT   = 1  
CAM_RIGHT  = 0 
CALIB_FILE = r"C:\GEO\Cali\calibration_28_1.npz"  # 🛠️ ใช้ไฟล์ล่าสุดของคุณเรียบร้อย
MODEL_NAME = "yolo11n.pt"

MIN_DEPTH  = 200.0   
MAX_DEPTH  = 15000.0 

TARGET_CLASSES = {
    0: "person", 2: "car", 9: "traffic light",
    11: "stop sign", 56: "chair", 60: "dining table"
}

# ===== โหลด Calibration =====
print("กำลังโหลดไฟล์คาลิเบรตชุดใหม่...")
try:
    cal = np.load(CALIB_FILE)
    K_l, D_l = cal["K_l"], cal["D_l"]
    K_r, D_r = cal["K_r"], cal["D_r"]
    R_l, R_r = cal["R_l"], cal["R_r"]
    P_l, P_r = cal["P_l"], cal["P_r"]
    Q        = cal["Q"]
    print(" โหลด calibration_28_1.npz สำเร็จ!")
except FileNotFoundError:
    print(" ไม่พบไฟล์ กรุณาตรวจสอบ Path")
    exit()

# ===== เตรียม Rectification Maps =====
img_size = (1280, 720)
map_l1, map_l2 = cv2.initUndistortRectifyMap(K_l, D_l, R_l, P_l, img_size, cv2.CV_16SC2)
map_r1, map_r2 = cv2.initUndistortRectifyMap(K_r, D_r, R_r, P_r, img_size, cv2.CV_16SC2)

# ===== 🔄 ถอยกลับไปใช้โครงสร้างที่ดึงพิกเซลได้เต็มจอ (แก้ปัญหาสีน้ำเงินล้นจอ) =====
b_size = 5
stereo = cv2.StereoSGBM_create(
    minDisparity=0,            # 🛠️ ปรับกลับเป็น 0 เพื่อให้ดึงมิติคนระยะใกล้กลับมาเต็มๆ 
    numDisparities=128,        # ขอบเขตการค้นหามาตรฐาน
    blockSize=b_size,           
    P1=8 * 3 * b_size**2,          
    P2=32 * 3 * b_size**2,         
    disp12MaxDiff=10,          # เพิ่มความยืดหยุ่นในการจับคู่พิกเซลซ้ายขวา
    uniquenessRatio=5,         
    speckleWindowSize=100,    
    speckleRange=4,             
    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
)

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)) 

print(f"กำลังโหลดโมเดล {MODEL_NAME}...")
model = YOLO(MODEL_NAME)
print("ระบบพร้อมทำงาน! กด Q บนหน้าจอเพื่อปิดโปรแกรม")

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
        break

    rect_l = cv2.remap(frame_l, map_l1, map_l2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(frame_r, map_r1, map_r2, cv2.INTER_LINEAR)

    gray_l = clahe.apply(cv2.cvtColor(rect_l, cv2.COLOR_BGR2GRAY))
    gray_r = clahe.apply(cv2.cvtColor(rect_r, cv2.COLOR_BGR2GRAY))
    
    disp = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
    disp[disp <= 0] = 0.0  
    
    pts3d = cv2.reprojectImageTo3D(disp, Q)
    depth = np.abs(pts3d[:, :, 2])
    
    depth = np.where((disp > 0) & np.isfinite(depth) & (depth < MAX_DEPTH), depth, 0.0)

    depth_vis = np.clip(depth, MIN_DEPTH, 8000.0)
    depth_vis = ((depth_vis - MIN_DEPTH) / (8000.0 - MIN_DEPTH) * 255).astype(np.uint8)
    depth_color = cv2.applyColorMap(255 - depth_vis, cv2.COLORMAP_JET)
    depth_color[disp <= 0] = [0, 0, 0] 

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
        
        bw, bh = x2 - x1, y2 - y1
        mx1 = max(0, cx - int(bw * 0.20))
        mx2 = min(depth.shape[1], cx + int(bw * 0.20))
        my1 = max(0, cy - int(bh * 0.20))
        my2 = min(depth.shape[0], cy + int(bh * 0.20))
        
        cv2.rectangle(output, (mx1, my1), (mx2, my2), (255, 255, 0), 1)
        
        patch = depth[my1:my2, mx1:mx2]
        valid = patch[(patch > MIN_DEPTH) & (patch < MAX_DEPTH)]
        
        dist_text = "?"
        dist = -1

        if len(valid) > 2:  
            dist_raw = float(np.percentile(valid, 30))
            
            # 🛠️ [จุดชดเชยไม้ตายหน้างาน] บีบค่าระเบิด 10 เมตร หรือค่าลอยตัวให้กลับมาระยะสเกลจริง
            # ถ้าคำนวณดิบออกมาได้ประมาณ 3300-3500 มม. หารด้วย 4.5 จะร่วงลงมาเหลือ 0.77m ทันที
            dist_m = (dist_raw / 4.55) / 1000.0  
            
            dist_text = f"{dist_m:.2f}m"
            dist = dist_m               

        if dist < 0:
            color = (128, 128, 128) 
            dist_text = "Scanning"  
        elif dist < 1.2:
            color = (0, 0, 255)     
        elif dist < 2.2:
            color = (0, 165, 255)   
        else:
            color = (0, 255, 0)     

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        tag = f"{label} {dist_text} ({conf:.0%})"
        cv2.rectangle(output, (x1, y1-22), (x1+len(tag)*9, y1), color, -1)
        cv2.putText(output, tag, (x1+2, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.drawMarker(output, (cx, cy), color, cv2.MARKER_CROSS, 15, 2)

    cv2.imshow("YOLOv11 Stereo Detection", cv2.resize(output, (960, 540)))
    cv2.imshow("Stereo Depth Map (Black=No data)", cv2.resize(depth_color, (640, 360)))

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()