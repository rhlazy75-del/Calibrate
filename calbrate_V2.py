import cv2
import numpy as np
import time

CAM_LEFT  = 1
CAM_RIGHT = 0
CHESS_W   = 8
CHESS_H   = 5
SQUARE_MM = 28.5

MIN_SHOTS  = 80    # เพิ่มจาก 60 → 80 ให้ครอบคลุมระยะมากขึ้น
AUTO_DELAY = 5.0   # ลดจาก 5 → 3 วิ (ขยับได้ทันอยู่)

# ระยะที่ต้องการครอบคลุม (แค่แสดงใน HUD ให้ผู้ใช้รู้)
RANGE_TARGETS = {
    "0.5m": 10, "1m": 15, "2m": 15, "3-5m": 10, "เอียง": 10
}

objp = np.zeros((CHESS_W * CHESS_H, 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESS_W, 0:CHESS_H].T.reshape(-1, 2) * SQUARE_MM

obj_pts, img_pts_l, img_pts_r = [], [], []
gray_size = None

cap_l = cv2.VideoCapture(CAM_LEFT, cv2.CAP_DSHOW)
cap_r = cv2.VideoCapture(CAM_RIGHT, cv2.CAP_DSHOW)
for cap in [cap_l, cap_r]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_EXPOSURE, -5)

print("=== Stereo Calibration v2 ===")
print(f"เป้าหมาย {MIN_SHOTS} ภาพ  |  ถ่ายอัตโนมัติทุก {AUTO_DELAY} วิ")
print("ระยะที่ควรถ่าย: 0.5m / 1m / 2m / 3-5m / มุมเอียง")
print("ESC = หยุดและ Calibrate")
print()

shot_count     = 0
last_shot_time = 0

while True:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()
    if not ret_l or not ret_r:
        print("ไม่พบกล้อง")
        break

    gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)
    gray_size = gray_l.shape[::-1]

    found_l, corners_l = cv2.findChessboardCorners(gray_l, (CHESS_W, CHESS_H), None)
    found_r, corners_r = cv2.findChessboardCorners(gray_r, (CHESS_W, CHESS_H), None)

    disp_l = frame_l.copy()
    disp_r = frame_r.copy()
    if found_l:
        cv2.drawChessboardCorners(disp_l, (CHESS_W, CHESS_H), corners_l, found_l)
    if found_r:
        cv2.drawChessboardCorners(disp_r, (CHESS_W, CHESS_H), corners_r, found_r)

    now        = time.time()
    both_found = found_l and found_r
    time_since = now - last_shot_time
    countdown  = max(0.0, AUTO_DELAY - time_since)

    if both_found and time_since >= AUTO_DELAY:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), crit)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts_l.append(corners_l)
        img_pts_r.append(corners_r)
        shot_count    += 1
        last_shot_time = now
        print(f"  [{shot_count:>3}/{MIN_SHOTS}] บันทึกแล้ว")

    # HUD
    if both_found:
        if countdown > 0:
            status = f"พบแล้ว! ถ่ายใน {countdown:.1f} วิ  ({shot_count}/{MIN_SHOTS})"
            color  = (0, 200, 255)
        else:
            status = f"กำลังถ่าย...  ({shot_count}/{MIN_SHOTS})"
            color  = (0, 255, 0)
    else:
        missing = []
        if not found_l: missing.append("ซ้าย")
        if not found_r: missing.append("ขวา")
        status = f"ไม่พบ checkerboard ({'+'.join(missing)})  ({shot_count}/{MIN_SHOTS})"
        color  = (0, 0, 255)

    # Progress bar
    bar_w = int((min(shot_count, MIN_SHOTS) / MIN_SHOTS) * 600)
    cv2.rectangle(disp_l, (10, 678), (610, 698), (50, 50, 50), -1)
    cv2.rectangle(disp_l, (10, 678), (10 + bar_w, 698), (0, 255, 0), -1)
    cv2.putText(disp_l, f"{shot_count}/{MIN_SHOTS}", (615, 694),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    cv2.putText(disp_l, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Countdown arc
    if both_found and countdown > 0:
        angle = int((1 - countdown / AUTO_DELAY) * 360)
        cv2.ellipse(disp_l, (1220, 50), (28, 28), -90, 0, angle, (0, 255, 0), 3)

    # คำแนะนำระยะ
    guide_lines = [
        "ระยะที่ควรถ่าย:",
        "  0.5m  ~10 ภาพ",
        "  1m    ~15 ภาพ",
        "  2m    ~15 ภาพ",
        "  3-5m  ~10 ภาพ",
        "  เอียง ~10 ภาพ",
    ]
    for i, line in enumerate(guide_lines):
        cv2.putText(disp_l, line, (10, 60 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    preview = np.hstack([
        cv2.resize(disp_l, (640, 360)),
        cv2.resize(disp_r, (640, 360))
    ])
    cv2.imshow("Stereo Calibration v2  (L | R)  ESC=Calibrate", preview)

    if shot_count >= MIN_SHOTS and shot_count % MIN_SHOTS == 0:
        print(f"ได้ {shot_count} ภาพแล้ว! ถ่ายเพิ่มได้ หรือกด ESC เพื่อ Calibrate")

    if cv2.waitKey(1) == 27:
        break

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()

# ===== Calibrate =====
if shot_count < 20:
    print(f"ภาพน้อยเกินไป ({shot_count}) — ต้องการอย่างน้อย 20")
else:
    print(f"\nกำลัง Calibrate จาก {shot_count} ภาพ...")
    img_size = gray_size  # ใช้ขนาดจริงจากกล้อง

    # --- Individual calibration ---
    rms_l, K_l, D_l, _, _ = cv2.calibrateCamera(obj_pts, img_pts_l, img_size, None, None)
    rms_r, K_r, D_r, _, _ = cv2.calibrateCamera(obj_pts, img_pts_r, img_size, None, None)
    print(f"  RMS ซ้าย={rms_l:.3f}  ขวา={rms_r:.3f}  (ดีถ้า < 0.5)")

    # --- กรองภาพที่มี reprojection error สูง ---
    print("  กรองภาพ reprojection error สูง...")
    good_obj, good_l, good_r = [], [], []
    removed = 0
    for i in range(len(obj_pts)):
        proj_l, _ = cv2.projectPoints(obj_pts[i], np.zeros(3), np.zeros(3), K_l, D_l)
        err_l = np.mean(np.linalg.norm(img_pts_l[i].reshape(-1, 2) - proj_l.reshape(-1, 2), axis=1))

        proj_r, _ = cv2.projectPoints(obj_pts[i], np.zeros(3), np.zeros(3), K_r, D_r)
        err_r = np.mean(np.linalg.norm(img_pts_r[i].reshape(-1, 2) - proj_r.reshape(-1, 2), axis=1))

        # คัดออกถ้า error > 1.5 px
        if err_l < 1.5 and err_r < 1.5:
            good_obj.append(obj_pts[i])
            good_l.append(img_pts_l[i])
            good_r.append(img_pts_r[i])
        else:
            removed += 1

    print(f"  ใช้ {len(good_obj)}/{shot_count} ภาพ  (ตัดออก {removed} ภาพ)")

    if len(good_obj) < 15:
        print("  ภาพดีเหลือน้อยเกินไป — ใช้ทั้งหมดแทน")
        good_obj, good_l, good_r = obj_pts, img_pts_l, img_pts_r

    # --- Stereo calibration ---
    flags = cv2.CALIB_FIX_INTRINSIC
    rms_stereo, K_l, D_l, K_r, D_r, R, T, E, F = cv2.stereoCalibrate(
        good_obj, good_l, good_r,
        K_l, D_l, K_r, D_r, img_size,
        flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-7)
    )
    print(f"  Stereo RMS = {rms_stereo:.4f}  (ดีถ้า < 1.0)")

    # --- Rectify ---
    R_l, R_r, P_l, P_r, Q, roi_l, roi_r = cv2.stereoRectify(
        K_l, D_l, K_r, D_r, img_size, R, T,
        alpha=0   # alpha=0 = crop ส่วนดำออก, ได้ภาพเต็มทุก pixel
    )

    baseline_mm = abs(T[0][0])
    fx          = K_l[0, 0]

    # ตรวจสอบ Q matrix
    print(f"\n  Baseline : {baseline_mm:.2f} mm ({baseline_mm/10:.1f} cm)")
    print(f"  fx       : {fx:.1f} px")
    print(f"  Q[2,3]   : {Q[2,3]:.4f}  (ควรใกล้ fx)")
    print(f"  Q[3,2]   : {Q[3,2]:.6f}  (= -1/Tx)")

    # บันทึก
    save_path = "calibration_28_5_v2.npz"
    np.savez(save_path,
             K_l=K_l, D_l=D_l, K_r=K_r, D_r=D_r,
             R=R, T=T, R_l=R_l, R_r=R_r,
             P_l=P_l, P_r=P_r, Q=Q,
             roi_l=np.array(roi_l), roi_r=np.array(roi_r))

    print(f"\n✓ บันทึกแล้ว: {save_path}")
    print(f"  Stereo RMS = {rms_stereo:.4f}")
    print(f"  อัปเดต CALIB_FILE ในโค้ด depth ให้ชี้มาที่: {save_path}")

    # แนะนำ CORRECTION factor
    depth_scale = abs(Q[2,3]) * baseline_mm / 1000.0
    print(f"\n  DEPTH_SCALE จะเป็น: {depth_scale:.2f}")
    print(f"  ลอง CORRECTION=1.0 ก่อน แล้วใช้ Calibrate mode (กด C) ปรับ")