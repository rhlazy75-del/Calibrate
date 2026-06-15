import cv2
import numpy as np
import time

CAM_LEFT  = 1
CAM_RIGHT = 0
CHESS_W   = 8
CHESS_H   = 5
SQUARE_MM = 28.5
MIN_SHOTS = 60
AUTO_DELAY = 4.0  # วินาทีระหว่างแต่ละช็อต (ขยับมุมให้ทัน)

objp = np.zeros((CHESS_W * CHESS_H, 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESS_W, 0:CHESS_H].T.reshape(-1, 2) * SQUARE_MM

obj_pts, img_pts_l, img_pts_r = [], [], []

cap_l = cv2.VideoCapture(CAM_LEFT, cv2.CAP_DSHOW)
cap_r = cv2.VideoCapture(CAM_RIGHT, cv2.CAP_DSHOW)
for cap in [cap_l, cap_r]:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) #อย่าลืมมาดูทุกครั้ง
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_EXPOSURE, -5)

print("=== Stereo Calibration (Auto) ===")
print(f"ถ่ายอัตโนมัติทุก {AUTO_DELAY} วินาที เมื่อพบ Checkerboard ทั้ง 2 ตัว")
print("กด ESC เพื่อหยุดและ Calibrate")

shot_count = 0
last_shot_time = 0

while True:
    ret_l, frame_l = cap_l.read()
    ret_r, frame_r = cap_r.read()
    if not ret_l or not ret_r:
        print("ไม่พบกล้อง")
        break

    gray_l = cv2.cvtColor(frame_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(frame_r, cv2.COLOR_BGR2GRAY)

    found_l, corners_l = cv2.findChessboardCorners(gray_l, (CHESS_W, CHESS_H), None)
    found_r, corners_r = cv2.findChessboardCorners(gray_r, (CHESS_W, CHESS_H), None)

    disp_l = frame_l.copy()
    disp_r = frame_r.copy()
    if found_l:
        cv2.drawChessboardCorners(disp_l, (CHESS_W, CHESS_H), corners_l, found_l)
    if found_r:
        cv2.drawChessboardCorners(disp_r, (CHESS_W, CHESS_H), corners_r, found_r)

    now = time.time()
    both_found = found_l and found_r
    time_since = now - last_shot_time
    countdown = max(0, AUTO_DELAY - time_since)

    # ถ่ายอัตโนมัติ
    if both_found and time_since >= AUTO_DELAY:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), crit)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), crit)
        obj_pts.append(objp)
        img_pts_l.append(corners_l)
        img_pts_r.append(corners_r)
        shot_count += 1
        last_shot_time = now
        print(f"  บันทึกภาพที่ {shot_count}/{MIN_SHOTS}")

    # แสดงสถานะ
    if both_found:
        if countdown > 0:
            status = f"พบแล้ว! ถ่ายใน {countdown:.1f} วิ... ({shot_count}/{MIN_SHOTS})"
            color = (0, 200, 255)  # เหลือง = รอ
        else:
            status = f"กำลังถ่าย... ({shot_count}/{MIN_SHOTS})"
            color = (0, 255, 0)    # เขียว = ถ่าย
    else:
        status = f"หา Checkerboard... ({shot_count}/{MIN_SHOTS})"
        color = (0, 0, 255)        # แดง = ไม่พบ

    # วาด progress bar
    bar_w = int((shot_count / MIN_SHOTS) * 600)
    cv2.rectangle(disp_l, (10, 680), (610, 700), (50, 50, 50), -1)
    cv2.rectangle(disp_l, (10, 680), (10 + bar_w, 700), (0, 255, 0), -1)

    cv2.putText(disp_l, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    # Countdown circle
    if both_found and countdown > 0:
        angle = int((1 - countdown / AUTO_DELAY) * 360)
        cv2.ellipse(disp_l, (1220, 50), (30, 30), -90, 0, angle, (0, 255, 0), 3)

    preview = np.hstack([
        cv2.resize(disp_l, (640, 360)),
        cv2.resize(disp_r, (640, 360))
    ])
    cv2.imshow("Stereo Calibration Auto (L | R)", preview)

    if shot_count >= MIN_SHOTS:
        print(f"\nได้ครบ {MIN_SHOTS} ภาพแล้ว! กด ESC เพื่อ Calibrate หรือถ่ายเพิ่มให้แม่นขึ้น")

    if cv2.waitKey(1) == 27:
        break

cap_l.release()
cap_r.release()
cv2.destroyAllWindows()

if shot_count < MIN_SHOTS:
    print(f"ภาพไม่พอ ({shot_count}/{MIN_SHOTS})")
else:
    print(f"\nกำลัง Calibrate จาก {shot_count} ภาพ... (อาจใช้เวลา 1-2 นาที)")
    img_size = (1280, 720)

    _, K_l, D_l, _, _ = cv2.calibrateCamera(obj_pts, img_pts_l, img_size, None, None)
    _, K_r, D_r, _, _ = cv2.calibrateCamera(obj_pts, img_pts_r, img_size, None, None)

    flags = cv2.CALIB_FIX_INTRINSIC
    _, K_l, D_l, K_r, D_r, R, T, E, F = cv2.stereoCalibrate(
        obj_pts, img_pts_l, img_pts_r,
        K_l, D_l, K_r, D_r, img_size, flags=flags
    )

    R_l, R_r, P_l, P_r, Q, _, _ = cv2.stereoRectify(K_l, D_l, K_r, D_r, img_size, R, T)

    np.savez("calibration640_480_.npz",
             K_l=K_l, D_l=D_l, K_r=K_r, D_r=D_r,
             R=R, T=T, R_l=R_l, R_r=R_r,
             P_l=P_l, P_r=P_r, Q=Q)

    baseline_mm = abs(T[0][0])
    print(f"\nสำเร็จ! บันทึก calibration.npz")
    print(f"Baseline: {baseline_mm:.1f} mm")
    print(f"Focal length: {K_l[0,0]:.1f} px")
    print("\nรันต่อ: python step2_depth.py")