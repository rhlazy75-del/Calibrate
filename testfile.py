import numpy as np

calib = np.load(r"C:\\GEO\\Cali\\calibration_14.npz", allow_pickle=True)

print("=== Keys ===")
print(calib.files)

print("\n=== Camera Left ===")
if "K_l" in calib:
    print("K_l =\n", calib["K_l"])

if "D_l" in calib:
    print("D_l =\n", calib["D_l"])

print("\n=== Camera Right ===")
if "K_r" in calib:
    print("K_r =\n", calib["K_r"])

if "D_r" in calib:
    print("D_r =\n", calib["D_r"])

print("\n=== Stereo ===")
if "T" in calib:
    T = calib["T"]
    baseline = abs(T[0][0])
    print("T =\n", T)
    print(f"Baseline = {baseline:.2f} mm")

if "Q" in calib:
    Q = calib["Q"]
    print("\nQ Matrix =")
    print(Q)

    print(f"\nQ[2,3] = {Q[2,3]:.2f}")
    print(f"Q[3,2] = {Q[3,2]:.6f}")