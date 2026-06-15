import cv2

for i in range(3):
    cam = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cam.isOpened():
        ret, frame = cam.read()
        if ret:
            cv2.imshow(f"cam {i} ",frame)
            cv2.waitKey(2000)
            cv2.destroyAllWindows()

    cam.release