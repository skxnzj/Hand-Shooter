import cv2
import sys
print("PYTHON EXEC:", sys.executable)
input("PRESS ENTER TO CONTINUE")


class Camera:
    def __init__(self, index=0, mirror=True):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open Camera")
        
        self.mirror = mirror

    def read(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        if self.mirror:
            frame = cv2.flip(frame, 1)

        return frame

    def release(self):
        self.cap.release()


def main():
    cam = Camera()

    while True:
        frame = cam.read()
        if frame is None:
            continue   # allow warm-up

        cv2.imshow("Camera", frame)

        key = cv2.waitKey(1)
        if key == 27 or key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
