"""
Module 3: face_detector.py
OpenCV DNN-based face detection (ResNet-10 SSD, Caffe model).
Detects all faces above a confidence threshold, picks the largest one
(assumed to be the closest/primary subject), and returns its center point.
"""

import cv2
import os
import urllib.request
import Config


class DetectedFace:
    """Simple container for one detected face's info."""

    def __init__(self, x, y, w, h, confidence, frame_w, frame_h):
        self.x = x
        self.y = y
        self.w = w
        self.h = h
        self.confidence = confidence
        self.area = w * h

        # Center in pixel coordinates
        self.center_x = x + w / 2
        self.center_y = y + h / 2

        # Center normalized to [-1, 1], where (0,0) is the frame center.
        self.norm_x = (self.center_x - frame_w / 2) / (frame_w / 2)
        self.norm_y = (self.center_y - frame_h / 2) / (frame_h / 2)


class FaceDetector:
    def __init__(self):
        self.min_confidence = getattr(Config, 'FACE_DETECTION_CONFIDENCE', 0.5)

        # Resolve model directory: Config.FACE_MODEL_DIR > script-local "models/"
        model_dir = getattr(Config, 'FACE_MODEL_DIR', None)
        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
        os.makedirs(model_dir, exist_ok=True)

        prototxt = os.path.join(model_dir, 'deploy.prototxt')
        caffemodel = os.path.join(model_dir, 'res10_300x300_ssd_iter_140000.caffemodel')

        # Auto-download missing model files (one-time, ~10 MB total)
        if not os.path.exists(prototxt):
            urllib.request.urlretrieve(
                'https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt',
                prototxt)
        if not os.path.exists(caffemodel):
            urllib.request.urlretrieve(
                'https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel',
                caffemodel)

        self.net = cv2.dnn.readNetFromCaffe(prototxt, caffemodel)

    def detect(self, frame):
        """
        Run detection on a single BGR frame.
        Returns the largest DetectedFace above threshold, or None if no face found.
        """
        if frame is None:
            return None

        frame_h, frame_w = frame.shape[:2]

        # Preprocess: mean subtraction, 300x300, BGR (model was trained on BGR via Caffe)
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame, (300, 300)),
            1.0, (300, 300),
            (104.0, 177.0, 123.0),
            swapRB=False, crop=False,
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        faces = []
        for i in range(detections.shape[2]):
            score = float(detections[0, 0, i, 2])
            if score < self.min_confidence:
                continue

            box = detections[0, 0, i, 3:7] * [frame_w, frame_h, frame_w, frame_h]
            (x1, y1, x2, y2) = box.astype(int)
            x, y = max(0, x1), max(0, y1)
            w, h = min(x2 - x, frame_w - x), min(y2 - y, frame_h - y)
            if w <= 0 or h <= 0:
                continue

            faces.append(DetectedFace(x, y, w, h, score, frame_w, frame_h))

        if not faces:
            return None

        largest_face = max(faces, key=lambda f: f.area)

        if Config.LOG_TO_CONSOLE and Config.DEBUG_MODE:
            print(
                f"[face_detector] {len(faces)} face(s) found, "
                f"tracking largest: conf={largest_face.confidence:.2f}, "
                f"norm=({largest_face.norm_x:.2f}, {largest_face.norm_y:.2f})"
            )

        return largest_face

    def draw_debug(self, frame, face):
        """Draw bounding box + center dot on frame for visual debugging."""
        if face is None:
            return frame

        cv2.rectangle(
            frame,
            (face.x, face.y),
            (face.x + face.w, face.y + face.h),
            (0, 255, 0), 2,
        )
        cv2.circle(frame, (int(face.center_x), int(face.center_y)), 4, (0, 0, 255), -1)
        cv2.putText(
            frame,
            f"conf={face.confidence:.2f}",
            (face.x, max(0, face.y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
        )
        return frame

    def close(self):
        """No persistent resources to release for OpenCV DNN."""
        pass


# ------------------------------------------------------------
# Quick standalone test
# ------------------------------------------------------------
if __name__ == "__main__":
    from camera import Camera
    import time

    if not hasattr(Config, 'FACE_DETECTION_CONFIDENCE'): Config.FACE_DETECTION_CONFIDENCE = 0.5
    if not hasattr(Config, 'LOG_TO_CONSOLE'): Config.LOG_TO_CONSOLE = True
    if not hasattr(Config, 'DEBUG_MODE'): Config.DEBUG_MODE = True
    if not hasattr(Config, 'SHOW_VIDEO_WINDOW'): Config.SHOW_VIDEO_WINDOW = True

    cam = Camera()
    cam.start()

    detector = FaceDetector()

    print("Press 'q' to quit preview window loops.")
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.01)
                continue

            face = detector.detect(frame)
            frame = detector.draw_debug(frame, face)

            if Config.SHOW_VIDEO_WINDOW:
                cv2.imshow("Face Detector Test", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n[main] Testing aborted via terminal signal.")
    finally:
        cam.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("[main] Resource tear down finished.")
