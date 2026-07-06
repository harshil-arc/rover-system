"""
Module 4: tracker.py
Sits between face_detector.py and pid_controller.py.

Responsibilities:
- Choose a target face when one is first seen.
- Maintain that target across frames (avoid flickering to a new face every frame).
- Smooth the reported position (exponential smoothing) so PID input isn't noisy.
- Detect when the target has been lost for too long, and signal a reset.
"""

import time
import Config    


class Tracker:
    def __init__(self):
        # Configuration attributes with safe local fallbacks
        self.alpha = getattr(Config, 'TRACKING_SMOOTHING_ALPHA', 0.3)
        self.lost_timeout = getattr(Config, 'TARGET_LOST_TIMEOUT_SEC', 1.5)

        self.has_target = False
        self.smoothed_x = 0.0
        self.smoothed_y = 0.0
        self.last_seen_time = None

        # True for exactly one update() call right after a target is (re)acquired.
        # main.py / pid_controller.py should call pid.reset() when this is True.
        self.just_acquired = False

    def update(self, face):
        """
        face: a DetectedFace from face_detector.py, or None if nothing detected
              this frame.

        Returns a dict:
            {
                "has_target": bool,
                "x": smoothed normalized x (-1..1),
                "y": smoothed normalized y (-1..1),
                "just_acquired": bool,   # True only on the frame target is (re)gained
                "target_lost": bool,     # True only on the frame target is dropped
            }
        """
        now = time.time()
        self.just_acquired = False
        target_lost_this_frame = False

        if face is not None:
            if not self.has_target:
                # New target acquired (either first ever, or after being lost)
                self.has_target = True
                self.just_acquired = True
                # Snap directly to the new face position, don't smooth from stale 0,0
                self.smoothed_x = face.norm_x
                self.smoothed_y = face.norm_y
            else:
                # Exponential smoothing: blend new reading with previous smoothed value
                self.smoothed_x = (
                    self.alpha * face.norm_x + (1 - self.alpha) * self.smoothed_x
                )
                self.smoothed_y = (
                    self.alpha * face.norm_y + (1 - self.alpha) * self.smoothed_y
                )

            self.last_seen_time = now

        else:
            # No face this frame — check if we've exceeded the lost-target timeout
            if self.has_target:
                if self.last_seen_time is not None:
                    elapsed = now - self.last_seen_time
                    if elapsed > self.lost_timeout:
                        self.has_target = False
                        target_lost_this_frame = True
                        # FIXED: Re-zero positional metrics upon terminal target failure
                        self.smoothed_x = 0.0
                        self.smoothed_y = 0.0
                        if Config.LOG_TO_CONSOLE and Config.DEBUG_MODE:
                            print(f"[tracker] target lost after {elapsed:.1f}s, re-centering")
                else:
                    # Catch-all edge case safety fallback
                    self.has_target = False
                    target_lost_this_frame = True
                    self.smoothed_x = 0.0
                    self.smoothed_y = 0.0

        if Config.LOG_TO_CONSOLE and Config.DEBUG_MODE and self.has_target:
            print(
                f"[tracker] smoothed=({self.smoothed_x:+.2f}, {self.smoothed_y:+.2f}) "
                f"acquired={self.just_acquired}"
            )

        # FIXED: Returns accurate real-time state positions. If a target frame dropped, 
        # and timeout hasn't elapsed, it passes back the history buffer coordinates.
        # If terminal failure triggered, returns clean 0.0 centers.
        return {
            "has_target": self.has_target,
            "x": self.smoothed_x,
            "y": self.smoothed_y,
            "just_acquired": self.just_acquired,
            "target_lost": target_lost_this_frame,
        }

    def reset(self):
        """Fully clear tracker state (e.g. on manual re-center command)."""
        self.has_target = False
        self.smoothed_x = 0.0
        self.smoothed_y = 0.0
        self.last_seen_time = None
        self.just_acquired = False


# ------------------------------------------------------------
# Quick standalone test: combines camera + face_detector + tracker
# ------------------------------------------------------------
if __name__ == "__main__":
    import cv2
    from camera import Camera
    from face_detector import FaceDetector

    # Environment mock parameters for isolated test execution stability
    if not hasattr(Config, 'TRACKING_SMOOTHING_ALPHA'): Config.TRACKING_SMOOTHING_ALPHA = 0.3
    if not hasattr(Config, 'TARGET_LOST_TIMEOUT_SEC'): Config.TARGET_LOST_TIMEOUT_SEC = 1.5
    if not hasattr(Config, 'LOG_TO_CONSOLE'): Config.LOG_TO_CONSOLE = True
    if not hasattr(Config, 'DEBUG_MODE'): Config.DEBUG_MODE = True
    if not hasattr(Config, 'SHOW_VIDEO_WINDOW'): Config.SHOW_VIDEO_WINDOW = True

    # FIXED: Split instantiation chain execution structure to prevent assigning None to cam variable
    cam = Camera()
    cam.start()
    
    detector = FaceDetector()
    tracker = Tracker()

    print("Press 'q' to quit preview frame window loops.")
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.01)
                continue

            face = detector.detect(frame)
            result = tracker.update(face)

            frame = detector.draw_debug(frame, face)
            status = (
                f"target={result['has_target']} "
                f"x={result['x']:+.2f} y={result['y']:+.2f}"
            )
            cv2.putText(
                frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2,
            )

            if Config.SHOW_VIDEO_WINDOW:
                cv2.imshow("Tracker Test", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        print("\n[main] Execution loop interrupted manually via console.")
    finally:
        cam.stop()
        detector.close()
        cv2.destroyAllWindows()
        print("[main] Tracking testing cleanup complete.")
