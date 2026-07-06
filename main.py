"""
Module 7: main.py
Coordinates everything: camera -> face_detector -> tracker -> pid_controller -> esp32_comm.

Loop each frame:
1. Grab latest frame from Camera
2. Detect the largest face
3. Feed it to Tracker (handles smoothing + lost-target logic)
4. If tracking: run PID on the smoothed offset -> get pan/tilt step
5. Accumulate into absolute pan/tilt angle, clamp to limits
6. Send angles to ESP32
7. If target lost: re-center gradually and reset PID
8. Show debug overlay (optional)
"""

import time
import cv2

import Config
from camera import Camera
from face_detector import FaceDetector
from tracker import Tracker
from pid_controller import PanTiltPID
from esp32_comm import ESP32Comm


class FaceTrackingSystem:
    def __init__(self):
        self.camera = Camera().start()
        self.detector = FaceDetector()
        self.tracker = Tracker()
        self.pid = PanTiltPID()
        self.comm = ESP32Comm()

        # Current absolute servo position (what we've actually commanded)
        self.current_pan = Config.PAN_CENTER_ANGLE
        self.current_tilt = Config.TILT_CENTER_ANGLE

        self._last_update_time = time.time()
        self._frame_counter = 0

    # ------------------------------------------------------------
    def _recenter_step(self):
        """Move gradually back toward center when target is lost,
        instead of snapping instantly."""
        step = Config.MAX_STEP_PER_UPDATE

        if abs(self.current_pan - Config.PAN_CENTER_ANGLE) > step:
            self.current_pan += step if self.current_pan < Config.PAN_CENTER_ANGLE else -step
        else:
            self.current_pan = Config.PAN_CENTER_ANGLE

        if abs(self.current_tilt - Config.TILT_CENTER_ANGLE) > step:
            self.current_tilt += step if self.current_tilt < Config.TILT_CENTER_ANGLE else -step
        else:
            self.current_tilt = Config.TILT_CENTER_ANGLE

    # ------------------------------------------------------------
    def run(self):
        print("[main] Starting face tracking system. Press 'q' to quit.")

        try:
            while True:
                frame = self.camera.read()
                if frame is None:
                    time.sleep(0.01)
                    continue

                now = time.time()
                dt = now - self._last_update_time
                self._last_update_time = now

                face = self.detector.detect(frame)
                result = self.tracker.update(face)

                if result["just_acquired"]:
                    self.pid.reset()

                if result["has_target"]:
                    pan_step, tilt_step = self.pid.update(
                        result["x"], result["y"], dt=dt
                    )
                    self.current_pan += pan_step
                    self.current_tilt += tilt_step

                elif result["target_lost"]:
                    self.pid.reset()

                else:
                    # No target at all (never acquired, or grace period after loss)
                    # Gradually drift back to center rather than snapping.
                    if not self.tracker.has_target:
                        self._recenter_step()

                # Clamp to hardware-safe limits regardless of source
                self.current_pan = max(
                    Config.PAN_MIN_ANGLE, min(Config.PAN_MAX_ANGLE, self.current_pan)
                )
                self.current_tilt = max(
                    Config.TILT_MIN_ANGLE, min(Config.TILT_MAX_ANGLE, self.current_tilt)
                )

                self.comm.send_angles(self.current_pan, self.current_tilt)

                if Config.SHOW_VIDEO_WINDOW:
                    self._draw_debug(frame, face, result)
                    cv2.imshow("Face Tracking", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                self._frame_counter += 1
                if Config.LOG_TO_CONSOLE and self._frame_counter % Config.LOG_FPS_EVERY_N_FRAMES == 0:
                    print(f"[main] FPS: {self.camera.get_fps():.1f}")

        except KeyboardInterrupt:
            print("[main] Interrupted by user")

        finally:
            self.shutdown()

    # ------------------------------------------------------------
    def _draw_debug(self, frame, face, result):
        self.detector.draw_debug(frame, face)

        status = "TRACKING" if result["has_target"] else "SEARCHING"
        cv2.putText(
            frame,
            f"{status}  pan={self.current_pan:.1f} tilt={self.current_tilt:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            frame,
            f"FPS: {self.camera.get_fps():.1f}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

    # ------------------------------------------------------------
    def shutdown(self):
        print("[main] Shutting down...")
        self.camera.stop()
        self.detector.close()
        self.comm.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    system = FaceTrackingSystem()
    system.run()