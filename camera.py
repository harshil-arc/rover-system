"""
MODULE 2: Threaded camera capture with FPS tracking and auto-reconnect.
Runs capture in a background thread so the main loop never blocks on cv2.read().
"""
import cv2
import time
import threading

# Mock Config class for standalone execution testing
class Config:
    CAMERA_INDEX = 0
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FRAME_FPS_TARGET = 30
    LOG_TO_CONSOLE = True
    DEBUG_MODE = True
    FLIP_HORIZONTAL = False
    MAX_RECONNECT_ATTEMPTS = 5
    RECONNECT_DELAY_SEC = 2.0

class Camera:
    def __init__(self):
        self.index = Config.CAMERA_INDEX
        self.width = Config.FRAME_WIDTH
        self.height = Config.FRAME_HEIGHT
        self.fps_target = Config.FRAME_FPS_TARGET
        self.cap = None
        self.frame = None
        self.lock = threading.Lock() 
        self.running = False
        self.thread = None
        
        # For tracking performance FPS
        self._frame_count = 0
        self._fps = 0.0
        self.fps_timer = time.time()
        
        self._open_camera()

    def _open_camera(self):
        if self.cap is not None:
            self.cap.release()
            
        self.cap = cv2.VideoCapture(self.index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height) # FIXED: Was setting WIDTH twice
        
        if not self.cap.isOpened():
            if Config.LOG_TO_CONSOLE:
                print(f"[camera] Failed to open camera index {self.index}")
            return False
            
        if Config.LOG_TO_CONSOLE:
            print(f"[camera] Camera {self.index} opened successfully")
        return True

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False 
        if self.thread is not None:
            self.thread.join(timeout=2)
        if self.cap is not None:
            self.cap.release()

    def _capture_loop(self):
        attempts = 0
        while self.running:
            loop_start = time.time()
            
            if self.cap is None or not self.cap.isOpened():
                attempts += 1
                if attempts > Config.MAX_RECONNECT_ATTEMPTS:
                    if Config.LOG_TO_CONSOLE:
                        print("[camera] Max reconnect attempts reached. Stopping thread.")
                    self.running = False
                    break
                    
                if Config.LOG_TO_CONSOLE:
                    print(f"[camera] Reconnecting... attempt {attempts}")
                time.sleep(Config.RECONNECT_DELAY_SEC)
                self._open_camera()
                continue
                
            ret, frame = self.cap.read()
            if not ret or frame is None:
                if Config.LOG_TO_CONSOLE:
                    print("[camera] Frame read failed, camera may have disconnected.")
                self.cap.release()
                self.cap = None
                continue
                
            attempts = 0 # Reset on successful read
            
            if Config.FLIP_HORIZONTAL:
                frame = cv2.flip(frame, 1)
                
            with self.lock:
                self.frame = frame
                
            self._update_fps()
            
            # THROTTLE: Keep background thread framed to your target FPS config
            if self.fps_target > 0:
                time_taken = time.time() - loop_start
                delay = max(0.001, (1.0 / self.fps_target) - time_taken)
                time.sleep(delay)

    def _update_fps(self):
        self._frame_count += 1
        elapsed = time.time() - self.fps_timer
        if elapsed >= 1.0:
            self._fps = self._frame_count / elapsed
            self._frame_count = 0
            self.fps_timer = time.time()
            if Config.LOG_TO_CONSOLE and Config.DEBUG_MODE:
                print(f"[camera] Actual FPS: {self._fps:.1f}")

    def read(self):
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def get_fps(self):
        return self._fps

if __name__ == "__main__":
    cam = Camera()
    cam.start() # FIXED: Thread was never started
    
    if Config.LOG_TO_CONSOLE:
        print("[main] Press 'q' to quit.")
        
    while True:
        frame = cam.read() # FIXED: Method was named get_frame() incorrectly
        
        if frame is not None: # FIXED: Prevents cv2 crash if thread hasn't populated frame yet
            cv2.imshow("Camera", frame)
            
        if cv2.waitKey(1) == ord('q'):
            break
            
    cam.stop() # FIXED: Method was named release() incorrectly
    cv2.destroyAllWindows()
