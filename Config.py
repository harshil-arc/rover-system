"""Central configuration for the surveillance robot."""
import cv2

# Camera
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FRAME_FPS_TARGET = 30

# Behavior
FLIP_HORIZONTAL = False
LOG_TO_CONSOLE = True
DEBUG_MODE = False

# Reconnect
MAX_RECONNECT_ATTEMPTS = 10
RECONNECT_DELAY_SEC = 1.0
