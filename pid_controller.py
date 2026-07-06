"""
Module 5: pid_controller.py
A general-purpose PID controller used for both pan and tilt axes.
Includes anti-windup, output clamping, and derivative-on-measurement
(avoids "derivative kick" when the setpoint changes suddenly).
"""

import time


class PID:
    def __init__(self, kp, ki, kd, output_limits=(-10, 10), setpoint=0.0):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        # Enforce valid limit boundaries structurally
        self.output_min = min(output_limits)
        self.output_max = max(output_limits)
        self.setpoint = setpoint

        self._integral = 0.0
        self._last_error = 0.0
        self._last_measurement = None
        self._last_time = None

    def reset(self):
        """Clear internal state. Call this when a target is lost/re-acquired
        to avoid a stale integral term causing a jump."""
        self._integral = 0.0
        self._last_error = 0.0
        self._last_measurement = None
        self._last_time = None

    def update(self, measurement, dt=None):
        """
        Compute the PID output for the current measurement.

        measurement: current process value (e.g. normalized face offset, -1..1)
        dt: time delta in seconds since last update. If None, computed automatically.

        Returns: control output, clamped to output_limits.
        """
        now = time.time()

        if dt is None:
            if self._last_time is None:
                self._last_time = now
                self._last_measurement = measurement
                return 0.0  # Safe exit on initial frame to prevent 0-timestep calculation jumps
            dt = now - self._last_time
        
        self._last_time = now

        # Prevent division-by-zero errors or math spikes on rapid frame completions
        if dt <= 0.0001:
            dt = 0.0001

        error = self.setpoint - measurement

        # --- Proportional ---
        p_term = self.kp * error

        # --- Derivative on measurement (not on error) to avoid derivative kick ---
        if self._last_measurement is None:
            d_term = 0.0
        else:
            d_measurement = (measurement - self._last_measurement) / dt
            d_term = -self.kd * d_measurement

        self._last_measurement = measurement
        self._last_error = error

        # --- Integral & Dynamic Anti-Windup Clamping ---
        # Accumulate potential integral gain step
        potential_integral = self._integral + (error * dt)
        i_term = self.ki * potential_integral

        # Calculate final control output without safety caps first
        raw_output = p_term + i_term + d_term

        # FIXED: Conditional integration back-calculation anti-windup.
        # If the total raw output saturates the hardware limits, AND the error term 
        # is continuing to push it further into saturation, freeze the integral accumulation.
        if self.output_min <= raw_output <= self.output_max:
            self._integral = potential_integral
        else:
            # Check if clamping integral helps pull it out of saturation
            sign_match = (error > 0 and raw_output > self.output_max) or (error < 0 and raw_output < self.output_min)
            if not sign_match:
                self._integral = potential_integral
                i_term = self.ki * self._integral
                raw_output = p_term + i_term + d_term

        # --- Clamp final output securely ---
        output = max(self.output_min, min(self.output_max, raw_output))
        return output


class PanTiltPID:
    """Convenience wrapper holding one PID per axis, using Config values directly."""

    def __init__(self):
        import Config

        # Fail-safe fallbacks added for missing config sheets
        pan_cfg = getattr(Config, 'PID_PAN', {"kp": 1.0, "ki": 0.0, "kd": 0.1, "output_limits": (-10, 10)})
        tilt_cfg = getattr(Config, 'PID_TILT', {"kp": 1.0, "ki": 0.0, "kd": 0.1, "output_limits": (-10, 10)})

        self.pan_pid = PID(
            kp=pan_cfg["kp"],
            ki=pan_cfg["ki"],
            kd=pan_cfg["kd"],
            output_limits=pan_cfg["output_limits"],
        )
        self.tilt_pid = PID(
            kp=tilt_cfg["kp"],
            ki=tilt_cfg["ki"],
            kd=tilt_cfg["kd"],
            output_limits=tilt_cfg["output_limits"],
        )

    def update(self, norm_x, norm_y, dt=None):
        """
        norm_x, norm_y: normalized face offset from center, -1..1 (from face_detector).
        Setpoint is always 0 (center the face in frame).

        Returns: (pan_step, tilt_step) — degrees to ADD to current servo angles.
        """
        pan_step = self.pan_pid.update(norm_x, dt=dt)
        tilt_step = self.tilt_pid.update(norm_y, dt=dt)
        return pan_step, tilt_step

    def reset(self):
        self.pan_pid.reset()
        self.tilt_pid.reset()


# ------------------------------------------------------------
# Quick standalone test: simulate a step response
# ------------------------------------------------------------
if __name__ == "__main__":
    # Test with strong integral component to verify anti-windup behavior
    pid = PID(kp=4.0, ki=2.0, kd=0.1, output_limits=(-5, 5))

    measurement = 1.0  # Face starts fully offset to one side
    print("Simulating step response with anti-windup protection, target = 0.0")

    # Force initialization call
    pid.update(measurement, dt=0.05)

    for step in range(20):
        output = pid.update(measurement, dt=0.05)
        # Naive simulation: output shifts measurement toward 0
        measurement += output * 0.05
        print(f"step {step:2d} | measurement={measurement:+.3f} | output={output:+.3f} | integral={pid._integral:+.3f}")
