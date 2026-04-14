"""
DC & AC Motor Control with PID/PI Regulator
Simulates motor dynamics and closed-loop speed/torque control.

Author: Wassim BELAID
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from collections import deque


# ── Motor Models ──────────────────────────────────────────────────────────────

@dataclass
class DCMotorParams:
    """DC motor parameters."""
    name: str = "DC Motor"
    Ra: float = 1.0        # Armature resistance (Ω)
    La: float = 0.01       # Armature inductance (H)
    Ke: float = 0.5        # Back-EMF constant (V·s/rad)
    Kt: float = 0.5        # Torque constant (N·m/A)
    J: float = 0.01        # Moment of inertia (kg·m²)
    B: float = 0.001       # Viscous friction (N·m·s/rad)
    V_nom: float = 220.0   # Nominal voltage (V)
    I_nom: float = 10.0    # Nominal current (A)
    omega_nom: float = 150.0  # Nominal speed (rad/s ≈ 1432 RPM)
    T_load: float = 2.0    # Load torque (N·m)


@dataclass
class ACMotorParams:
    """Induction motor parameters (simplified)."""
    name: str = "AC Induction Motor"
    P: int = 4             # Number of poles
    f: float = 50.0        # Supply frequency (Hz)
    V_nom: float = 400.0   # Nominal voltage (V)
    I_nom: float = 15.0    # Nominal current (A)
    P_nom: float = 7500.0  # Nominal power (W)
    eta: float = 0.92      # Efficiency
    cos_phi: float = 0.85  # Power factor
    s_nom: float = 0.04    # Nominal slip
    J: float = 0.05        # Moment of inertia (kg·m²)
    B: float = 0.005       # Viscous friction
    T_load: float = 40.0   # Load torque (N·m)

    @property
    def omega_sync(self) -> float:
        """Synchronous speed (rad/s)."""
        return 4 * np.pi * self.f / self.P

    @property
    def omega_nom(self) -> float:
        return self.omega_sync * (1 - self.s_nom)


# ── Motor Simulators ──────────────────────────────────────────────────────────

class DCMotorSimulator:
    """
    DC motor dynamic simulation using state-space model.

    State variables:
        x1 = ia (armature current, A)
        x2 = ω  (angular speed, rad/s)

    Equations:
        dia/dt = (Va - Ra*ia - Ke*ω) / La
        dω/dt  = (Kt*ia - B*ω - T_load) / J
    """

    def __init__(self, params: DCMotorParams):
        self.p = params
        self.ia = 0.0       # Armature current
        self.omega = 0.0    # Angular speed (rad/s)
        self.theta = 0.0    # Position (rad)
        self.Va = 0.0       # Applied voltage
        self.t = 0.0        # Time

        self._history_ia: deque = deque(maxlen=2000)
        self._history_omega: deque = deque(maxlen=2000)
        self._history_t: deque = deque(maxlen=2000)
        self._history_va: deque = deque(maxlen=2000)

    def step(self, Va: float, dt: float = 0.001) -> Tuple[float, float]:
        """
        Advance simulation by one time step using Euler integration.

        Args:
            Va: Applied armature voltage (V)
            dt: Time step (s)

        Returns:
            (ia, omega): Current (A) and speed (rad/s)
        """
        p = self.p
        Va = np.clip(Va, -p.V_nom * 1.5, p.V_nom * 1.5)
        self.Va = Va

        # Differential equations
        dia_dt = (Va - p.Ra * self.ia - p.Ke * self.omega) / p.La
        domega_dt = (p.Kt * self.ia - p.B * self.omega - p.T_load) / p.J

        # Euler integration
        self.ia += dia_dt * dt
        self.omega += domega_dt * dt
        self.theta += self.omega * dt
        self.t += dt

        # Physical limits
        self.ia = np.clip(self.ia, -p.I_nom * 3, p.I_nom * 3)
        self.omega = max(0.0, self.omega)

        # Log
        self._history_ia.append(self.ia)
        self._history_omega.append(self.omega)
        self._history_t.append(self.t)
        self._history_va.append(Va)

        return self.ia, self.omega

    @property
    def speed_rpm(self) -> float:
        return self.omega * 60 / (2 * np.pi)

    @property
    def torque(self) -> float:
        return self.p.Kt * self.ia

    @property
    def power_mech(self) -> float:
        return self.torque * self.omega

    @property
    def efficiency(self) -> float:
        p_in = self.Va * self.ia
        if p_in <= 0:
            return 0.0
        return min(100.0, self.power_mech / p_in * 100)

    def set_load_torque(self, T: float):
        self.p.T_load = T

    def reset(self):
        self.ia = 0.0
        self.omega = 0.0
        self.theta = 0.0
        self.t = 0.0

    @property
    def history(self):
        return {
            "t": list(self._history_t),
            "ia": list(self._history_ia),
            "omega": list(self._history_omega),
            "va": list(self._history_va),
            "rpm": [w * 60 / (2*np.pi) for w in self._history_omega],
        }


class ACMotorSimulator:
    """
    Simplified AC induction motor simulation.
    Uses linear torque-slip characteristic near nominal point.
    """

    def __init__(self, params: ACMotorParams):
        self.p = params
        self.omega = 0.0
        self.slip = 1.0
        self.T_em = 0.0
        self.t = 0.0
        self.V_applied_pu = 1.0   # Applied voltage (per unit)

        self._history_omega: deque = deque(maxlen=2000)
        self._history_t: deque = deque(maxlen=2000)
        self._history_tem: deque = deque(maxlen=2000)

    def step(self, V_pu: float = 1.0, dt: float = 0.005) -> Tuple[float, float]:
        """Advance by one time step."""
        self.V_applied_pu = V_pu
        p = self.p

        # Slip
        if p.omega_sync > 0:
            self.slip = (p.omega_sync - self.omega) / p.omega_sync
        else:
            self.slip = 0.0

        self.slip = np.clip(self.slip, 0.0, 1.0)

        # Electromagnetic torque (linearized around nominal)
        # T = T_nom * (s / s_nom) for s <= s_nom (stable region)
        T_nom = p.P_nom / p.omega_nom
        if self.slip <= p.s_nom * 2:
            self.T_em = T_nom * (self.slip / p.s_nom) * V_pu**2
        else:
            # Breakdown torque region
            self.T_em = T_nom * 2.0 * V_pu**2 * p.s_nom / (self.slip + p.s_nom**2 / self.slip)

        # Motion equation
        domega_dt = (self.T_em - p.T_load - p.B * self.omega) / p.J
        self.omega += domega_dt * dt
        self.omega = max(0.0, min(self.omega, p.omega_sync * 1.05))
        self.t += dt

        self._history_omega.append(self.omega)
        self._history_t.append(self.t)
        self._history_tem.append(self.T_em)

        return self.T_em, self.omega

    @property
    def speed_rpm(self) -> float:
        return self.omega * 60 / (2 * np.pi)

    @property
    def speed_percent(self) -> float:
        return self.omega / self.p.omega_nom * 100

    def set_load_torque(self, T: float):
        self.p.T_load = T

    def reset(self):
        self.omega = 0.0
        self.slip = 1.0
        self.t = 0.0

    @property
    def history(self):
        return {
            "t": list(self._history_t),
            "omega": list(self._history_omega),
            "tem": list(self._history_tem),
            "rpm": [w * 60 / (2*np.pi) for w in self._history_omega],
        }


# ── PID/PI Controller ─────────────────────────────────────────────────────────

class MotorPIDController:
    """
    Discrete PI/PID speed controller for motor drives.

    Features:
    - Anti-windup (back-calculation method)
    - Output limiting (voltage / frequency)
    - Derivative on measurement (no derivative kick)
    - Mode: AUTO / MANUAL

    Usage:
        pid = MotorPIDController(kp=10.0, ki=50.0, kd=0.01, setpoint=150.0)
        Va = pid.compute(omega_measured=120.0, dt=0.001)
    """

    def __init__(
        self,
        kp: float = 10.0,
        ki: float = 50.0,
        kd: float = 0.0,
        setpoint: float = 0.0,
        output_min: float = -220.0,
        output_max: float = 220.0,
        anti_windup_gain: float = 0.1,
        name: str = "Speed PID",
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.setpoint = setpoint
        self.out_min = output_min
        self.out_max = output_max
        self.Kb = anti_windup_gain   # Anti-windup back-calculation gain
        self.name = name

        self._integral = 0.0
        self._prev_measurement = 0.0
        self._output = 0.0
        self._error = 0.0
        self._manual = False
        self._manual_out = 0.0

        self._history: List[dict] = []

    def compute(self, measurement: float, dt: float) -> float:
        """Compute control output."""
        if self._manual:
            return np.clip(self._manual_out, self.out_min, self.out_max)

        if dt <= 0:
            return self._output

        self._error = self.setpoint - measurement

        # P term
        p = self.kp * self._error

        # I term with anti-windup
        self._integral += self.ki * self._error * dt

        # D term on measurement (avoids derivative kick on setpoint change)
        d = -self.kd * (measurement - self._prev_measurement) / dt

        # Raw output
        raw = p + self._integral + d

        # Clamp
        output = np.clip(raw, self.out_min, self.out_max)

        # Back-calculation anti-windup
        if abs(raw) > abs(output):
            self._integral -= (raw - output) * self.Kb * dt

        self._prev_measurement = measurement
        self._output = output

        self._history.append({
            "t": len(self._history) * dt,
            "sp": self.setpoint,
            "pv": measurement,
            "error": self._error,
            "output": output,
            "p": p,
            "i": self._integral,
            "d": d,
        })
        if len(self._history) > 2000:
            self._history.pop(0)

        return output

    def set_setpoint(self, sp: float):
        self.setpoint = sp

    def set_manual(self, out: float):
        self._manual = True
        self._manual_out = out

    def set_auto(self):
        self._manual = False

    def reset(self):
        self._integral = 0.0
        self._prev_measurement = 0.0
        self._output = 0.0
        self._history.clear()

    @property
    def output(self) -> float:
        return self._output

    @property
    def error(self) -> float:
        return self._error

    @property
    def history(self) -> List[dict]:
        return self._history[-500:]
