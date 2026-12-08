"""Unified Python implementation of 6 UAV state and disturbance observers."""

import numpy as np


class LuenbergerObserver:
    """Classic pole-placed Luenberger linear state observer."""

    def __init__(self, A: np.ndarray, B: np.ndarray, C: np.ndarray, L: np.ndarray):
        self.A, self.B, self.C, self.L = A, B, C, L
        self.x_hat = np.zeros(A.shape[0])

    def step(self, y: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        e = y - self.C @ self.x_hat
        dx = self.A @ self.x_hat + self.B @ u + self.L @ e
        self.x_hat = self.x_hat + dt * dx
        return self.x_hat.copy()


class HighGainObserver:
    """2nd-order High-Gain Observer (HGO) with epsilon scaling."""

    def __init__(self, eps: float = 0.05, alpha1: float = 2.0, alpha2: float = 1.0):
        self.eps = eps
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.x_hat = np.zeros(2)

    def step(self, y: float, u: float, dt: float) -> np.ndarray:
        e = y - self.x_hat[0]
        dx0 = self.x_hat[1] + (self.alpha1 / self.eps) * e
        dx1 = u + (self.alpha2 / (self.eps**2)) * e
        self.x_hat[0] += dt * dx0
        self.x_hat[1] += dt * dx1
        return self.x_hat.copy()


class NonlinearDisturbanceObserver:
    """Chen's auxiliary-variable Nonlinear Disturbance Observer (NDO)."""

    def __init__(self, gain: float = 10.0):
        self.L = gain
        self.z = 0.0

    def step(self, vel: float, u_nom: float, dt: float) -> float:
        p_vel = self.L * vel
        d_hat = self.z + p_vel
        dz = -self.L * (u_nom + d_hat)
        self.z += dt * dz
        return float(self.z + p_vel)


class SuperTwistingObserver:
    """Levant's 2nd-order Super-Twisting Sliding Mode Observer (STO)."""

    def __init__(self, k1: float = 8.0, k2: float = 25.0):
        self.k1 = k1
        self.k2 = k2
        self.z = np.zeros(2)  # [vel_hat, d_hat]

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.z[0]
        dz0 = self.z[1] + u_nom + self.k1 * np.sqrt(abs(e) + 1e-8) * np.tanh(e / 0.02)
        dz1 = self.k2 * np.tanh(e / 0.02)
        self.z[0] += dt * dz0
        self.z[1] += dt * dz1
        return float(self.z[1])


class TanhNLESO:
    """Smooth tanh-based Nonlinear Extended State Observer."""

    def __init__(self, omega_o: float = 15.0, gamma: float = 5.0):
        self.b1 = 3.0 * omega_o
        self.b2 = 3.0 * omega_o**2
        self.b3 = omega_o**3
        self.gamma = gamma
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        phi = e + 0.5 * np.tanh(self.gamma * e)
        dz0 = self.z[1] + self.b1 * e
        dz1 = self.z[2] + u_nom + self.b2 * phi
        dz2 = self.b3 * phi
        self.z += dt * np.array([dz0, dz1, dz2])
        return float(self.z[2])


class FixedTimeESO:
    """Bi-power Fixed-Time Extended State Observer (FTESO)."""

    def __init__(self, k1: float = 18.0, k2: float = 80.0, k3: float = 120.0):
        self.k1, self.k2, self.k3 = k1, k2, k3
        self.a1, self.a2, self.a3 = 0.8, 0.6, 0.4
        self.b1, self.b2, self.b3 = 1.2, 1.4, 1.6
        self.z = np.zeros(3)

    @staticmethod
    def _sig(v: float, p: float) -> float:
        return float((abs(v) ** p) * np.tanh(v / 0.02))

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        dz0 = self.z[1] + self.k1 * (self._sig(e, self.a1) + self._sig(e, self.b1))
        dz1 = self.z[2] + u_nom + self.k2 * (self._sig(e, self.a2) + self._sig(e, self.b2))
        dz2 = self.k3 * (self._sig(e, self.a3) + self._sig(e, self.b3))
        self.z += dt * np.array([dz0, dz1, dz2])
        return float(self.z[2])
