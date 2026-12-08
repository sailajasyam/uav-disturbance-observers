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


class LinearESO:
    """Bandwidth-parameterized 3rd-order Linear Extended State Observer (LESO)."""

    def __init__(self, omega_o: float = 15.0):
        self.b1 = 3.0 * omega_o
        self.b2 = 3.0 * omega_o**2
        self.b3 = omega_o**3
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        dz0 = self.z[1] + self.b1 * e
        dz1 = self.z[2] + u_nom + self.b2 * e
        dz2 = self.b3 * e
        self.z += dt * np.array([dz0, dz1, dz2])
        return float(self.z[2])


class FalNLESO:
    """Han's original fal(e, alpha, delta) Nonlinear Extended State Observer."""

    def __init__(self, omega_o: float = 15.0, alpha: float = 0.5, delta: float = 0.05):
        self.b1 = 3.0 * omega_o
        self.b2 = 3.0 * omega_o**2
        self.b3 = omega_o**3
        self.alpha = alpha
        self.delta = delta
        self.z = np.zeros(3)

    def _fal(self, e: float, a: float) -> float:
        if abs(e) <= self.delta:
            return float(e / (self.delta ** (1.0 - a)))
        return float((abs(e) ** a) * np.sign(e))

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        dz0 = self.z[1] + self.b1 * e
        dz1 = self.z[2] + u_nom + self.b2 * self._fal(e, self.alpha)
        dz2 = self.b3 * self._fal(e, 0.25)
        self.z += dt * np.array([dz0, dz1, dz2])
        return float(self.z[2])


class FiniteTimeESO:
    """Homogeneous Finite-Time Extended State Observer (alpha < 1)."""

    def __init__(self, k1: float = 18.0, k2: float = 80.0, k3: float = 120.0):
        self.k1, self.k2, self.k3 = k1, k2, k3
        self.a1, self.a2, self.a3 = 0.8, 0.6, 0.4
        self.z = np.zeros(3)

    @staticmethod
    def _sig(v: float, p: float) -> float:
        return float((abs(v) ** p) * np.tanh(v / 0.02))

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        dz0 = self.z[1] + self.k1 * self._sig(e, self.a1)
        dz1 = self.z[2] + u_nom + self.k2 * self._sig(e, self.a2)
        dz2 = self.k3 * self._sig(e, self.a3)
        self.z += dt * np.array([dz0, dz1, dz2])
        return float(self.z[2])


class GPIOObserver:
    """Generalized Proportional Integral Observer (estimates d and d_dot)."""

    def __init__(self, omega_o: float = 14.0):
        # 4th-order observer: [pos_hat, vel_hat, d_hat, d_dot_hat]
        self.l1 = 4.0 * omega_o
        self.l2 = 6.0 * omega_o**2
        self.l3 = 4.0 * omega_o**3
        self.l4 = omega_o**4
        self.z = np.zeros(4)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        dz0 = self.z[1] + self.l1 * e
        dz1 = self.z[2] + u_nom + self.l2 * e
        dz2 = self.z[3] + self.l3 * e
        dz3 = self.l4 * e
        self.z += dt * np.array([dz0, dz1, dz2, dz3])
        return float(self.z[2])


class UDEObserver:
    """Uncertainty and Disturbance Estimator (low-pass filter Gf = 1/(tau*s + 1))."""

    def __init__(self, tau: float = 0.05):
        self.tau = tau
        self.v_filt = 0.0
        self.u_filt = 0.0

    def step(self, vel: float, u_nom: float, dt: float) -> float:
        # d_hat = (vel - v_filt)/tau - u_filt where v_filt = Gf(vel), u_filt = Gf(u)
        self.v_filt += dt * (vel - self.v_filt) / self.tau
        self.u_filt += dt * (u_nom - self.u_filt) / self.tau
        return float((vel - self.v_filt) / self.tau - self.u_filt)


class AdaptiveNeuralObserver:
    """RBF Neural-Network Adaptive Disturbance Observer."""

    def __init__(self, num_centers: int = 7, gamma_w: float = 25.0, sigma_w: float = 0.05):
        self.centers = np.linspace(-2.0, 2.0, num_centers)
        self.width = 0.8
        self.gamma_w = gamma_w
        self.sigma_w = sigma_w
        self.w = np.zeros(num_centers)
        self.vel_hat = 0.0
        self.k_obs = 12.0

    def _rbf(self, x_in: float) -> np.ndarray:
        return np.exp(-((x_in - self.centers) ** 2) / (2.0 * self.width**2))

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        phi = self._rbf(vel_meas)
        d_hat = float(np.dot(self.w, phi))
        e = vel_meas - self.vel_hat
        self.vel_hat += dt * (u_nom + d_hat + self.k_obs * e)
        self.w += dt * (self.gamma_w * e * phi - self.sigma_w * self.w)
        return float(np.dot(self.w, phi))
