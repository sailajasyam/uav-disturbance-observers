"""Extended suite of 40 additional UAV state and disturbance observers (41-80)."""

import math
import numpy as np


# --- Family A: Nonlinear & Smooth-Feedback ESOs (41-46) ---

class SinhNLESO:
    def __init__(self, omega_o: float = 15.0, gamma: float = 3.0):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.gamma = gamma
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        phi = e + 0.2 * np.sinh(np.clip(self.gamma * e, -2.0, 2.0))
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * phi, self.b3 * phi])
        return float(self.z[2])


class AsinhNLESO:
    def __init__(self, omega_o: float = 15.0, gamma: float = 6.0):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.gamma = gamma
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        phi = e + 0.3 * np.arcsinh(self.gamma * e)
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * phi, self.b3 * phi])
        return float(self.z[2])


class ErfNLESO:
    def __init__(self, omega_o: float = 15.0, gamma: float = 5.0):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.gamma = gamma
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        phi = e + 0.4 * math.erf(self.gamma * e)
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * phi, self.b3 * phi])
        return float(self.z[2])


class SwishNLESO:
    def __init__(self, omega_o: float = 15.0, gamma: float = 4.0):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.gamma = gamma
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        sig = 1.0 / (1.0 + np.exp(-self.gamma * abs(e)))
        phi = e * (0.5 + sig)
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * phi, self.b3 * phi])
        return float(self.z[2])


class SoftsignNLESO:
    def __init__(self, omega_o: float = 15.0, gamma: float = 8.0):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.gamma = gamma
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        phi = e + 0.4 * (self.gamma * e) / (1.0 + abs(self.gamma * e))
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * phi, self.b3 * phi])
        return float(self.z[2])


class DeadzoneESO:
    def __init__(self, omega_o: float = 15.0, dz: float = 1e-4):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.dz = dz
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        ed = 0.0 if abs(e) < self.dz else e - np.sign(e) * self.dz
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * ed, self.b3 * ed])
        return float(self.z[2])


# --- Family B: High-Order, Fractional & Multi-Time-Scale ESOs (47-52) ---

class FifthOrderESO:
    """5th-order ESO estimating [pos, vel, d, d_dot, d_ddot]."""

    def __init__(self, omega_o: float = 12.0):
        o = omega_o
        self.l = np.array([5 * o, 10 * o**2, 10 * o**3, 5 * o**4, o**5])
        self.z = np.zeros(5)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        dz = np.array([
            self.z[1] + self.l[0] * e,
            self.z[2] + u_nom + self.l[1] * e,
            self.z[3] + self.l[2] * e,
            self.z[4] + self.l[3] * e,
            self.l[4] * e,
        ])
        self.z += dt * dz
        return float(self.z[2])


class DiscreteESO:
    """Discrete-time pole-placed ESO."""

    def __init__(self, omega_o: float = 15.0):
        self.omega_o = omega_o
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        beta = np.exp(-self.omega_o * dt)
        l1 = 1.0 - beta**3
        l2 = (3.0 / (2.0 * dt)) * (1.0 - beta) ** 2 * (1.0 + beta)
        l3 = ((1.0 - beta) ** 3) / (dt**2)
        z_pred = np.array([
            self.z[0] + dt * self.z[1] + 0.5 * dt**2 * (u_nom + self.z[2]),
            self.z[1] + dt * (u_nom + self.z[2]),
            self.z[2],
        ])
        e = y - z_pred[0]
        self.z = z_pred + np.array([l1, l2, l3]) * e
        return float(self.z[2])


class DecoupledESO:
    def __init__(self, omega_o: float = 15.0):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        self.z[0] += dt * (self.z[1] + self.b1 * e)
        self.z[1] += dt * (self.z[2] + u_nom + self.b2 * e)
        self.z[2] += dt * (self.b3 * e)
        return float(self.z[2])


class SaturatedESO:
    def __init__(self, omega_o: float = 15.0, d_max: float = 10.0):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.d_max = d_max
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * e, self.b3 * e])
        self.z[2] = float(np.clip(self.z[2], -self.d_max, self.d_max))
        return float(self.z[2])


class ExponentialDecayESO:
    def __init__(self, omega_init: float = 22.0, omega_steady: float = 14.0):
        self.o_init = omega_init
        self.o_ss = omega_steady
        self.t = 0.0
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        self.t += dt
        o = self.o_ss + (self.o_init - self.o_ss) * np.exp(-2.0 * self.t)
        e = y - self.z[0]
        self.z += dt * np.array([self.z[1] + 3 * o * e, self.z[2] + u_nom + 3 * o**2 * e, o**3 * e])
        return float(self.z[2])


class DualRateESO:
    def __init__(self, omega_o: float = 15.0, hold_steps: int = 2):
        self.b1, self.b2, self.b3 = 3.0 * omega_o, 3.0 * omega_o**2, omega_o**3
        self.hold_steps = hold_steps
        self.k = 0
        self.y_held = 0.0
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        if self.k % self.hold_steps == 0:
            self.y_held = y
        self.k += 1
        e = self.y_held - self.z[0]
        self.z += dt * np.array([self.z[1] + self.b1 * e, self.z[2] + u_nom + self.b2 * e, self.b3 * e])
        return float(self.z[2])


# --- Family C: Sliding Mode & Robust Observers (53-58) ---

class ChatteringFreeSMO:
    def __init__(self, k1: float = 12.0, k2: float = 35.0):
        self.k1, self.k2 = k1, k2
        self.z = np.zeros(2)

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.z[0]
        phi = e / (abs(e) + 0.02)
        self.z += dt * np.array([self.z[1] + u_nom + self.k1 * phi, self.k2 * phi])
        return float(self.z[1])


class FastTerminalSMO:
    def __init__(self, k1: float = 10.0, k2: float = 35.0):
        self.k1, self.k2 = k1, k2
        self.z = np.zeros(2)

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.z[0]
        sw = e + (abs(e) ** 0.6) * np.tanh(e / 0.02)
        self.z += dt * np.array([self.z[1] + u_nom + self.k1 * sw, self.k2 * sw])
        return float(self.z[1])


class AdaptiveGainSMO:
    def __init__(self):
        self.z = np.zeros(2)
        self.k_adapt = 15.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.z[0]
        self.k_adapt = float(np.clip(self.k_adapt + dt * 20.0 * abs(e), 10.0, 45.0))
        sw = np.tanh(e / 0.02)
        self.z += dt * np.array([self.z[1] + u_nom + 10.0 * sw, self.k_adapt * sw])
        return float(self.z[1])


class EquivalentControlSMO:
    def __init__(self, k_sw: float = 15.0, tau: float = 0.04):
        self.k_sw, self.tau = k_sw, tau
        self.v_hat = 0.0
        self.d_eq = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.v_hat
        v_eq = self.k_sw * np.tanh(e / 0.015)
        self.v_hat += dt * (u_nom + v_eq)
        self.d_eq += dt * (v_eq - self.d_eq) / self.tau
        return float(self.d_eq)


class TwistingSMO:
    def __init__(self, k1: float = 12.0, k2: float = 35.0):
        self.k1, self.k2 = k1, k2
        self.z = np.zeros(2)

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.z[0]
        self.z += dt * np.array([self.z[1] + u_nom + self.k1 * np.tanh(e / 0.02), self.k2 * np.tanh(e / 0.02)])
        return float(self.z[1])


class SuboptimalSMO:
    def __init__(self, k1: float = 12.0, k2: float = 38.0):
        self.k1, self.k2 = k1, k2
        self.z = np.zeros(2)

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.z[0]
        sw = 0.8 * np.tanh(e / 0.015) + 0.2 * e
        self.z += dt * np.array([self.z[1] + u_nom + self.k1 * sw, self.k2 * sw])
        return float(self.z[1])


# --- Family D: Adaptive, Neural & Learning Observers (59-64) ---

class ChebyshevNNDO:
    def __init__(self, gamma_w: float = 30.0):
        self.w = np.zeros(4)
        self.gamma_w = gamma_w
        self.v_hat = 0.0

    @staticmethod
    def _cheb(x: float) -> np.ndarray:
        xn = float(np.tanh(x))
        return np.array([1.0, xn, 2 * xn**2 - 1.0, 4 * xn**3 - 3 * xn])

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        phi = self._cheb(vel_meas)
        d_hat = float(np.dot(self.w, phi))
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + d_hat + 12.0 * e)
        self.w += dt * (self.gamma_w * e * phi - 0.01 * self.w)
        return float(np.dot(self.w, phi))


class FourierNNDO:
    def __init__(self, gamma_w: float = 30.0):
        self.w = np.zeros(5)
        self.gamma_w = gamma_w
        self.v_hat = 0.0

    @staticmethod
    def _fourier(x: float) -> np.ndarray:
        return np.array([1.0, np.cos(x), np.sin(x), np.cos(2 * x), np.sin(2 * x)])

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        phi = self._fourier(vel_meas)
        d_hat = float(np.dot(self.w, phi))
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + d_hat + 12.0 * e)
        self.w += dt * (self.gamma_w * e * phi - 0.01 * self.w)
        return float(np.dot(self.w, phi))


class LegendreNNDO:
    def __init__(self, gamma_w: float = 30.0):
        self.w = np.zeros(4)
        self.gamma_w = gamma_w
        self.v_hat = 0.0

    @staticmethod
    def _leg(x: float) -> np.ndarray:
        xn = float(np.tanh(x))
        return np.array([1.0, xn, 0.5 * (3 * xn**2 - 1.0), 0.5 * (5 * xn**3 - 3 * xn)])

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        phi = self._leg(vel_meas)
        d_hat = float(np.dot(self.w, phi))
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + d_hat + 12.0 * e)
        self.w += dt * (self.gamma_w * e * phi - 0.01 * self.w)
        return float(np.dot(self.w, phi))


class ELMDisturbanceObserver:
    def __init__(self, hidden: int = 8, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.a = rng.normal(0.0, 1.0, size=hidden)
        self.b = rng.normal(0.0, 0.5, size=hidden)
        self.w = np.zeros(hidden)
        self.v_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        h = np.tanh(self.a * vel_meas + self.b)
        d_hat = float(np.dot(self.w, h))
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + d_hat + 12.0 * e)
        self.w += dt * (45.0 * e * h - 0.001 * self.w)
        return float(np.dot(self.w, h))


class WaveletNNDO:
    def __init__(self, centers: int = 5):
        self.c = np.linspace(-1.5, 1.5, centers)
        self.w = np.zeros(centers)
        self.v_hat = 0.0

    def _mexican_hat(self, x: float) -> np.ndarray:
        u = (x - self.c) / 0.8
        return (1.0 - u**2) * np.exp(-0.5 * u**2)

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        phi = self._mexican_hat(vel_meas)
        d_hat = float(np.dot(self.w, phi))
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + d_hat + 12.0 * e)
        self.w += dt * (35.0 * e * phi - 0.01 * self.w)
        return float(np.dot(self.w, phi))


class MRACDisturbanceObserver:
    def __init__(self, gamma_m: float = 25.0):
        self.gamma_m = gamma_m
        self.v_hat = 0.0
        self.d_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + self.d_hat + 10.0 * e)
        self.d_hat += dt * self.gamma_m * e
        return float(self.d_hat)


# --- Family E: Optimal, Stochastic & Filter-Based Observers (65-70) ---

class IteratedEKFObserver:
    def __init__(self):
        self.x = np.zeros(3)
        self.P = np.eye(3)
        self.Q = np.diag([1e-5, 1e-4, 0.05])
        self.R = np.array([[1e-4]])

    def step(self, y: float, u_nom: float, dt: float) -> float:
        F = np.array([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B = np.array([0.5 * dt**2, dt, 0.0])
        H = np.array([[1.0, 0.0, 0.0]])
        x_pred = F @ self.x + B * u_nom
        P_pred = F @ self.P @ F.T + self.Q
        x_it = x_pred.copy()
        for _ in range(3):
            K = P_pred @ H.T @ np.linalg.inv(H @ P_pred @ H.T + self.R)
            x_it = x_pred + (K * (y - x_it[0] - (H @ (x_pred - x_it))[0])).ravel()
        self.x = x_it
        self.P = (np.eye(3) - K @ H) @ P_pred
        return float(self.x[2])


class SquareRootKalmanObserver:
    def __init__(self):
        self.x = np.zeros(3)
        self.P = np.eye(3)
        self.Q = np.diag([1e-5, 1e-4, 0.05])
        self.R = 1e-4

    def step(self, y: float, u_nom: float, dt: float) -> float:
        F = np.array([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B = np.array([0.5 * dt**2, dt, 0.0])
        x_pred = F @ self.x + B * u_nom
        P_pred = F @ self.P @ F.T + self.Q
        S = P_pred[0, 0] + self.R
        K = P_pred[:, 0] / S
        self.x = x_pred + K * (y - x_pred[0])
        I_KH = np.eye(3) - np.outer(K, np.array([1.0, 0.0, 0.0]))
        self.P = I_KH @ P_pred @ I_KH.T + np.outer(K, K) * self.R
        return float(self.x[2])


class EnsembleKalmanObserver:
    def __init__(self, n_ens: int = 30, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.N = n_ens
        self.X = np.zeros((self.N, 3))
        self.X[:, 2] = self.rng.normal(0.0, 0.5, size=self.N)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        self.X[:, 0] += dt * self.X[:, 1] + self.rng.normal(0.0, 1e-3, size=self.N)
        self.X[:, 1] += dt * (u_nom + self.X[:, 2]) + self.rng.normal(0.0, 2e-3, size=self.N)
        self.X[:, 2] += self.rng.normal(0.0, 0.04, size=self.N)

        x_mean = np.mean(self.X, axis=0)
        y_ens = self.X[:, 0]
        y_mean = float(np.mean(y_ens))
        A = self.X - x_mean
        Ay = y_ens - y_mean
        Pxy = (A.T @ Ay) / (self.N - 1)
        Pyy = float((Ay @ Ay) / (self.N - 1)) + 1e-4
        K = Pxy / Pyy
        y_pert = y + self.rng.normal(0.0, 0.01, size=self.N)
        self.X += np.outer(y_pert - y_ens, K)
        return float(np.mean(self.X[:, 2]))


class FadingMemoryKalmanObserver:
    def __init__(self, alpha_fade: float = 1.02):
        self.alpha = alpha_fade
        self.x = np.zeros(3)
        self.P = np.eye(3)
        self.Q = np.diag([1e-5, 1e-4, 0.03])
        self.R = 1e-4

    def step(self, y: float, u_nom: float, dt: float) -> float:
        F = np.array([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B = np.array([0.5 * dt**2, dt, 0.0])
        x_pred = F @ self.x + B * u_nom
        P_pred = self.alpha * (F @ self.P @ F.T) + self.Q
        K = P_pred[:, 0] / (P_pred[0, 0] + self.R)
        self.x = x_pred + K * (y - x_pred[0])
        self.P = (np.eye(3) - np.outer(K, np.array([1.0, 0.0, 0.0]))) @ P_pred
        return float(self.x[2])


class AdaptiveQKalmanObserver:
    def __init__(self):
        self.x = np.zeros(3)
        self.P = np.eye(3)
        self.qd = 0.05
        self.R = 1e-4

    def step(self, y: float, u_nom: float, dt: float) -> float:
        F = np.array([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B = np.array([0.5 * dt**2, dt, 0.0])
        x_pred = F @ self.x + B * u_nom
        innov = y - x_pred[0]
        self.qd = float(np.clip(0.95 * self.qd + 0.05 * (innov**2) * 50.0, 0.02, 0.2))
        Q = np.diag([1e-5, 1e-4, self.qd])
        P_pred = F @ self.P @ F.T + Q
        K = P_pred[:, 0] / (P_pred[0, 0] + self.R)
        self.x = x_pred + K * innov
        self.P = (np.eye(3) - np.outer(K, np.array([1.0, 0.0, 0.0]))) @ P_pred
        return float(self.x[2])


class HuberRobustKalmanObserver:
    def __init__(self, delta_huber: float = 0.2):
        self.delta = delta_huber
        self.x = np.zeros(3)
        self.P = np.eye(3)
        self.Q = np.diag([1e-5, 1e-4, 0.05])
        self.R = 1e-4

    def step(self, y: float, u_nom: float, dt: float) -> float:
        F = np.array([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B = np.array([0.5 * dt**2, dt, 0.0])
        x_pred = F @ self.x + B * u_nom
        P_pred = F @ self.P @ F.T + self.Q
        innov = y - x_pred[0]
        w_huber = 1.0 if abs(innov) <= self.delta else self.delta / abs(innov)
        R_eff = self.R / max(w_huber, 0.1)
        K = P_pred[:, 0] / (P_pred[0, 0] + R_eff)
        self.x = x_pred + K * innov
        self.P = (np.eye(3) - np.outer(K, np.array([1.0, 0.0, 0.0]))) @ P_pred
        return float(self.x[2])


# --- Family F: Frequency, Polynomial & Model-Free Observers (71-76) ---

class ButterworthDiffObserver:
    def __init__(self, wc: float = 25.0):
        self.wc = wc
        self.z = np.zeros(2)
        self.u_filt = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        # 2nd-order Butterworth differentiator for vel_dot
        dz0 = self.z[1]
        dz1 = -(self.wc**2) * (self.z[0] - vel_meas) - 1.4142 * self.wc * self.z[1]
        self.z += dt * np.array([dz0, dz1])
        self.u_filt += dt * self.wc * (u_nom - self.u_filt)
        return float(self.z[1] - self.u_filt)


class LeadLagDisturbanceObserver:
    def __init__(self, gain: float = 15.0):
        self.gain = gain
        self.v_hat = 0.0
        self.d_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + self.d_hat + self.gain * e)
        self.d_hat += dt * (2.0 * self.gain * e)
        return float(self.d_hat)


class NotchFilteredDO:
    def __init__(self, tau: float = 0.05):
        self.tau = tau
        self.v_f = 0.0
        self.u_f = 0.0
        self.d_smooth = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        self.v_f += dt * (vel_meas - self.v_f) / self.tau
        self.u_f += dt * (u_nom - self.u_f) / self.tau
        d_raw = (vel_meas - self.v_f) / self.tau - self.u_f
        self.d_smooth += dt * 20.0 * (d_raw - self.d_smooth)
        return float(self.d_smooth)


class FIRMovingAvgObserver:
    def __init__(self, n_win: int = 10):
        self.n_win = n_win
        self.v_hist: list[float] = []
        self.u_hist: list[float] = []

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        self.v_hist.append(vel_meas)
        self.u_hist.append(u_nom)
        if len(self.v_hist) > self.n_win:
            self.v_hist.pop(0)
            self.u_hist.pop(0)
        if len(self.v_hist) < 2:
            return 0.0
        dv = (self.v_hist[-1] - self.v_hist[0]) / ((len(self.v_hist) - 1) * dt)
        return float(dv - np.mean(self.u_hist))


class ExponentialMovingAvgObserver:
    def __init__(self, alpha: float = 0.15):
        self.alpha = alpha
        self.v_ema = 0.0
        self.v_prev = 0.0
        self.d_ema = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        self.v_ema = self.alpha * vel_meas + (1.0 - self.alpha) * self.v_ema
        dv = (self.v_ema - self.v_prev) / max(dt, 1e-6)
        self.v_prev = self.v_ema
        self.d_ema = 0.1 * (dv - u_nom) + 0.9 * self.d_ema
        return float(self.d_ema)


class SimpsonIntegralObserver:
    def __init__(self, win: int = 20):
        self.win = win
        self.v_hist: list[float] = []
        self.u_hist: list[float] = []

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        self.v_hist.append(vel_meas)
        self.u_hist.append(u_nom)
        if len(self.v_hist) > self.win:
            self.v_hist.pop(0)
            self.u_hist.pop(0)
        if len(self.v_hist) < 3:
            return 0.0
        T = (len(self.v_hist) - 1) * dt
        u_int = float(np.trapezoid(self.u_hist, dx=dt)) if hasattr(np, "trapezoid") else float(np.trapz(self.u_hist, dx=dt))
        return float((self.v_hist[-1] - self.v_hist[0] - u_int) / T)


# --- Family G: Lyapunov, Passivity & Time-Varying Observers (77-80) ---

class PassivityBasedObserver:
    def __init__(self, kp: float = 12.0, ki: float = 28.0):
        self.kp, self.ki = kp, ki
        self.v_hat = 0.0
        self.d_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + self.d_hat + self.kp * e)
        self.d_hat += dt * self.ki * e
        return float(self.d_hat)


class ContractionTheoryObserver:
    def __init__(self, rate: float = 14.0):
        self.rate = rate
        self.v_hat = 0.0
        self.d_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.v_hat
        self.v_hat += dt * (u_nom + self.d_hat + 2.0 * self.rate * e)
        self.d_hat += dt * (self.rate**2 * 0.25 * e)
        return float(self.d_hat)


class ISSObserver:
    def __init__(self, k1: float = 12.0, k2: float = 30.0):
        self.k1, self.k2 = k1, k2
        self.v_hat = 0.0
        self.d_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.v_hat
        nl = e + 0.5 * (e**3)
        self.v_hat += dt * (u_nom + self.d_hat + self.k1 * nl)
        self.d_hat += dt * self.k2 * nl
        return float(self.d_hat)


class GainScheduledNDO:
    def __init__(self, l_min: float = 10.0, l_max: float = 22.0):
        self.l_min, self.l_max = l_min, l_max
        self.z = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        L = self.l_min + (self.l_max - self.l_min) * (1.0 - np.exp(-(vel_meas**2)))
        p_vel = L * vel_meas
        d_hat = self.z + p_vel
        self.z += dt * (-L * (u_nom + d_hat))
        return float(self.z + p_vel)
