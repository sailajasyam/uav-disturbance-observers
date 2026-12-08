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


class KalmanStateObserver:
    """Discrete-time Kalman Filter state observer for 2-state [pos, vel]."""

    def __init__(self, dt: float = 0.002, q_var: float = 1e-4, r_var: float = 1e-4):
        self.dt = dt
        self.x_hat = np.zeros(2)
        self.P = np.eye(2)
        self.Q = np.eye(2) * q_var
        self.R = np.array([[r_var]])

    def step(self, y: float, u: float, dt: float) -> np.ndarray:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([0.5 * dt**2, dt])
        H = np.array([[1.0, 0.0]])
        x_pred = F @ self.x_hat + B * u
        P_pred = F @ self.P @ F.T + self.Q
        S = H @ P_pred @ H.T + self.R
        K = P_pred @ H.T @ np.linalg.inv(S)
        self.x_hat = x_pred + (K * (y - (H @ x_pred)[0])).ravel()
        self.P = (np.eye(2) - K @ H) @ P_pred
        return self.x_hat.copy()


class AugmentedEKFDisturbanceObserver:
    """Augmented [pos, vel, d] Kalman/EKF treating disturbance d as a random walk."""

    def __init__(self):
        self.x = np.zeros(3)
        self.P = np.eye(3) * 1.0
        self.Q = np.diag([1e-5, 1e-4, 0.05])
        self.R = np.array([[1e-4]])

    def step(self, y: float, u_nom: float, dt: float) -> float:
        F = np.array([[1.0, dt, 0.5 * dt**2], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B = np.array([0.5 * dt**2, dt, 0.0])
        H = np.array([[1.0, 0.0, 0.0]])
        x_pred = F @ self.x + B * u_nom
        P_pred = F @ self.P @ F.T + self.Q
        S = H @ P_pred @ H.T + self.R
        K = P_pred @ H.T @ np.linalg.inv(S)
        self.x = x_pred + (K * (y - x_pred[0])).ravel()
        self.P = (np.eye(3) - K @ H) @ P_pred
        return float(self.x[2])


class UKFDisturbanceObserver:
    """Unscented (sigma-point) Kalman Filter for [pos, vel, d] estimation."""

    def __init__(self):
        self.x = np.zeros(3)
        self.P = np.eye(3) * 1.0
        self.Q = np.diag([1e-5, 1e-4, 0.05])
        self.R = 1e-4

    def step(self, y: float, u_nom: float, dt: float) -> float:
        n = 3
        alpha, kappa = 0.5, 0.0
        lam = alpha**2 * (n + kappa) - n
        Wm = np.full(2 * n + 1, 0.5 / (n + lam))
        Wc = Wm.copy()
        Wm[0] = lam / (n + lam)
        Wc[0] = Wm[0] + (1.0 - alpha**2 + 2.0)

        sqrt_P = np.linalg.cholesky((n + lam) * (self.P + 1e-9 * np.eye(n)))
        sigmas = np.zeros((2 * n + 1, n))
        sigmas[0] = self.x
        for i in range(n):
            sigmas[i + 1] = self.x + sqrt_P[:, i]
            sigmas[n + i + 1] = self.x - sqrt_P[:, i]

        # Propagate sigma points
        sigmas_p = np.zeros_like(sigmas)
        for i, s in enumerate(sigmas):
            sigmas_p[i] = [
                s[0] + dt * s[1] + 0.5 * dt**2 * (u_nom + s[2]),
                s[1] + dt * (u_nom + s[2]),
                s[2],
            ]

        x_pred = np.sum(Wm[:, None] * sigmas_p, axis=0)
        P_pred = self.Q.copy()
        for i in range(2 * n + 1):
            dx = sigmas_p[i] - x_pred
            P_pred += Wc[i] * np.outer(dx, dx)

        y_sig = sigmas_p[:, 0]
        y_pred = float(np.sum(Wm * y_sig))
        S = self.R + float(np.sum(Wc * (y_sig - y_pred) ** 2))
        Pxy = np.sum(Wc[:, None] * (sigmas_p - x_pred) * (y_sig - y_pred)[:, None], axis=0)
        K = Pxy / S
        self.x = x_pred + K * (y - y_pred)
        self.P = P_pred - np.outer(K, K) * S
        return float(self.x[2])


class IntegralSlidingModeObserver:
    """Integral Sliding Mode Observer (ISMO) eliminating reaching phase."""

    def __init__(self, k_int: float = 12.0, k_sw: float = 10.0):
        self.k_int = k_int
        self.k_sw = k_sw
        self.vel_hat = 0.0
        self.e_int = 0.0
        self.d_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.vel_hat
        self.e_int += dt * e
        s = e + self.k_int * self.e_int
        inj = self.k_sw * np.tanh(s / 0.02) + self.k_int * e
        self.vel_hat += dt * (u_nom + inj)
        self.d_hat += dt * 15.0 * (inj - self.d_hat)
        return float(self.d_hat)


class TerminalSlidingModeObserver:
    """Nonsingular Terminal Sliding Mode Observer (TSMO)."""

    def __init__(self, k1: float = 10.0, k2: float = 30.0, p: float = 0.7):
        self.k1 = k1
        self.k2 = k2
        self.p = p
        self.z = np.zeros(2)  # [vel_hat, d_hat]

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.z[0]
        term = (abs(e) ** self.p) * np.tanh(e / 0.02)
        dz0 = self.z[1] + u_nom + self.k1 * (e + term)
        dz1 = self.k2 * (e + term)
        self.z[0] += dt * dz0
        self.z[1] += dt * dz1
        return float(self.z[1])


class FuzzyGainScheduledObserver:
    """Fuzzy-membership gain-scheduled ESO (adapts bandwidth to error magnitude)."""

    def __init__(self, omega_min: float = 10.0, omega_max: float = 22.0):
        self.omega_min = omega_min
        self.omega_max = omega_max
        self.z = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        e = y - self.z[0]
        mu = 1.0 - np.exp(-(e**2) / 0.02)  # Gaussian fuzzy membership in [0, 1]
        omega = self.omega_min + mu * (self.omega_max - self.omega_min)
        dz0 = self.z[1] + 3.0 * omega * e
        dz1 = self.z[2] + u_nom + 3.0 * omega**2 * e
        dz2 = omega**3 * e
        self.z += dt * np.array([dz0, dz1, dz2])
        return float(self.z[2])


class BacksteppingDisturbanceObserver:
    """Lyapunov-backstepping adaptive disturbance estimator."""

    def __init__(self, k1: float = 12.0, gamma_d: float = 25.0):
        self.k1 = k1
        self.gamma_d = gamma_d
        self.vel_hat = 0.0
        self.d_hat = 0.0

    def step(self, vel_meas: float, u_nom: float, dt: float) -> float:
        e = vel_meas - self.vel_hat
        self.vel_hat += dt * (u_nom + self.d_hat + self.k1 * e)
        self.d_hat += dt * self.gamma_d * e
        return float(self.d_hat)


class CascadeESO:
    """Two-stage Cascaded ESO (outer primary ESO + inner residual ESO)."""

    def __init__(self, omega1: float = 12.0, omega2: float = 18.0):
        self.o1 = omega1
        self.o2 = omega2
        self.z1 = np.zeros(3)
        self.z2 = np.zeros(3)

    def step(self, y: float, u_nom: float, dt: float) -> float:
        # Stage 1
        e1 = y - self.z1[0]
        self.z1 += dt * np.array([
            self.z1[1] + 3.0 * self.o1 * e1,
            self.z1[2] + u_nom + 3.0 * self.o1**2 * e1,
            self.o1**3 * e1,
        ])
        # Stage 2 refines residual disturbance
        e2 = y - self.z2[0]
        self.z2 += dt * np.array([
            self.z2[1] + 3.0 * self.o2 * e2,
            self.z1[2] + self.z2[2] + u_nom + 3.0 * self.o2**2 * e2,
            self.o2**3 * e2,
        ])
        return float(self.z1[2] + self.z2[2])
