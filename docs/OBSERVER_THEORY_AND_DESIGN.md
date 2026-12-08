# Mathematical Theory, Stability & Tuning Guide for UAV Observers

This document provides **graduate-level derivations, Lyapunov stability intuition, and practical tuning rules** for the 80 observers implemented in `uav-disturbance-observers`.

---

## 1. Unified Quadrotor Channel Formulation

Consider any translational ($x, y, z$) or rotational ($\phi, \theta, \psi$) channel of a 6-DOF quadrotor UAV:

$$\dot{x}_1 = x_2, \qquad \dot{x}_2 = b_0 u + \underbrace{\Delta f(x, t) + d_{\text{ext}}(t) + (b - b_0)u}_{d(t)}$$

where:
- $x_1$ is the measured position or attitude angle ($y = x_1 + \nu(t)$ with sensor noise $\nu$),
- $x_2$ is the linear or angular velocity,
- $b_0$ is the nominal control gain (e.g., $1/m$ or $1/I_{xx}$),
- $d(t)$ is the **lumped disturbance** combining external wind gusts, aerodynamic drag, payload mismatch, and actuator uncertainties.

Once an observer produces $\hat{d}(t)$, **active disturbance rejection** cancels it via:

$$u = \frac{u_0 - \hat{d}(t)}{b_0} \implies \dot{x}_2 \approx u_0 + \big(d(t) - \hat{d}(t)\big)$$

reducing the complex nonlinear, uncertain UAV channel to a nearly pure double integrator driven only by the tiny estimation residual $\tilde{d} = d - \hat{d}$.

---

## 2. Core Mathematical Formulations

### 2.1 Extended State Observers (LESO, NLESO, GPIO)
Treating $x_3 = d(t)$ as an augmented state with $\dot{x}_3 = h(t)$:

$$\begin{aligned}
\dot{\hat{z}}_1 &= \hat{z}_2 + \beta_1 e_1 \\
\dot{\hat{z}}_2 &= \hat{z}_3 + b_0 u + \beta_2 \phi(e_1) \\
\dot{\hat{z}}_3 &= \beta_3 \phi(e_1), \qquad e_1 = y - \hat{z}_1
\end{aligned}$$

- **LESO:** $\phi(e_1) = e_1$, with bandwidth parameterization $\beta_1 = 3\omega_o,\; \beta_2 = 3\omega_o^2,\; \beta_3 = \omega_o^3$, placing all observer poles at $-\omega_o$.
- **Tanh / Sigmoid / Arctan NLESO:** Smooth bounded nonlinearities ($\phi(e_1) = e_1 + c\tanh(\gamma e_1)$) boost small-error gain without causing startup peaking when $e_1(0)$ is large.
- **GPIO (4th/5th Order):** Adds $\hat{z}_4 \approx \dot{d}$ (and $\hat{z}_5 \approx \ddot{d}$) so polynomial/ramp wind gusts are tracked with zero steady-state lag.

### 2.2 Finite-Time, Fixed-Time & Prescribed-Time Observers
Using $\text{sig}^\alpha(e) = \lvert e\rvert^\alpha \text{sign}(e)$:
- **Finite-Time ESO ($\alpha \in (0, 1)$):** Guarantees $\tilde{z}(t) \equiv 0$ for $t \ge T(e_0)$, where $T(e_0) \propto \lVert e_0 \rVert^{1-\alpha}$.
- **Fixed-Time ESO ($\alpha \in (0,1),\; \beta > 1$):** Combines $\text{sig}^{\alpha_i}(e) + \text{sig}^{\beta_i}(e)$ so convergence time is bounded by $T_{\max}$ **independently of initial error $e_0$**.
- **Prescribed-Time ESO:** Scales $\omega(t) \propto (T_c - t)^{-1}$ (clamped at $\omega_{\max}$ for numerical safety) to guarantee convergence before a chosen deadline $T_c$.

### 2.3 Sliding Mode & Levant Differentiators (STO, ISMO, TSMO, HOSMO)
For velocity-measured channels ($e_v = v - \hat{v}$), the **Super-Twisting Observer** uses:

$$\dot{\hat{v}} = \hat{d} + u_{\text{nom}} + k_1 \lvert e_v \rvert^{1/2} \text{sign}(e_v), \qquad \dot{\hat{d}} = k_2 \text{sign}(e_v)$$

With $k_2 > \sup\lvert\dot{d}\rvert$ and $k_1 > \sqrt{2 k_2}$, Lyapunov analysis guarantees finite-time exact estimation of both $v$ and $d(t)$ while keeping $\hat{d}(t)$ continuous.

### 2.4 Nonlinear Disturbance Observer (Chen's NDO) & UDE
- **NDO:** Introduces auxiliary state $z$ with $\hat{d} = z + L v$ and $\dot{z} = -L(u_{\text{nom}} + \hat{d})$, yielding $\dot{\tilde{d}} = -L\tilde{d} + \dot{d}$ (exponential decay with rate $L$).
- **UDE:** Filters both $v$ and $u_{\text{nom}}$ through $G_f(s) = \frac{1}{\tau s + 1}$: $\hat{d} = G_f(s)(\dot{v} - u_{\text{nom}})$ implemented causally without differentiating $v$.

### 2.5 Stochastic Kalman & Bayesian Filters (EKF, UKF, CKF, EnKF, PF, Huber)
Augmenting $x = [p, v, d]^T$ with random-walk disturbance $d_{k+1} = d_k + w_d$:
- **EKF / IEKF:** Linearizes around $\hat{x}_k$ ($O(n^3)$).
- **UKF / CKF:** Propagates deterministic sigma/cubature points through nonlinear dynamics without Jacobians.
- **Huber Kalman:** Replaces $R$ with $R_{\text{eff}} = R / w_{\text{Huber}}$ when innovation $\lvert y - \hat{y}\rvert > \delta$, rejecting GPS/sensor spikes.

### 2.6 Neural & Orthogonal-Basis Observers (RBF, Chebyshev, Fourier, Legendre, Wavelet, ELM)
Approximates state-dependent disturbances $d(x) = W^{*T} \Phi(x) + \varepsilon(x)$ with online Lyapunov-stable adaptation:

$$\dot{W} = \Gamma e_v \Phi(x) - \sigma W$$

where $-\sigma W$ ($\sigma$-modification) prevents parameter drift under measurement noise.

---

## 3. Practical Tuning Rules of Thumb for UAVs

1. **Observer Bandwidth ($\omega_o$) vs. Controller Bandwidth ($\omega_c$):**
   Set $\omega_o \approx (3 \text{ to } 5) \omega_c$ so the observer estimates disturbances faster than the controller reacts, without amplifying IMU/GPS noise.
2. **Peaking Suppression:**
   If startup overshoot occurs, switch from `LinearESO` to `TanhNLESO`, `SigmoidNLESO`, `PiecewiseLinearESO`, or `ExponentialDecayESO`.
3. **Noisy Measurements:**
   Use `AugmentedEKFDisturbanceObserver`, `UKFDisturbanceObserver`, `HuberRobustKalmanObserver`, `UDEObserver` ($\tau \in [0.03, 0.1]\text{s}$), or `SimpsonIntegralObserver`.
4. **Fast Sinusoidal / Time-Varying Gusts:**
   Use `GPIOObserver`, `FifthOrderESO`, `HarmonicDisturbanceObserver`, or `SuperTwistingObserver`.
