# UAV Disturbance & State Observers Suite (80 Observers)

A unified **MATLAB & Python** benchmark and reference suite implementing **80 state and disturbance observers** for Unmanned Aerial Vehicles (UAVs), designed for **control engineering students, graduate researchers, and flight-control scholars**.

---

## 1. Problem Formulation: Why Observers Matter in UAV Flight

In quadrotor and multi-rotor UAVs, real-world flight is continuously perturbed by **wind gusts, rotor downwash, ground effect, payload mass variations, battery voltage drop, and aerodynamic blade-flapping**. Rather than modeling every physical effect explicitly, modern disturbance-rejection control lumps all unmodeled dynamics and external perturbations into a single **total (lumped) disturbance** $d(t)$:

$$\dot{x}_1 = x_2, \qquad \dot{x}_2 = b_0 u + d(t)$$

where $x_1$ is position, $x_2$ is velocity, $u$ is the nominal control input, and $b_0$ is the nominal control effectiveness. An **observer** reconstructs unmeasured states ($x_2$) and/or the unknown disturbance $\hat{d}(t)$ in real time from noisy sensor measurements $y$, enabling **active feedforward cancellation** ($u = u_0 - \hat{d}/b_0$) without requiring excessive feedback gains.

---

## 1.5 Quick Integration Example (Plug Any Observer into a UAV Loop)

All 80 observers share a clean, consistent `.step(...)` interface in Python:

```python
from uav_observers import TanhNLESO, SuperTwistingObserver, AugmentedEKFDisturbanceObserver

obs = TanhNLESO(omega_o=15.0, gamma=5.0)
dt = 0.002
pos, vel = 0.0, 0.0

for _ in range(1000):
    u_nom = -2.0 * pos - 1.5 * vel       # Nominal PD control
    d_hat = obs.step(pos, u_nom, dt)     # Estimate lumped disturbance
    u_total = u_nom - d_hat              # Active disturbance rejection
    vel += dt * (u_total + 1.2)          # 1.2 m/s^2 wind gust
    pos += dt * vel
```

> 📖 **Deep-Dive Theory:** See [docs/OBSERVER_THEORY_AND_DESIGN.md](docs/OBSERVER_THEORY_AND_DESIGN.md) for full mathematical derivations, Lyapunov stability sketches, and practical UAV tuning rules ($\omega_o$ vs. $\omega_c$, peaking suppression, and noise filtering).

---

## 2. Technical Guide by Observer Family (For Students & Scholars)

### A. Linear & Classical State Observers (`Luenberger`, `HGO`, `Kalman`, `Deadbeat`)
Classical **Luenberger observers** place error-dynamics eigenvalues via linear gain $L(y - C\hat{x})$, offering exponential convergence when system matrices $(A, B, C)$ are known. **High-Gain Observers (HGO)** scale gains by $1/\varepsilon^i$ to dominate nonlinearities, though very small $\varepsilon$ can induce an initial **peaking phenomenon** and amplify high-frequency sensor noise. **Kalman filters** optimize the bias-variance trade-off under Gaussian process/measurement noise $(Q, R)$, while **Deadbeat observers** place discrete poles at the origin for finite-step convergence in noise-free settings.

### B. Extended State Observers (`LESO`, `NLESO` Variants, `Cascade`, `GPIO`, `Dual-Rate`)
Introduced by Jingqing Han in **Active Disturbance Rejection Control (ADRC)**, an **Extended State Observer (ESO)** augments the plant with an extra state $z_3 \approx d(t)$. **Linear ESOs (LESO)** parameterize all gains with a single bandwidth $\omega_o$, making tuning intuitive. **Nonlinear ESOs (NLESO)**—using `fal`, `tanh`, `sigmoid`, `arctan`, `sinh`, `asinh`, `erf`, `swish`, or `softsign`—provide *high gain for small errors* (fast steady-state precision) and *bounded gain for large errors* (suppressing startup peaking). **GPIO** adds higher-order states ($\dot{d}, \ddot{d}$) to track ramp and sinusoidal gusts, while **Cascade ESO** and **Event-Triggered ESO** reduce peaking and communication load.

### C. Finite-Time, Fixed-Time & Prescribed-Time Observers (`FiniteTimeESO`, `FTESO`, `PTESO`)
While linear observers converge asymptotically ($t \to \infty$), **Finite-Time ESOs** use fractional powers $\lvert e\rvert^\alpha \text{sign}(e)$ ($0 < \alpha < 1$) to guarantee exact convergence in finite time $T(e_0)$—though $T$ still grows with initial error $e_0$. **Fixed-Time ESOs (FTESO)** combine sub-linear and super-linear terms ($\alpha < 1, \beta > 1$) so the settling time bound $T_{\max}$ is **independent of initial conditions**. **Prescribed-Time ESOs (PTESO)** use time-varying gain scheduling to enforce convergence before a user-chosen deadline $T_c$.

### D. Sliding Mode & Higher-Order Differentiators (`STO`, `ISMO`, `TSMO`, `SOSMO`, `HOSMO`)
**Sliding Mode Observers (SMOs)** inject discontinuous or smooth-boundary switching signals to force the estimation error onto a sliding manifold, achieving **complete invariance to matched bounded disturbances** once sliding begins. Levant's **Super-Twisting Observer (STO)** and **Higher-Order SMO (HOSMO)** hide switching inside an integral, yielding continuous disturbance estimates without severe chattering—ideal for UAV attitude and velocity differentiation.

### E. Nonlinear Kalman & Bayesian Filters (`EKF`, `UKF`, `CKF`, `IEKF`, `EnKF`, `EIF`, `PF`, `Huber`)
When UAV sensors (GPS, barometer, IMU) exhibit significant stochastic noise or outliers, **Augmented EKF**, **Unscented Kalman Filter (UKF)**, and **Cubature Kalman Filter (CKF)** treat $d(t)$ as a random-walk state and propagate covariance through nonlinear dynamics. **Huber Robust Kalman** down-weights GPS/sensor outliers via M-estimation, while **Particle Filters (SIR-PF)** handle non-Gaussian multi-modal uncertainty at higher computational cost.

### F. Neural, Orthogonal-Basis & Adaptive Observers (`RBF-NN`, `Chebyshev`, `Fourier`, `Legendre`, `Wavelet`, `ELM`)
When disturbances depend systematically on flight state (e.g., quadratic aerodynamic drag $c_d v\lvert v\rvert$ or ground effect), **Radial Basis Function Neural Networks (RBF-ANO)**, **Wavelet NNs**, **Extreme Learning Machines (ELM)**, and **Orthogonal Polynomial NNs** (`Chebyshev`, `Fourier`, `Legendre`) learn the unknown disturbance function online via Lyapunov-derived weight update laws ($\dot{W} = \Gamma e \Phi(x) - \sigma W$).

### G. Frequency-Domain, Passivity & Contraction Observers (`UDE`, `H-inf`, `Harmonic`, `Passivity`, `Contraction`)
**Uncertainty and Disturbance Estimators (UDE)** invert plant dynamics through a low-pass filter $G_f(s) = \frac{1}{\tau s + 1}$, offering a clean frequency-domain bandwidth interpretation. **Harmonic Disturbance Observers** embed an internal oscillator at $\omega_h$ to cancel periodic rotor/wind vibrations, while **Passivity-Based** and **Contraction-Theory** observers provide formal global stability certificates for nonlinear flight envelopes.

---

## 3. Scholarly Trade-Off & Selection Matrix

| Observer Family | Convergence | Noise Sensitivity | Peaking / Chattering | Compute Cost | Best UAV Use-Case |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Luenberger / HGO** | Exponential | High (HGO) | High peaking | Very Low | Linearized hover & nominal flight |
| **LESO / NLESO** | Asymptotic / Practical | Moderate | Low (`tanh`/`sigmoid`) | Low | General ADRC wind & payload rejection |
| **FTESO / PTESO** | Fixed / Prescribed Time | Moderate | Low–Moderate | Low | Aggressive maneuvers & fast recovery |
| **Sliding Mode (STO/HOSMO)** | Finite-Time | Low–Moderate | Low (2nd-order) | Low | Robust differentiation & matched gusts |
| **Kalman / EKF / UKF / PF** | Stochastic Optimal | **Very Low** | None | Med–High | Noisy GPS/IMU/Baro multi-sensor fusion |
| **Neural / Orthogonal NN** | Adaptive Asymptotic | Low | None | Medium | State-dependent drag & ground effect |
| **UDE / Notch / Integral** | Exponential / LPF | **Low** | None | Very Low | Embedded microcontrollers & clean tuning |

---

## 4. Complete Observer Matrix (1–80)

| # | Observer Type | Class / File | Category | Outputs (`out`) |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Luenberger Observer** | `LuenbergerObserver` | Linear State | $\hat{x}$ |
| **2** | **High-Gain Observer (HGO)** | `high_gain_observer.m`, `HighGainObserver` | Linear / Singularly Perturbed | $\hat{x}$ |
| **3** | **Kalman State Observer** | `KalmanStateObserver` | Stochastic Optimal | $\hat{x}$ |
| **4** | **Deadbeat Observer** | `DeadbeatObserver` | Discrete Finite-Step | $\hat{x}$ |
| **5** | **Nonlinear Disturbance Observer (NDO)** | `nonlinear_disturbance_observer.m`, `NonlinearDisturbanceObserver` | Auxiliary Variable | $\hat{d}$ |
| **6** | **Super-Twisting Observer (STO)** | `super_twisting_observer.m`, `SuperTwistingObserver` | 2nd-Order Sliding Mode | $\hat{d}$ |
| **7** | **Integral Sliding Mode Observer (ISMO)** | `IntegralSlidingModeObserver` | Sliding Mode | $\hat{d}$ |
| **8** | **Terminal Sliding Mode Observer (TSMO)** | `TerminalSlidingModeObserver` | Sliding Mode | $\hat{d}$ |
| **9** | **Second-Order SMO (SOSMO)** | `SecondOrderSlidingModeObserver` | Sliding Mode | $\hat{d}$ |
| **10** | **Higher-Order SMO (HOSMO)** | `HigherOrderSlidingModeObserver` | 3rd-Order Levant Differentiator | $\hat{d}$ |
| **11** | **Linear ESO (LESO)** | `LinearESO` | Extended State | $\hat{d}$ |
| **12** | **Fal-NLESO** | `FalNLESO` | Nonlinear ESO | $\hat{d}$ |
| **13** | **Tanh-NLESO** | `TanhNLESO` | Nonlinear ESO | $\hat{d}$ |
| **14** | **Sigmoid-NLESO** | `SigmoidNLESO` | Nonlinear ESO | $\hat{d}$ |
| **15** | **Arctan-NLESO** | `ArctanNLESO` | Nonlinear ESO | $\hat{d}$ |
| **16** | **Piecewise-Linear ESO** | `PiecewiseLinearESO` | Anti-Peaking ESO | $\hat{d}$ |
| **17** | **Finite-Time ESO** | `FiniteTimeESO` | Homogeneous ESO | $\hat{d}$ |
| **18** | **Fixed-Time ESO (FTESO)** | `FixedTimeESO` | Bi-Power ESO | $\hat{d}$ |
| **19** | **Prescribed-Time ESO (PTESO)** | `PrescribedTimeESO` | Time-Varying Gain ESO | $\hat{d}$ |
| **20** | **GPIO Observer** | `gpio_observer.m`, `GPIOObserver` | High-Order ESO | $\hat{d}, \dot{\hat{d}}$ |
| **21** | **Cascade ESO** | `CascadeESO` | Dual-Stage ESO | $\hat{d}$ |
| **22** | **Fuzzy Gain-Scheduled ESO** | `FuzzyGainScheduledObserver` | Fuzzy Adaptive ESO | $\hat{d}$ |
| **23** | **Adaptive Bandwidth ESO** | `AdaptiveBandwidthESO` | Residual-Adaptive ESO | $\hat{d}$ |
| **24** | **Reduced-Order ESO** | `ReducedOrderESO` | 2nd-Order Velocity ESO | $\hat{d}$ |
| **25** | **Barrier-Lyapunov Observer** | `BarrierLyapunovObserver` | Error-Constrained ESO | $\hat{d}$ |
| **26** | **Event-Triggered ESO** | `EventTriggeredESO` | Sampled-Error ESO | $\hat{d}$ |
| **27** | **UDE Observer** | `ude_observer.m`, `UDEObserver` | Low-Pass Filter Estimator | $\hat{d}$ |
| **28** | **Backstepping Disturbance Observer** | `BacksteppingDisturbanceObserver` | Lyapunov Adaptive | $\hat{d}$ |
| **29** | **$H_\infty$ Observer** | `HInfinityObserver` | Robust $L_2$-Gain | $\hat{d}$ |
| **30** | **Harmonic Disturbance Observer** | `HarmonicDisturbanceObserver` | Internal-Model Resonant | $\hat{d}$ |
| **31** | **Recursive Least Squares (RLS-DO)** | `RecursiveLeastSquaresObserver` | Forgetting-Factor RLS | $\hat{d}$ |
| **32** | **Savitzky–Golay Observer** | `SavitzkyGolayObserver` | Polynomial Differentiator | $\hat{d}$ |
| **33** | **Complementary Filter Observer** | `ComplementaryFilterObserver` | Frequency-Domain Fusion | $\hat{d}$ |
| **34** | **$\alpha\text{–}\beta\text{–}\gamma$ Tracking Filter** | `AlphaBetaGammaObserver` | Kinematic Tracking | $\hat{d}$ |
| **35** | **Augmented EKF Disturbance Observer** | `AugmentedEKFDisturbanceObserver` | Kalman / Random-Walk | $\hat{d}$ |
| **36** | **UKF Disturbance Observer** | `UKFDisturbanceObserver` | Sigma-Point Kalman | $\hat{d}$ |
| **37** | **Cubature Kalman Observer (CKF)** | `CubatureKalmanObserver` | Spherical-Radial Kalman | $\hat{d}$ |
| **38** | **Extended Information Filter (EIF)** | `InformationFilterObserver` | Dual Information Kalman | $\hat{d}$ |
| **39** | **Particle Filter Observer (SIR-PF)** | `ParticleFilterObserver` | Sequential Monte Carlo | $\hat{d}$ |
| **40** | **Adaptive Neural Observer (RBF-ANO)** | `AdaptiveNeuralObserver` | Online RBF Neural Network | $\hat{d}$ |
| **41** | **Sinh-NLESO** | `SinhNLESO` | Nonlinear ESO | $\hat{d}$ |
| **42** | **Asinh-NLESO** | `AsinhNLESO` | Nonlinear ESO | $\hat{d}$ |
| **43** | **Erf-NLESO** | `ErfNLESO` | Nonlinear ESO | $\hat{d}$ |
| **44** | **Swish-NLESO** | `SwishNLESO` | Nonlinear ESO | $\hat{d}$ |
| **45** | **Softsign-NLESO** | `SoftsignNLESO` | Nonlinear ESO | $\hat{d}$ |
| **46** | **Deadzone ESO** | `DeadzoneESO` | Noise-Immune ESO | $\hat{d}$ |
| **47** | **5th-Order ESO** | `FifthOrderESO` | High-Order ESO | $\hat{d}, \dot{\hat{d}}, \ddot{\hat{d}}$ |
| **48** | **Discrete ESO** | `DiscreteESO` | Discrete Pole-Placed | $\hat{d}$ |
| **49** | **Decoupled ESO** | `DecoupledESO` | Two-Loop ESO | $\hat{d}$ |
| **50** | **Saturated ESO** | `SaturatedESO` | Anti-Windup ESO | $\hat{d}$ |
| **51** | **Exponential-Decay ESO** | `ExponentialDecayESO` | Time-Varying ESO | $\hat{d}$ |
| **52** | **Dual-Rate ESO** | `DualRateESO` | Multi-Rate ESO | $\hat{d}$ |
| **53** | **Chattering-Free SMO** | `ChatteringFreeSMO` | Dynamic Boundary SMO | $\hat{d}$ |
| **54** | **Fast Terminal SMO** | `FastTerminalSMO` | Finite-Time SMO | $\hat{d}$ |
| **55** | **Adaptive-Gain SMO** | `AdaptiveGainSMO` | Self-Tuning SMO | $\hat{d}$ |
| **56** | **Equivalent-Control SMO** | `EquivalentControlSMO` | LPF Equivalent SMO | $\hat{d}$ |
| **57** | **Twisting SMO** | `TwistingSMO` | 2nd-Order SMO | $\hat{d}$ |
| **58** | **Suboptimal SMO** | `SuboptimalSMO` | Bartolini 2nd-Order | $\hat{d}$ |
| **59** | **Chebyshev NN-DO** | `ChebyshevNNDO` | Orthogonal Basis NN | $\hat{d}$ |
| **60** | **Fourier NN-DO** | `FourierNNDO` | Harmonic Basis NN | $\hat{d}$ |
| **61** | **Legendre NN-DO** | `LegendreNNDO` | Orthogonal Basis NN | $\hat{d}$ |
| **62** | **ELM Disturbance Observer** | `ELMDisturbanceObserver` | Extreme Learning Machine | $\hat{d}$ |
| **63** | **Wavelet NN-DO** | `WaveletNNDO` | Mexican-Hat Wavelet NN | $\hat{d}$ |
| **64** | **MRAC Disturbance Observer** | `MRACDisturbanceObserver` | Model-Reference Adaptive | $\hat{d}$ |
| **65** | **Iterated EKF (IEKF)** | `IteratedEKFObserver` | Iterated Kalman | $\hat{d}$ |
| **66** | **Square-Root Kalman (SRKF)** | `SquareRootKalmanObserver` | Joseph-Form Kalman | $\hat{d}$ |
| **67** | **Ensemble Kalman (EnKF)** | `EnsembleKalmanObserver` | Monte Carlo Kalman | $\hat{d}$ |
| **68** | **Fading-Memory Kalman** | `FadingMemoryKalmanObserver` | Exponentially Weighted | $\hat{d}$ |
| **69** | **Adaptive-Q Kalman** | `AdaptiveQKalmanObserver` | Innovation-Adaptive | $\hat{d}$ |
| **70** | **Huber Robust Kalman** | `HuberRobustKalmanObserver` | M-Estimator Outlier-Robust | $\hat{d}$ |
| **71** | **Butterworth Differentiator DO** | `ButterworthDiffObserver` | 2nd-Order LPF Diff | $\hat{d}$ |
| **72** | **Lead-Lag Disturbance Observer** | `LeadLagDisturbanceObserver` | Frequency Compensator | $\hat{d}$ |
| **73** | **Notch-Filtered DO** | `NotchFilteredDO` | Band-Stop Filtered | $\hat{d}$ |
| **74** | **FIR Moving-Avg Observer** | `FIRMovingAvgObserver` | Finite-Window Diff | $\hat{d}$ |
| **75** | **Exponential Moving-Avg DO** | `ExponentialMovingAvgObserver` | Cascaded EMA | $\hat{d}$ |
| **76** | **Simpson Integral Observer** | `SimpsonIntegralObserver` | Integral-Form DO | $\hat{d}$ |
| **77** | **Passivity-Based Observer** | `PassivityBasedObserver` | Port-Hamiltonian | $\hat{d}$ |
| **78** | **Contraction-Theory Observer** | `ContractionTheoryObserver` | Contraction Metric | $\hat{d}$ |
| **79** | **ISS Nonlinear Observer** | `ISSObserver` | Input-to-State Stable | $\hat{d}$ |
| **80** | **Gain-Scheduled NDO** | `GainScheduledNDO` | Error-Scheduled NDO | $\hat{d}$ |

---

## 5. Run & Test Commands

```bash
pip install -r requirements.txt
python scripts/compare_observers.py
python -m unittest discover -s tests -v
```

```matlab
% MATLAB unified 80-observer bank & multi-family benchmark
run('matlab/compare_observers.m')
run('matlab/run_all_80_observers.m')

% Or call any of the 80 observers directly:
[state, d_hat] = uav_observer_bank('TanhNLESO', struct(), pos, u_nom, dt);
```

## License
MIT License — **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam)).
