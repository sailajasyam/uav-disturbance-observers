# UAV Disturbance & State Observers Suite (40 Observers)

A unified **MATLAB & Python** benchmark suite implementing **40 state and disturbance observers** across linear, stochastic, Kalman/Bayesian, sliding-mode, extended-state, finite/fixed/prescribed-time, frequency-domain, fuzzy, and neural-adaptive architectures for UAV flight control.

---

## 1. Complete Observer Matrix (1–40)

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

---

## 2. Run & Test Commands

```bash
pip install -r requirements.txt
python scripts/compare_observers.py
python -m unittest discover -s tests -v
```

```matlab
run('matlab/compare_observers.m')
```

## License
MIT License — **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam)).
