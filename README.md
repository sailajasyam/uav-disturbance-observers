# UAV Disturbance & State Observers Suite (80 Observers)

A unified **MATLAB & Python** benchmark suite implementing **80 state and disturbance observers** across linear, stochastic, Kalman/Bayesian, sliding-mode, extended-state, finite/fixed/prescribed-time, neural/orthogonal-basis, frequency-domain, fuzzy, passivity, and contraction-theory architectures for UAV flight control.

---

## 1. Observer Families Summary (1–80)

| Family | Count | Included Observers |
| :--- | :---: | :--- |
| **Linear & Classic State** | 4 | `LuenbergerObserver`, `HighGainObserver`, `KalmanStateObserver`, `DeadbeatObserver` |
| **Nonlinear & Smooth ESOs** | 12 | `LinearESO`, `FalNLESO`, `TanhNLESO`, `SigmoidNLESO`, `ArctanNLESO`, `PiecewiseLinearESO`, `SinhNLESO`, `AsinhNLESO`, `ErfNLESO`, `SwishNLESO`, `SoftsignNLESO`, `DeadzoneESO` |
| **High-Order, Finite/Fixed/Multi-Rate ESOs** | 14 | `FiniteTimeESO`, `FixedTimeESO`, `PrescribedTimeESO`, `GPIOObserver`, `CascadeESO`, `FuzzyGainScheduledObserver`, `AdaptiveBandwidthESO`, `ReducedOrderESO`, `BarrierLyapunovObserver`, `EventTriggeredESO`, `FifthOrderESO`, `DiscreteESO`, `DecoupledESO`, `SaturatedESO`, `ExponentialDecayESO`, `DualRateESO` |
| **Sliding Mode & Robust** | 12 | `SuperTwistingObserver`, `IntegralSlidingModeObserver`, `TerminalSlidingModeObserver`, `SecondOrderSlidingModeObserver`, `HigherOrderSlidingModeObserver`, `ChatteringFreeSMO`, `FastTerminalSMO`, `AdaptiveGainSMO`, `EquivalentControlSMO`, `TwistingSMO`, `SuboptimalSMO`, `HInfinityObserver` |
| **Kalman, Bayesian & Tracking Filters** | 12 | `AugmentedEKFDisturbanceObserver`, `UKFDisturbanceObserver`, `CubatureKalmanObserver`, `InformationFilterObserver`, `ParticleFilterObserver`, `IteratedEKFObserver`, `SquareRootKalmanObserver`, `EnsembleKalmanObserver`, `FadingMemoryKalmanObserver`, `AdaptiveQKalmanObserver`, `HuberRobustKalmanObserver`, `AlphaBetaGammaObserver` |
| **Adaptive, Neural & Orthogonal Basis** | 8 | `AdaptiveNeuralObserver` (RBF), `ChebyshevNNDO`, `FourierNNDO`, `LegendreNNDO`, `ELMDisturbanceObserver`, `WaveletNNDO`, `MRACDisturbanceObserver`, `BacksteppingDisturbanceObserver` |
| **Frequency, Polynomial & Model-Free** | 10 | `UDEObserver`, `HarmonicDisturbanceObserver`, `RecursiveLeastSquaresObserver`, `SavitzkyGolayObserver`, `ComplementaryFilterObserver`, `ButterworthDiffObserver`, `LeadLagDisturbanceObserver`, `NotchFilteredDO`, `FIRMovingAvgObserver`, `ExponentialMovingAvgObserver`, `SimpsonIntegralObserver` |
| **Lyapunov, Passivity & Contraction** | 5 | `NonlinearDisturbanceObserver`, `GainScheduledNDO`, `PassivityBasedObserver`, `ContractionTheoryObserver`, `ISSObserver` |

---

## 2. Complete Observer Matrix (1–40 Core)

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

## 3. Extended Observer Matrix (41–80)

| # | Observer Type | Class | Category | Outputs (`out`) |
| :-: | :--- | :--- | :--- | :--- |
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
