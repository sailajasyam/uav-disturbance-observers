# UAV Disturbance & State Observers Suite (12 Observers)

A unified **MATLAB & Python** benchmark suite implementing **12 classic, nonlinear, finite/fixed-time, filter-based, and neural-adaptive state/disturbance observers** for UAV flight control.

---

## 1. Observer Comparison & I/O Specification (1–12)

| # | Observer Type | Implementation | Key Law / Mechanism | Inputs (`in`) | Outputs (`out`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Luenberger Observer** | `LuenbergerObserver` | Pole-placed linear injection $L(y - C\hat{x})$ | $y, u, A, B, C, L$ | $\hat{x}$ |
| **2** | **High-Gain Observer (HGO)** | `high_gain_observer.m`, `HighGainObserver` | Singularly perturbed $\frac{\alpha_i}{\varepsilon^i}(y - \hat{x}_1)$ | $y, u, \varepsilon$ | $\hat{x}$ |
| **3** | **Nonlinear Disturbance Observer (NDO)** | `nonlinear_disturbance_observer.m`, `NonlinearDisturbanceObserver` | Auxiliary state $z + L v$ | $v, u_{\text{nom}}, L$ | $\hat{d}$ |
| **4** | **Super-Twisting Observer (STO)** | `super_twisting_observer.m`, `SuperTwistingObserver` | Levant 2nd-order sliding mode $\lvert e\rvert^{1/2}\text{sign}(e)$ | $v, u_{\text{nom}}, k_1, k_2$ | $\hat{d}$ |
| **5** | **Linear ESO (LESO)** | `LinearESO` | 3rd-order bandwidth-tuned ESO ($\omega_o$) | $y, u_{\text{nom}}, \omega_o$ | $\hat{d}$ |
| **6** | **Fal-NLESO** | `FalNLESO` | Han's $\text{fal}(e, \alpha, \delta)$ nonlinear ESO | $y, u_{\text{nom}}, \alpha, \delta$ | $\hat{d}$ |
| **7** | **Tanh-NLESO** | `TanhNLESO` | Smooth $\phi(e) = e + 0.5\tanh(\gamma e)$ ESO | $y, u_{\text{nom}}, \omega_o, \gamma$ | $\hat{d}$ |
| **8** | **Finite-Time ESO** | `FiniteTimeESO` | Homogeneous $\alpha < 1$ finite-time ESO | $y, u_{\text{nom}}, k_{1..3}$ | $\hat{d}$ |
| **9** | **Fixed-Time ESO (FTESO)** | `FixedTimeESO` | Bi-power ($\alpha<1, \beta>1$) fixed-time ESO | $y, u_{\text{nom}}, k_{1..3}$ | $\hat{d}$ |
| **10** | **GPIO Observer** | `gpio_observer.m`, `GPIOObserver` | 4th-order observer estimating $d$ and $\dot{d}$ | $y, u_{\text{nom}}, \omega_o$ | $\hat{d}, \dot{\hat{d}}$ |
| **11** | **UDE Observer** | `ude_observer.m`, `UDEObserver` | Low-pass filter $G_f(s)=\frac{1}{\tau s + 1}$ estimator | $v, u_{\text{nom}}, \tau$ | $\hat{d}$ |
| **12** | **Adaptive Neural Observer (RBF-ANO)** | `AdaptiveNeuralObserver` | Online RBFNN weights $\dot{W} = \Gamma e \Phi(v) - \sigma W$ | $v, u_{\text{nom}}, \Gamma, \sigma$ | $\hat{d}$ |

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
