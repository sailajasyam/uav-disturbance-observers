# UAV Disturbance & State Observers Suite

A unified **MATLAB & Python** benchmark suite implementing **6 classic and advanced state/disturbance observers** for UAV flight control under time-varying wind gusts and model uncertainties.

---

## 1. Observer Comparison & I/O Specification

| # | Observer Type | MATLAB / Python | Key Law / Mechanism | Inputs (`in`) | Outputs (`out`) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Luenberger Observer** | `matlab/luenberger_observer.m`, `LuenbergerObserver` | Pole-placed linear error injection $L(y - C\hat{x})$ | $\hat{x}, y, u, A, B, C, L$ | $\dot{\hat{x}}$ |
| **2** | **High-Gain Observer (HGO)** | `matlab/high_gain_observer.m`, `HighGainObserver` | Singularly perturbed $\frac{\alpha_i}{\varepsilon^i}(y - \hat{x}_1)$ | $\hat{x}, y, u, \varepsilon$ | $\dot{\hat{x}}$ |
| **3** | **Nonlinear Disturbance Observer (NDO)** | `matlab/nonlinear_disturbance_observer.m`, `NonlinearDisturbanceObserver` | Auxiliary state $z + p(x)$ exponential convergence | $z, x, u, L_{\text{ndo}}$ | $\dot{z}, \hat{d}$ |
| **4** | **Super-Twisting Observer (STO)** | `matlab/super_twisting_observer.m`, `SuperTwistingObserver` | Levant 2nd-order sliding mode $\lvert e\rvert^{1/2}\text{sign}(e)$ | $\hat{x}, y, u$ | $\dot{\hat{x}}, \hat{d}$ |
| **5** | **LESO & Tanh-NLESO** | `uav_observers/observers.py` | 3rd-order extended state + smooth $\tanh(\gamma e)$ | $\hat{z}, y, u, \omega_o$ | $\hat{d}$ |
| **6** | **Fixed-Time ESO (FTESO)** | `matlab/fteso_observer.m`, `FixedTimeESO` | Bi-power ($\alpha<1, \beta>1$) fixed-time injection | $\hat{z}, y, u, k_{1..3}$ | $\hat{d}$ |

---

## 2. Run & Test Commands

```bash
# Python benchmark & unit tests
pip install -r requirements.txt
python scripts/compare_observers.py
python -m unittest discover -s tests -v
```

```matlab
% MATLAB benchmark
run('matlab/compare_observers.m')
```

## License
MIT License — **Sailaja Kolluru** ([@sailajasyam](https://github.com/sailajasyam)).
