"""Benchmark disturbance estimation across NDO, Super-Twisting, TanhNLESO, and FTESO."""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_observers import (
    FixedTimeESO,
    NonlinearDisturbanceObserver,
    SuperTwistingObserver,
    TanhNLESO,
)


def main() -> None:
    dt = 0.002
    t = np.arange(0.0, 6.0, dt)
    pos, vel = 0.0, 0.0

    ndo = NonlinearDisturbanceObserver(gain=12.0)
    sto = SuperTwistingObserver(k1=10.0, k2=35.0)
    nleso = TanhNLESO(omega_o=15.0)
    fteso = FixedTimeESO()

    d_true_hist = np.zeros(len(t))
    d_ndo, d_sto, d_nleso, d_fteso = [np.zeros(len(t)) for _ in range(4)]

    for k, tk in enumerate(t):
        d_true = 0.8 * np.sin(1.5 * tk) + (0.6 if tk >= 2.0 else 0.0)
        u_nom = -1.5 * pos - 1.0 * vel

        d_true_hist[k] = d_true
        d_ndo[k] = ndo.step(vel, u_nom, dt)
        d_sto[k] = sto.step(vel, u_nom, dt)
        d_nleso[k] = nleso.step(pos, u_nom, dt)
        d_fteso[k] = fteso.step(pos, u_nom, dt)

        vel += dt * (u_nom + d_true)
        pos += dt * vel

    plt.figure(figsize=(8, 4.5))
    plt.plot(t, d_true_hist, "k--", linewidth=1.8, label="True Disturbance")
    plt.plot(t, d_ndo, label="NDO")
    plt.plot(t, d_sto, label="Super-Twisting (STO)")
    plt.plot(t, d_nleso, label="Tanh-NLESO")
    plt.plot(t, d_fteso, label="Fixed-Time ESO")
    plt.xlabel("Time (s)")
    plt.ylabel("Disturbance (m/s^2)")
    plt.title("UAV Disturbance Observer Comparison")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
