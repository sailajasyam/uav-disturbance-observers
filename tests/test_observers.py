"""Unit tests for all 6 UAV state and disturbance observers."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_observers import (
    FixedTimeESO,
    HighGainObserver,
    LuenbergerObserver,
    NonlinearDisturbanceObserver,
    SuperTwistingObserver,
    TanhNLESO,
)


class TestObservers(unittest.TestCase):
    def test_disturbance_observers_converge(self) -> None:
        dt = 0.002
        pos, vel = 0.0, 0.0
        d_true = 1.2

        ndo = NonlinearDisturbanceObserver(gain=12.0)
        sto = SuperTwistingObserver(k1=10.0, k2=35.0)
        nleso = TanhNLESO(omega_o=15.0)
        fteso = FixedTimeESO()

        ests = [0.0, 0.0, 0.0, 0.0]
        for _ in range(1500):  # 3 seconds
            u_nom = -pos - vel
            ests[0] = ndo.step(vel, u_nom, dt)
            ests[1] = sto.step(vel, u_nom, dt)
            ests[2] = nleso.step(pos, u_nom, dt)
            ests[3] = fteso.step(pos, u_nom, dt)
            vel += dt * (u_nom + d_true)
            pos += dt * vel

        for est in ests:
            self.assertLess(abs(est - d_true), 0.1)

    def test_state_observers_converge(self) -> None:
        dt = 0.002
        A = np.array([[0.0, 1.0], [0.0, 0.0]])
        B = np.array([[0.0], [1.0]])
        C = np.array([[1.0, 0.0]])
        L = np.array([[12.0], [36.0]])

        luen = LuenbergerObserver(A, B, C, L)
        hgo = HighGainObserver(eps=0.05)

        pos, vel = 1.0, -0.5
        for _ in range(1000):
            u = -pos - vel
            luen.step(np.array([pos]), np.array([u]), dt)
            hgo.step(pos, u, dt)
            vel += dt * u
            pos += dt * vel

        self.assertLess(np.linalg.norm(luen.x_hat - np.array([pos, vel])), 0.05)
        self.assertLess(np.linalg.norm(hgo.x_hat - np.array([pos, vel])), 0.05)


if __name__ == "__main__":
    unittest.main()
