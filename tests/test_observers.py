"""Unit tests for all 6 UAV state and disturbance observers."""

import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from uav_observers import (
    AdaptiveBandwidthESO,
    AdaptiveNeuralObserver,
    AlphaBetaGammaObserver,
    ArctanNLESO,
    AugmentedEKFDisturbanceObserver,
    BacksteppingDisturbanceObserver,
    BarrierLyapunovObserver,
    CascadeESO,
    ComplementaryFilterObserver,
    CubatureKalmanObserver,
    DeadbeatObserver,
    EventTriggeredESO,
    FalNLESO,
    FiniteTimeESO,
    FixedTimeESO,
    FuzzyGainScheduledObserver,
    GPIOObserver,
    HarmonicDisturbanceObserver,
    HighGainObserver,
    HigherOrderSlidingModeObserver,
    HInfinityObserver,
    InformationFilterObserver,
    IntegralSlidingModeObserver,
    KalmanStateObserver,
    LinearESO,
    LuenbergerObserver,
    NonlinearDisturbanceObserver,
    ParticleFilterObserver,
    PiecewiseLinearESO,
    PrescribedTimeESO,
    RecursiveLeastSquaresObserver,
    ReducedOrderESO,
    SavitzkyGolayObserver,
    SecondOrderSlidingModeObserver,
    SigmoidNLESO,
    SuperTwistingObserver,
    TanhNLESO,
    TerminalSlidingModeObserver,
    UDEObserver,
    UKFDisturbanceObserver,
    AdaptiveGainSMO,
    AdaptiveQKalmanObserver,
    AsinhNLESO,
    ButterworthDiffObserver,
    ChatteringFreeSMO,
    ChebyshevNNDO,
    ContractionTheoryObserver,
    DeadzoneESO,
    DecoupledESO,
    DiscreteESO,
    DualRateESO,
    ELMDisturbanceObserver,
    EnsembleKalmanObserver,
    EquivalentControlSMO,
    ErfNLESO,
    ExponentialDecayESO,
    ExponentialMovingAvgObserver,
    FadingMemoryKalmanObserver,
    FastTerminalSMO,
    FifthOrderESO,
    FIRMovingAvgObserver,
    FourierNNDO,
    GainScheduledNDO,
    HuberRobustKalmanObserver,
    ISSObserver,
    IteratedEKFObserver,
    LeadLagDisturbanceObserver,
    LegendreNNDO,
    MRACDisturbanceObserver,
    NotchFilteredDO,
    PassivityBasedObserver,
    SaturatedESO,
    SimpsonIntegralObserver,
    SinhNLESO,
    SoftsignNLESO,
    SquareRootKalmanObserver,
    SuboptimalSMO,
    SwishNLESO,
    TwistingSMO,
    WaveletNNDO,
)


class TestObservers(unittest.TestCase):
    def test_disturbance_observers_converge(self) -> None:
        dt = 0.002
        pos, vel = 0.0, 0.0
        d_true = 1.2

        vel_obs = [
            NonlinearDisturbanceObserver(gain=12.0),
            SuperTwistingObserver(k1=10.0, k2=35.0),
            UDEObserver(tau=0.05),
            AdaptiveNeuralObserver(num_centers=7, gamma_w=35.0, sigma_w=0.01),
            IntegralSlidingModeObserver(),
            TerminalSlidingModeObserver(),
            BacksteppingDisturbanceObserver(),
            HInfinityObserver(),
            SavitzkyGolayObserver(),
            ComplementaryFilterObserver(),
            RecursiveLeastSquaresObserver(),
            HarmonicDisturbanceObserver(),
            ReducedOrderESO(),
            SecondOrderSlidingModeObserver(),
            ChatteringFreeSMO(),
            FastTerminalSMO(),
            AdaptiveGainSMO(),
            EquivalentControlSMO(),
            TwistingSMO(),
            SuboptimalSMO(),
            ChebyshevNNDO(),
            FourierNNDO(),
            LegendreNNDO(),
            ELMDisturbanceObserver(),
            WaveletNNDO(),
            MRACDisturbanceObserver(),
            ButterworthDiffObserver(),
            LeadLagDisturbanceObserver(),
            NotchFilteredDO(),
            FIRMovingAvgObserver(),
            ExponentialMovingAvgObserver(),
            SimpsonIntegralObserver(),
            PassivityBasedObserver(),
            ContractionTheoryObserver(),
            ISSObserver(),
            GainScheduledNDO(),
        ]
        pos_obs = [
            LinearESO(omega_o=15.0),
            FalNLESO(omega_o=15.0),
            TanhNLESO(omega_o=15.0),
            FiniteTimeESO(),
            FixedTimeESO(),
            GPIOObserver(omega_o=14.0),
            AugmentedEKFDisturbanceObserver(),
            UKFDisturbanceObserver(),
            FuzzyGainScheduledObserver(),
            CascadeESO(),
            AlphaBetaGammaObserver(),
            CubatureKalmanObserver(),
            InformationFilterObserver(),
            ParticleFilterObserver(),
            SigmoidNLESO(),
            ArctanNLESO(),
            PiecewiseLinearESO(),
            AdaptiveBandwidthESO(),
            HigherOrderSlidingModeObserver(),
            PrescribedTimeESO(),
            BarrierLyapunovObserver(),
            EventTriggeredESO(),
            SinhNLESO(),
            AsinhNLESO(),
            ErfNLESO(),
            SwishNLESO(),
            SoftsignNLESO(),
            DeadzoneESO(),
            FifthOrderESO(),
            DiscreteESO(),
            DecoupledESO(),
            SaturatedESO(),
            ExponentialDecayESO(),
            DualRateESO(),
            IteratedEKFObserver(),
            SquareRootKalmanObserver(),
            EnsembleKalmanObserver(),
            FadingMemoryKalmanObserver(),
            AdaptiveQKalmanObserver(),
            HuberRobustKalmanObserver(),
        ]

        ests = [0.0] * (len(vel_obs) + len(pos_obs))
        for _ in range(1500):  # 3 seconds
            u_nom = -pos - vel
            for i, o in enumerate(vel_obs):
                ests[i] = o.step(vel, u_nom, dt)
            for j, o in enumerate(pos_obs):
                ests[len(vel_obs) + j] = o.step(pos, u_nom, dt)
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
        kf = KalmanStateObserver(dt=dt)
        db = DeadbeatObserver()

        pos, vel = 1.0, -0.5
        for _ in range(1000):
            u = -pos - vel
            luen.step(np.array([pos]), np.array([u]), dt)
            hgo.step(pos, u, dt)
            kf.step(pos, u, dt)
            db.step(pos, u, dt)
            vel += dt * u
            pos += dt * vel

        self.assertLess(np.linalg.norm(luen.x_hat - np.array([pos, vel])), 0.05)
        self.assertLess(np.linalg.norm(hgo.x_hat - np.array([pos, vel])), 0.05)
        self.assertLess(np.linalg.norm(kf.x_hat - np.array([pos, vel])), 0.05)
        self.assertLess(np.linalg.norm(db.x_hat - np.array([pos, vel])), 0.05)


if __name__ == "__main__":
    unittest.main()
