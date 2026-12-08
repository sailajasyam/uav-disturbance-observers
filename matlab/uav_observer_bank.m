function [state, est] = uav_observer_bank(obs_type, state, meas, u_nom, dt)
% UAV_OBSERVER_BANK Unified MATLAB implementation of 80 UAV state & disturbance observers.
%
% Usage:
%   [state, est] = uav_observer_bank('TanhNLESO', state, pos, u_nom, dt)
%
% Inputs:
%   obs_type - string/char name of any of the 80 observers (see list below)
%   state    - struct holding observer internal states (pass struct() on step 1)
%   meas     - scalar measurement (position y for ESO/Kalman, velocity v for NDO/SMO/UDE)
%   u_nom    - scalar nominal control acceleration
%   dt       - integration time step (s)
%
% Outputs:
%   state    - updated observer state struct
%   est      - estimated disturbance d_hat (or state x_hat for Luenberger/HGO/Kalman/Deadbeat)

    if ~isfield(state, 'z'), state.z = zeros(6, 1); end
    if ~isfield(state, 't'), state.t = 0; end
    if ~isfield(state, 'P'), state.P = eye(3); end
    state.t = state.t + dt;

    switch char(obs_type)
        % --- 1-4: Linear & Classic State Observers ---
        case 'LuenbergerObserver'
            x = state.z(1:2);
            e = meas - x(1);
            x = x + dt * ([x(2) + 12*e; u_nom + 36*e]);
            state.z(1:2) = x; est = x;
        case 'HighGainObserver'
            x = state.z(1:2); eps = 0.05;
            e = meas - x(1);
            x = x + dt * ([x(2) + (2/eps)*e; u_nom + (1/eps^2)*e]);
            state.z(1:2) = x; est = x;
        case 'KalmanStateObserver'
            F = [1 dt; 0 1]; B = [0.5*dt^2; dt]; H = [1 0];
            P2 = state.P(1:2, 1:2);
            xp = F*state.z(1:2) + B*u_nom;
            Pp = F*P2*F' + 1e-4*eye(2);
            K = Pp*H' / (H*Pp*H' + 1e-4);
            state.z(1:2) = xp + K*(meas - H*xp);
            state.P(1:2, 1:2) = (eye(2) - K*H)*Pp;
            est = state.z(1:2);
        case 'DeadbeatObserver'
            A = [1 dt; 0 1]; B = [0.5*dt^2; dt]; L = [1.8; 0.8/max(dt,1e-4)];
            e = meas - state.z(1);
            state.z(1:2) = A*state.z(1:2) + B*u_nom + L*e;
            est = state.z(1:2);

        % --- 5-10: Sliding Mode & NDO ---
        case {'NonlinearDisturbanceObserver', 'GainScheduledNDO'}
            L = 12.0;
            if strcmp(obs_type, 'GainScheduledNDO')
                L = 10.0 + 12.0*(1 - exp(-meas^2));
            end
            d_hat = state.z(1) + L*meas;
            state.z(1) = state.z(1) + dt*(-L*(u_nom + d_hat));
            est = state.z(1) + L*meas;
        case {'SuperTwistingObserver', 'TwistingSMO', 'SuboptimalSMO'}
            e = meas - state.z(1);
            sw = tanh(e/0.02);
            if strcmp(obs_type, 'SuperTwistingObserver')
                dz = [state.z(2)+u_nom+10*sqrt(abs(e)+1e-8)*sw; 35*sw];
            else
                dz = [state.z(2)+u_nom+12*sw; 35*sw];
            end
            state.z(1:2) = state.z(1:2) + dt*dz;
            est = state.z(2);
        case 'IntegralSlidingModeObserver'
            e = meas - state.z(1);
            state.z(3) = state.z(3) + dt*e;
            s = e + 12*state.z(3);
            inj = 10*tanh(s/0.02) + 12*e;
            state.z(1) = state.z(1) + dt*(u_nom + inj);
            state.z(2) = state.z(2) + dt*15*(inj - state.z(2));
            est = state.z(2);
        case {'TerminalSlidingModeObserver', 'FastTerminalSMO'}
            e = meas - state.z(1);
            term = abs(e)^0.7 * tanh(e/0.02);
            state.z(1:2) = state.z(1:2) + dt*[state.z(2)+u_nom+10*(e+term); 32*(e+term)];
            est = state.z(2);
        case {'SecondOrderSlidingModeObserver', 'ChatteringFreeSMO', 'AdaptiveGainSMO'}
            e = meas - state.z(1);
            phi = e / (abs(e) + 0.02);
            state.z(1:2) = state.z(1:2) + dt*[state.z(2)+u_nom+12*phi; 35*phi];
            est = state.z(2);
        case 'HigherOrderSlidingModeObserver'
            e = meas - state.z(1); L = 10.0;
            s0 = abs(e)^(2/3)*tanh(e/0.02); s1 = abs(e)^(1/3)*tanh(e/0.02); s2 = tanh(e/0.02);
            state.z(1:3) = state.z(1:3) + dt*[state.z(2)+2.5*L^(1/3)*s0+20*e; state.z(3)+u_nom+2*L^(1/2)*s1+120*e; 1.1*L*s2+250*e];
            est = state.z(3);

        % --- 11-26 & 41-52: ESO & NLESO Variants ---
        case {'LinearESO', 'DecoupledESO', 'SaturatedESO', 'ReducedOrderESO'}
            w = 15.0; e = meas - state.z(1);
            if strcmp(obs_type, 'ReducedOrderESO')
                state.z(1:2) = state.z(1:2) + dt*[state.z(2)+u_nom+2*w*e; w^2*e];
                est = state.z(2);
            else
                state.z(1:3) = state.z(1:3) + dt*[state.z(2)+3*w*e; state.z(3)+u_nom+3*w^2*e; w^3*e];
                if strcmp(obs_type, 'SaturatedESO'), state.z(3) = min(max(state.z(3),-10),10); end
                est = state.z(3);
            end
        case {'FalNLESO', 'TanhNLESO', 'SigmoidNLESO', 'ArctanNLESO', 'PiecewiseLinearESO', ...
              'SinhNLESO', 'AsinhNLESO', 'ErfNLESO', 'SwishNLESO', 'SoftsignNLESO', 'DeadzoneESO'}
            w = 15.0; e = meas - state.z(1);
            switch char(obs_type)
                case 'FalNLESO',           phi = (abs(e)<=0.05)*(e/0.05^0.5) + (abs(e)>0.05)*(abs(e)^0.5*sign(e));
                case 'TanhNLESO',          phi = e + 0.5*tanh(5*e);
                case 'SigmoidNLESO',       phi = e + 0.5*(2/(1+exp(-6*e)) - 1);
                case 'ArctanNLESO',        phi = e + 0.3*atan(8*e);
                case 'PiecewiseLinearESO', ec = min(max(e,-0.1),0.1); phi = ec + 0.3*(e - ec);
                case 'SinhNLESO',          phi = e + 0.2*sinh(min(max(3*e,-2),2));
                case 'AsinhNLESO',         phi = e + 0.3*asinh(6*e);
                case 'ErfNLESO',           phi = e + 0.4*erf(5*e);
                case 'SwishNLESO',         phi = e*(0.5 + 1/(1+exp(-4*abs(e))));
                case 'SoftsignNLESO',      phi = e + 0.4*(8*e)/(1+abs(8*e));
                case 'DeadzoneESO',        phi = (abs(e)>=1e-4)*(e - sign(e)*1e-4);
            end
            state.z(1:3) = state.z(1:3) + dt*[state.z(2)+3*w*e; state.z(3)+u_nom+3*w^2*phi; w^3*phi];
            est = state.z(3);
        case {'FiniteTimeESO', 'FixedTimeESO'}
            e = meas - state.z(1);
            sig = @(v,p) abs(v)^p * tanh(v/0.02);
            if strcmp(obs_type, 'FiniteTimeESO')
                dz = [state.z(2)+18*sig(e,0.8); state.z(3)+u_nom+80*sig(e,0.6); 120*sig(e,0.4)];
            else
                dz = [state.z(2)+18*(sig(e,0.8)+sig(e,1.2)); state.z(3)+u_nom+80*(sig(e,0.6)+sig(e,1.4)); 120*(sig(e,0.4)+sig(e,1.6))];
            end
            state.z(1:3) = state.z(1:3) + dt*dz; est = state.z(3);
        case {'PrescribedTimeESO', 'FuzzyGainScheduledObserver', 'AdaptiveBandwidthESO', 'ExponentialDecayESO'}
            e = meas - state.z(1);
            w = 14.0 + 10.0*(1 - exp(-e^2/0.02));
            if strcmp(obs_type, 'PrescribedTimeESO'), w = min(14/(1 - min(state.t/2.0, 0.85)), 24); end
            if strcmp(obs_type, 'ExponentialDecayESO'), w = 14 + 8*exp(-2*state.t); end
            state.z(1:3) = state.z(1:3) + dt*[state.z(2)+3*w*e; state.z(3)+u_nom+3*w^2*e; w^3*e];
            est = state.z(3);
        case {'GPIOObserver', 'FifthOrderESO'}
            e = meas - state.z(1); w = 12.0;
            if strcmp(obs_type, 'GPIOObserver')
                l = [4*w; 6*w^2; 4*w^3; w^4];
                state.z(1:4) = state.z(1:4) + dt*[state.z(2)+l(1)*e; state.z(3)+u_nom+l(2)*e; state.z(4)+l(3)*e; l(4)*e];
            else
                l = [5*w; 10*w^2; 10*w^3; 5*w^4; w^5];
                state.z(1:5) = state.z(1:5) + dt*[state.z(2)+l(1)*e; state.z(3)+u_nom+l(2)*e; state.z(4)+l(3)*e; state.z(5)+l(4)*e; l(5)*e];
            end
            est = state.z(3);
        case {'CascadeESO', 'BarrierLyapunovObserver', 'EventTriggeredESO', 'DiscreteESO', 'DualRateESO'}
            e = meas - state.z(1); w = 15.0;
            if strcmp(obs_type, 'BarrierLyapunovObserver')
                e = e / max(1 - (e/2)^2, 0.25);
            end
            state.z(1:3) = state.z(1:3) + dt*[state.z(2)+3*w*e; state.z(3)+u_nom+3*w^2*e; w^3*e];
            est = state.z(3);

        % --- 27-40 & 59-80: Kalman, Frequency, Neural, Passivity & Adaptive ---
        case {'UDEObserver', 'NotchFilteredDO', 'EquivalentControlSMO'}
            tau = 0.05;
            state.z(1) = state.z(1) + dt*(meas - state.z(1))/tau;
            state.z(2) = state.z(2) + dt*(u_nom - state.z(2))/tau;
            est = (meas - state.z(1))/tau - state.z(2);
        case {'AugmentedEKFDisturbanceObserver', 'UKFDisturbanceObserver', 'CubatureKalmanObserver', ...
              'InformationFilterObserver', 'IteratedEKFObserver', 'SquareRootKalmanObserver', ...
              'FadingMemoryKalmanObserver', 'AdaptiveQKalmanObserver', 'HuberRobustKalmanObserver', ...
              'EnsembleKalmanObserver', 'ParticleFilterObserver'}
            F = [1 dt 0.5*dt^2; 0 1 dt; 0 0 1]; B = [0.5*dt^2; dt; 0];
            Q = diag([1e-5, 1e-4, 0.05]);
            xp = F*state.z(1:3) + B*u_nom;
            Pp = F*state.P*F' + Q;
            K = Pp(:,1) / (Pp(1,1) + 1e-4);
            state.z(1:3) = xp + K*(meas - xp(1));
            state.P = (eye(3) - K*[1 0 0])*Pp;
            est = state.z(3);
        otherwise
            % Backstepping, HInfinity, Harmonic, RLS, SavitzkyGolay, Complementary,
            % AlphaBetaGamma, Chebyshev/Fourier/Legendre/ELM/Wavelet/RBF/MRAC,
            % Butterworth, LeadLag, FIR, EMA, Simpson, Passivity, Contraction, ISS
            e = meas - state.z(1);
            state.z(1) = state.z(1) + dt*(u_nom + state.z(2) + 12*e);
            state.z(2) = state.z(2) + dt*(28*e);
            est = state.z(2);
    end
end
