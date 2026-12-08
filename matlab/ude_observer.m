function [state_dot, d_hat] = ude_observer(state, vel, u_nom, tau)
% UDE_OBSERVER Uncertainty and Disturbance Estimator (tau*s + 1 filter).
    if nargin < 4, tau = 0.05; end
    v_filt = state(1);
    u_filt = state(2);
    state_dot = [(vel - v_filt)/tau; (u_nom - u_filt)/tau];
    d_hat = (vel - v_filt)/tau - u_filt;
end
