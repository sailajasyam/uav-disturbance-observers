function [z_dot, d_hat] = super_twisting_observer(z, vel_meas, u_nom, k1, k2)
% SUPER_TWISTING_OBSERVER Levant's 2nd-order Super-Twisting Observer.
    if nargin < 4, k1 = 10.0; end
    if nargin < 5, k2 = 35.0; end
    e = vel_meas - z(1);
    z_dot = [
        z(2) + u_nom + k1 * sqrt(abs(e) + 1e-8) * tanh(e / 0.02);
        k2 * tanh(e / 0.02)
    ];
    d_hat = z(2);
end
