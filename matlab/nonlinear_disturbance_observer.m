function [z_dot, d_hat] = nonlinear_disturbance_observer(z, vel, u_nom, L_ndo)
% NONLINEAR_DISTURBANCE_OBSERVER Chen's auxiliary-variable NDO.
    p_vel = L_ndo * vel;
    d_hat = z + p_vel;
    z_dot = -L_ndo * (u_nom + d_hat);
end
