function [z_dot, d_hat] = gpio_observer(z, y, u_nom, omega_o)
% GPIO_OBSERVER 4th-order Generalized Proportional Integral Observer (d, d_dot).
    if nargin < 4, omega_o = 14.0; end
    l1 = 4*omega_o; l2 = 6*omega_o^2; l3 = 4*omega_o^3; l4 = omega_o^4;
    e = y - z(1);
    z_dot = [z(2)+l1*e; z(3)+u_nom+l2*e; z(4)+l3*e; l4*e];
    d_hat = z(3);
end
