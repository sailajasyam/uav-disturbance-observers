%% Compare NDO, Super-Twisting Observer, and High-Gain Observer in MATLAB
clear; clc; close all;

dt = 0.002;
t  = 0:dt:6.0;
N  = numel(t);

pos = 0; vel = 0;
z_ndo = 0;
z_sto = [0; 0];

d_true_h = zeros(1, N);
d_ndo_h  = zeros(1, N);
d_sto_h  = zeros(1, N);

for k = 1:N
    tk = t(k);
    d_true = 0.8 * sin(1.5 * tk) + 0.6 * (tk >= 2.0);
    u_nom  = -1.5 * pos - 1.0 * vel;

    [dz_ndo, d_ndo] = nonlinear_disturbance_observer(z_ndo, vel, u_nom, 12.0);
    [dz_sto, d_sto] = super_twisting_observer(z_sto, vel, u_nom, 10.0, 35.0);

    z_ndo = z_ndo + dt * dz_ndo;
    z_sto = z_sto + dt * dz_sto;

    d_true_h(k) = d_true;
    d_ndo_h(k)  = d_ndo;
    d_sto_h(k)  = d_sto;

    vel = vel + dt * (u_nom + d_true);
    pos = pos + dt * vel;
end

figure('Name', 'MATLAB Observer Comparison', 'Color', 'w');
plot(t, d_true_h, 'k--', 'LineWidth', 1.6, 'DisplayName', 'True Disturbance'); hold on; grid on;
plot(t, d_ndo_h,  'b-',  'LineWidth', 1.4, 'DisplayName', 'NDO');
plot(t, d_sto_h,  'r-',  'LineWidth', 1.4, 'DisplayName', 'Super-Twisting (STO)');
xlabel('Time (s)'); ylabel('Disturbance (m/s^2)');
title('Disturbance Estimation: NDO vs Super-Twisting Observer');
legend('Location', 'best');
