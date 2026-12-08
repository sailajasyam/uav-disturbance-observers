%% Benchmark Representative UAV Observers across All 8 Families in MATLAB
clear; clc; close all;

obs_list = {
    'LinearESO',
    'TanhNLESO',
    'FixedTimeESO',
    'GPIOObserver',
    'SuperTwistingObserver',
    'NonlinearDisturbanceObserver',
    'UDEObserver',
    'AugmentedEKFDisturbanceObserver',
    'PassivityBasedObserver'
};

dt = 0.002;
t  = 0:dt:5.0;
N  = numel(t);

figure('Name', 'MATLAB 80-Observer Bank Benchmark', 'Color', 'w');
hold on; grid on;

d_true_h = 0.8*sin(1.5*t) + 0.6*(t >= 2.0);
plot(t, d_true_h, 'k--', 'LineWidth', 1.8, 'DisplayName', 'True Disturbance');

for m = 1:numel(obs_list)
    name = obs_list{m};
    st = struct();
    pos = 0; vel = 0;
    d_est_h = zeros(1, N);

    use_vel = any(strcmp(name, {'SuperTwistingObserver','NonlinearDisturbanceObserver','UDEObserver','PassivityBasedObserver'}));

    for k = 1:N
        u_nom = -1.5*pos - 1.0*vel;
        meas  = use_vel * vel + (~use_vel) * pos;
        [st, d_hat] = uav_observer_bank(name, st, meas, u_nom, dt);
        d_est_h(k) = d_hat;

        vel = vel + dt*(u_nom + d_true_h(k));
        pos = pos + dt*vel;
    end
    plot(t, d_est_h, 'LineWidth', 1.2, 'DisplayName', name);
end

xlabel('Time (s)'); ylabel('Disturbance (m/s^2)');
title('MATLAB Unified Observer Bank Benchmark');
legend('Location', 'best');
