function x_hat_dot = high_gain_observer(x_hat, y, u_nom, eps, alpha1, alpha2)
% HIGH_GAIN_OBSERVER 2nd-order epsilon-scaled High-Gain Observer.
    if nargin < 4, eps = 0.05; end
    if nargin < 5, alpha1 = 2.0; end
    if nargin < 6, alpha2 = 1.0; end
    e = y - x_hat(1);
    x_hat_dot = [
        x_hat(2) + (alpha1 / eps) * e;
        u_nom + (alpha2 / eps^2) * e
    ];
end
