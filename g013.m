clc
clear
format short
syms x1 x2
f = x1 - x2 + 2*x1^2 + 2*x1*x2 + x2^2;
fx = inline(f);
fobj = @(x) fx(x(1), x(2));
grad = gradient(f);
G = inline(grad);
gradx = @(x) G(x(1), x(2));
H1 = hessian(f);
Hx = inline(H1);
x = [1; 1];
maxiter = 4;
tol = 1e-3;
iter = 0;
while norm(gradx(x)) > tol && iter < maxiter
    S = -gradx(x);
    H = Hx(x);
    lambda = (S' * S) / (S' * H * S);
    x = x + lambda * S;
    iter = iter + 1;
end
fprintf('Optimal Solution X = [%f, %f]\n', x(1), x(2))
fprintf('Optimal Value f(x) = %f\n', fobj(x))