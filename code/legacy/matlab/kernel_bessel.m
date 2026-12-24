function k = kernel_bessel(lam0, x, y)
%KERNEL_BESSEL  常系数 lam(x)=lam0 时反步增益核的闭式解。
%
%       k(x,y) = -lam0*y * I1(s)/s ,   s = sqrt(lam0*(x^2-y^2))
%
%   x -> y 时 s -> 0, 用极限 I1(s)/s -> 1/2, 与边界条件
%   k(x,x) = -lam0*x/2 = -1/2 int_0^x lam0 一致。
%
%   输入 x, y 支持任意同尺寸数组 (要求 y <= x)。y > x 处返回 NaN。

s = sqrt(lam0 * max(x.^2 - y.^2, 0));
k = -lam0 .* y .* besseli(1, s) ./ s;      % 0/0 处先得 NaN
k(s == 0) = -lam0 .* y(s == 0) / 2;        % 极限 I1(s)/s -> 1/2
k(y > x)  = NaN;

end
