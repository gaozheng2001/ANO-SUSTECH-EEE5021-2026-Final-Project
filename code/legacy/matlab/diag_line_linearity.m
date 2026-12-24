%% diag_line_linearity.m — log||u(t)|| 到底是不是直线？线性冻结 vs 自适应闭环
%   线性定常闭环（γ=0，核冻结）⇒ 渐近必然是指数衰减 ⇒ 半对数图上是直线，斜率 = 主特征值。
%   自适应闭环（γ>0）⇒ λ̂(x,t) 变 ⇒ 核变 ⇒ 算子时变，理论上会出现弯折/分段斜率。
%   本脚本量化“偏离直线的程度”：在若干时间窗内拟合 log||u||，报斜率与 R² 的偏离。
clear; close all; clc;
N = 100; a0 = 20; b = 8; lh0 = 20;
k  = 2;                                  % 取 k=2（收敛最快、S/N 最好）
lamf = @(x) a0 + b*sin(2*pi*k*x);

fprintf('==== λ(x)=%g+%gsin(2π·%g·x)，λ̂0=%g 常数，T=2.0 s ====\n', a0, b, k, lh0);
fprintf('%6s %10s %10s %10s %10s %10s\n','γ','slope[.1,.5]','slope[.5,1]','slope[1,2]','R²[.1,2]','drift');
fprintf('%s\n', repmat('-',1,70));
for g = [0 0.1 1 10]
    p = struct('N',N,'T',2.0,'dt',1e-3,'lam',lamf,'u0',@(x) sin(pi*x),'gamma',g, ...
               'lamhat0',lh0,'Lproj',60,'compatU',true,'recordEvery',0,'updateEvery',1);
    o = sim_closedloop(p);
    t = o.t; y = log(o.nu);
    w = @(a,bq) (t>=a & t<=bq);
    s1 = polyfit(t(w(0.1,0.5)), y(w(0.1,0.5)), 1);
    s2 = polyfit(t(w(0.5,1.0)), y(w(0.5,1.0)), 1);
    s3 = polyfit(t(w(1.0,2.0)), y(w(1.0,2.0)), 1);
    % 全段线性拟合的 R²
    sel = w(0.1,2.0); pp = polyfit(t(sel), y(sel), 1);
    yhat = polyval(pp, t(sel)); ss = sum((y(sel)-mean(y(sel))).^2);
    R2 = 1 - sum((y(sel)-yhat).^2)/ss;
    fprintf('%6g %10.3f %10.3f %10.3f %10.5f %10.3f\n', g, s1(1), s2(1), s3(1), R2, o.ldiff(end));
end
fprintf('\n（γ=0 应严格直线：三段斜率相同、R²≈1；γ>0 若出现斜率漂移/R² 下降，说明自适应使算子时变）\n');
