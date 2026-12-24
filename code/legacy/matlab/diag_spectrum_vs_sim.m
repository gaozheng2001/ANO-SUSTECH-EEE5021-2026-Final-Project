%% diag_spectrum_vs_sim.m — 核查“闭环谱”与“仿真实际衰减率”是否一致
%   疑问：k=1 时谱给出 max Re = -1.11 /s，但 Fig.1 里 ||u|| 在 2 s 内几乎不降。
%   本脚本对 k=1,2,4 各做：① 谱；② 仿真；③ 拟合 log||u|| 的斜率（分段）；④ 报告 compatU 的影响。
clear; close all; clc;
N = 100; h = 1/N; a0 = 20; b = 8; lh0 = 20;
xj = (0:N).'/N;
wq = h*ones(N+1,1); wq(1) = h/2; wq(end) = h/2;
Gl = kernel_box(lh0, N); l = (0:N).';
k1 = Gl((N+l+1) + (N-l)*(2*N+1));
den0 = 1 - wq(N+1)*k1(N+1);
cvec = (wq(2:N).*k1(2:N))/den0;

fprintf('%4s %10s %10s %10s %10s %10s\n','k','谱 maxRe','斜率[0.3,1]','斜率[1,2]','nu(2s)','nu(2s)@noCompat');
for k = [1 2 4]
    lamf = @(x) a0 + b*sin(2*pi*k*x);
    m = N-1;
    A = spdiags([ones(m,1)/h^2, (-2/h^2 + lamf(xj(2:N))), ones(m,1)/h^2], -1:1, m, m);
    A(m,:) = A(m,:) + (1/h^2)*cvec.';
    mu = max(real(eig(full(A))));
    p = struct('N',N,'T',2.0,'dt',1e-3,'lam',lamf,'u0',@(x) sin(pi*x),'gamma',0, ...
               'lamhat0',lh0,'Lproj',60,'compatU',true,'recordEvery',0,'updateEvery',1);
    o = sim_closedloop(p);
    s1 = polyfit(o.t(o.t>=0.3 & o.t<=1.0), log(o.nu(o.t>=0.3 & o.t<=1.0)), 1);
    s2 = polyfit(o.t(o.t>=1.0 & o.t<=2.0), log(o.nu(o.t>=1.0 & o.t<=2.0)), 1);
    p2 = p; p2.compatU = false; o2 = sim_closedloop(p2);
    fprintf('%4d %10.3f %10.3f %10.3f %10.3e %10.3e\n', k, mu, s1(1), s2(1), o.nu(end), o2.nu(end));
end
fprintf('\n（若“谱”与“斜率”差很远，说明谱只刻画了内部点算子、未包含边界反馈的实际耦合，需查实现）\n');
