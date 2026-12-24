%% diag_mismatch_spectrum.m — 把“失配”当自变量：λ 固定，只改 λ̂0 的幅度
%
%   问题（2026-11-20）：真正决定收敛时间的到底是 λ 还是失配 λ̃ = λ - λ̂0？
%   做法：真值固定 λ = 20 + 8 sin(4πx)（k=2），令控制器先验 λ̂0 = 20 + bh·sin(4πx)，bh 从 0 扫到 12：
%       bh = 8  ⇒ λ̂0 ≡ λ（精确核，应回到 -π²≈-9.87）
%       bh = 0  ⇒ 只知道均值（我们 Fig.1 的设定）
%       bh > 8  ⇒ 过度估计（核过强）
%   输出：闭环谱 max Re μ（10 ms 级，γ=0 时严格适用）、仿真 t90、以及 t90 ≈ ln10/|μ| 的近似是否成立。
clear; close all; clc;
N = 100; h = 1/N; a0 = 20; b = 8; k = 2;
lamf = @(x) a0 + b*sin(2*pi*k*x);
xj = (0:N).'/N;
wq = h*ones(N+1,1); wq(1) = h/2; wq(end) = h/2; m = N-1;

fprintf('真值 λ = %g + %g sin(4πx)（k=2）；控制器先验 λ̂0 = %g + bh·sin(4πx)\n', a0, b, a0);
fprintf('%6s %8s %12s %10s %12s %12s\n','bh','‖λ̃‖∞','max Re μ','t90','ln10/|μ|','t90(仿真)');
fprintf('%s\n', repmat('-',1,72));
bhs = [0 2 4 6 8 10 12];
mus = zeros(size(bhs)); t90s = nan(size(bhs));
for i = 1:numel(bhs)
    bh = bhs(i);
    G = kernel_box(@(x) a0 + bh*sin(2*pi*k*x), N);          % 核由先验 λ̂0 解出
    l = (0:N).'; k1 = G((N+l+1) + (N-l)*(2*N+1));
    cvec = (wq(2:N).*k1(2:N)) / (1 - wq(N+1)*k1(N+1));      % u_N = cvec' v
    A = spdiags([ones(m,1)/h^2, (-2/h^2 + lamf(xj(2:N))), ones(m,1)/h^2], -1:1, m, m);
    A(m,:) = A(m,:) + (1/h^2)*cvec.';
    mu = max(real(eig(full(A))));  mus(i) = mu;
    p = struct('N',N,'T',3.0,'dt',1e-3,'lam',lamf,'u0',@(x) sin(pi*x),'gamma',0, ...
               'lamhat0',@(x) a0 + bh*sin(2*pi*k*x),'Lproj',60,'compatU',true, ...
               'recordEvery',0,'updateEvery',1);
    o = sim_closedloop(p);  t90s(i) = o.t90;
    fprintf('%6.1f %8.1f %12.3f %10s %12.3f %12s\n', bh, abs(b-bh), mu, ...
            num2str(o.t90,'%.3f'), log(10)/abs(mu), num2str(o.t90,'%.3f'));
end
fprintf('%s\n', repmat('-',1,72));
fprintf('（bh=8 即精确核；若那一行 μ≈-9.87 且 t90 最小，说明“失配”才是主变量）\n');

fig = figure('Units','centimeters','Position',[2 2 12 7],'Color','w');
set(fig,'DefaultAxesFontSize',9,'DefaultTextFontSize',9);
yyaxis left
plot(bhs, mus, 'o-','LineWidth',1.6,'MarkerFaceColor','b'); hold on
yline(-pi^2,'k--','LineWidth',1.0);
ylabel('max Re \mu  (closed-loop)'); ylim([-14 -8]);
yyaxis right
plot(bhs, t90s, 's--','LineWidth',1.4);
ylabel('t_{90}  (s)');
xlabel('kernel mismatch amplitude  b_h  (b_h=8 = exact kernel)');
grid on; box on;
title('\lambda = 20+8sin(4\pi x) fixed; only the prior \lambda_0 changes','FontWeight','normal');
print(fig, fullfile(here_out(),'fig_mismatch.png'), '-dpng','-r300');
fprintf('[图] %s\n', fullfile(here_out(),'fig_mismatch.png'));

function d = here_out()
d = fullfile(fileparts(mfilename('fullpath')), '..', 'figures');
if ~exist(d,'dir'), mkdir(d); end
end
