%% main_check_closedloop.m — 阶段 1.2：闭环（λ 已知，精确核）与目标系统谱对账
%
%   验证目标（TODO 阶段 1.2）：
%     (a) λ ≡ λ0 = 25 > π² 时开环确实发散（否则算例不成立）；
%     (b) 用精确核（λ̂ = λ）闭环后，‖u(·,t)‖ 的衰减率应等于目标系统
%         w_t = w_xx, w(0)=w(1)=0 的主特征值 -π² ≈ -9.8696（离散 -4sin²(πh/2)/h²）；
%     (c) 半离散闭环算子的谱（eig 最大实部）与时间仿真拟合的衰减率一致，
%         且 dt 减半后拟合值不变（说明时间离散误差已压下去）。

clear; close all; clc;

here   = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

logf = fullfile(here, 'main_check_closedloop.txt');
if exist(logf, 'file'), delete(logf); end      % 每次运行覆盖上一次
diary(logf);
cleanupObj = onCleanup(@() diary('off'));

lam0 = 25;  N = 100;  h = 1/N;
lamf = @(x) lam0 + 0*x;
u0f  = @(x) sin(pi*x);
xj   = (0:N).' * h;
wq   = h*ones(N+1,1);  wq(1) = h/2;  wq(end) = h/2;

mu_cont = pi^2;                                  % 连续目标系统主特征值
mu_disc = 4*sin(pi*h/2)^2/h^2;                   % 半离散（中心差分）主特征值

fprintf('==== 1.2 闭环与谱对账（lam = %g, N = %d, h = %.4f）====\n', lam0, N, h);
fprintf('开环主特征值 ≈ lam0 - pi^2 = %.4f（> 0 => 开环不稳）\n', lam0 - mu_cont);
fprintf('目标系统主特征值：连续 -pi^2 = %.4f ；半离散 = %.4f\n\n', -mu_cont, -mu_disc);

% ==================== (a) 开环：U ≡ 0 ====================
% lamhat0 = 0 => 核全为 0 => U ≡ 0，正好就是"不加控制"的对象
% （开环不做初值兼容化：U≡0 时兼容条件就是 u0(1)=0，sin(pi x) 已满足）
popen = struct('N',N, 'T',0.8, 'dt',1e-3, 'lam',lamf, 'u0',u0f, ...
               'gamma',0, 'lamhat0',0);
oop = sim_closedloop(popen);
fprintf('[开环 U=0] ||u||: t=0 %.3e -> t=%.2f %.3e ；max|U|=%.2e\n', ...
        oop.nu(1), oop.t(end), oop.nu(end), oop.Umax);
g_open = polyfit(oop.t(end-200:end), log(oop.nu(end-200:end)), 1);
fprintf('           实测增长指数 = %.4f （理论 lam0-pi^2 = %.4f）\n\n', ...
        g_open(1), lam0 - mu_cont);

% ==================== (b) 闭环：精确核 ====================
pcl = popen;  pcl.lamhat0 = lamf;  pcl.compatU = true;
ocl = sim_closedloop(pcl);
fprintf('[闭环 精确核] ||u||: t=0 %.3e -> t=%.2f %.3e ；t90=%.4f ；max|U|=%.4f\n', ...
        ocl.nu(1), ocl.t(end), ocl.nu(end), ocl.t90, ocl.Umax);
fprintf('              E=(1/T)int U^2 dt = %.4e\n', ocl.E);

% 拟合衰减率：取 [0.15, 0.60] 区间（避开初始瞬态与数值底噪）
sel = (ocl.t >= 0.15) & (ocl.t <= 0.60);
g_cl = polyfit(ocl.t(sel), log(ocl.nu(sel)), 1);
fprintf('            实测衰减率 = %.4f per s  （理论 -pi^2 = %.4f，相对偏差 %.2f%%）\n', ...
        g_cl(1), -mu_cont, 100*abs(g_cl(1)+mu_cont)/mu_cont);

% dt 减半复核
pcl2 = pcl;  pcl2.dt = 5e-4;
ocl2 = sim_closedloop(pcl2);
sel2 = (ocl2.t >= 0.15) & (ocl2.t <= 0.60);
g_cl2 = polyfit(ocl2.t(sel2), log(ocl2.nu(sel2)), 1);
fprintf('            dt=5e-4 复核：衰减率 = %.4f （与 dt=1e-3 差 %.3f%%）\n\n', ...
        g_cl2(1), 100*abs(g_cl2(1)-g_cl(1))/abs(g_cl(1)));

% ==================== (c) 半离散闭环算子的谱 ====================
G   = kernel_box(lamf, N);
l   = (0:N).';
k1  = G((N+l+1) + (N-l)*(2*N+1));           % k(1,y_l)
lam = lam0*ones(N+1,1);

% 状态 v = u(1..N-1)：du_j/dt = (u_{j+1}-2u_j+u_{j-1})/h^2 + lam_j u_j
% 边界 u_N = U = sum_l wq_l k1_l u_l  => 最后一行加 rank-1 修正
m    = N-1;
ACL  = spdiags([ones(m,1)/h^2, (-2/h^2 + lam(2:N)), ones(m,1)/h^2], -1:1, m, m);
ACL(m, :) = ACL(m, :) + (1/h^2) * (wq(2:N).'.*k1(2:N).');
ev   = eig(full(ACL));
mu_num = max(real(ev));
fprintf('[谱对账] 半离散闭环算子 eig 最大实部 = %.4f\n', mu_num);
fprintf('         与 -pi^2 的相对偏差 = %.3f%% ；与半离散 -4sin^2(pi h/2)/h^2 的偏差 = %.3f%%\n', ...
        100*abs(mu_num+mu_cont)/mu_cont, 100*abs(mu_num+mu_disc)/mu_disc);
fprintf('         与时间仿真拟合值之差 = %.4f\n\n', abs(mu_num - g_cl(1)));

% ==================== 图 ====================
fig = figure('Position', [80 80 1200 460], 'Color', 'w');
set(fig, 'DefaultAxesFontSize', 13, 'DefaultTextFontSize', 13);

ax1 = subplot(1, 2, 1);
semilogy(ax1, oop.t, oop.nu, 'r-', 'LineWidth', 1.8);
hold(ax1, 'on');
semilogy(ax1, ocl.t, ocl.nu, 'b-', 'LineWidth', 1.8);
semilogy(ax1, ocl.t, ocl.nu(1)*exp(-mu_cont*ocl.t), 'k--', 'LineWidth', 1.2);
set(ax1, 'YScale', 'log');
hold(ax1, 'off');
grid(ax1, 'on'); box(ax1, 'on');
xlabel(ax1, 't');  ylabel(ax1, '||u(\cdot,t)||_{L^2}');
title(ax1, sprintf('\\lambda_0=%g: open loop vs closed loop', lam0));
lgd = legend(ax1, {'open loop (U=0)', 'closed loop (exact kernel)', ...
                   'e^{-\pi^2 t} reference'});
lgd.FontSize = 11;  lgd.Location = 'northeast';

ax2 = subplot(1, 2, 2);
plot(ax2, ocl.t, ocl.Uhist, 'b-', 'LineWidth', 1.6);
hold(ax2, 'on');
plot(ax2, ocl2.t, ocl2.Uhist, 'm--', 'LineWidth', 1.2);
hold(ax2, 'off');
grid(ax2, 'on'); box(ax2, 'on');
xlabel(ax2, 't');  ylabel(ax2, 'U(t)');
title(ax2, sprintf('control effort, max|U|=%.3f', ocl.Umax));
lgd2 = legend(ax2, {'dt = 10^{-3}', 'dt = 5\times10^{-4}'});
lgd2.FontSize = 11;  lgd2.Location = 'northeast';

print(fig, fullfile(figdir, 'fig_closedloop_check.png'), '-dpng', '-r300');
fprintf('[图] %s\n', fullfile(figdir, 'fig_closedloop_check.png'));

% ==================== 快照：u(x,t) 的时空图 ====================
pcl3 = pcl;  pcl3.recordEvery = 50;
o3 = sim_closedloop(pcl3);
fig2 = figure('Position', [80 80 760 470], 'Color', 'w');
set(fig2, 'DefaultAxesFontSize', 13, 'DefaultTextFontSize', 13);
contourf(o3.tsnap, xj, o3.record, 20, 'LineStyle', 'none', 'HandleVisibility', 'off');
colorbar;  colormap(parula);
xlabel('t');  ylabel('x');
title(sprintf('closed loop u(x,t), N=%d', N));
print(fig2, fullfile(figdir, 'fig_closedloop_field.png'), '-dpng', '-r300');
fprintf('[图] %s\n', fullfile(figdir, 'fig_closedloop_field.png'));
fprintf('==== 1.2 结束 ====\n');
