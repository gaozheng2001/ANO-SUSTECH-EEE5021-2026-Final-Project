%% main_gamma_scan.m — 阶段 1.3：自适应增益 γ 的稳定/性能相图
%
%   问题设定（G3：λ(x) 空间变且未知）
%       plant : u_t = u_xx + lam(x)u,  u(0)=0, u(1)=U,  lam(x)=lam0+dl*cos(pi x)（未知）
%       ctrl  : U = ∫_0^1 k(1,y,t)u(y,t)dy,  k 由 λ̂(x) 每步重解
%       估计器: λ̂_t = Proj(γ u/(1+||w||²)(w - ∫_x^1 k(y,x)w dy), λ̂)
%   决策变量：γ（本脚本）、λ̂0(x) = a0 + a1 cos(pi x)（分档）、Λ_proj（固定）
%
%   产出
%     1) 每个 λ̂0 档的 γ 扫描表：t90 / E / max|U| / ||λ̂-λ||∞ / 是否收敛
%     2) 临界增益 γ*_sim（对数二分细化）
%     3) 临界点的 dt 复核（dt, dt/2, dt/4）—— 区分"控制失稳"与"格式失稳"
%     4) 与解析界 γ*(ε=0) = 1/4 / [(1+l̄)²(1+k̄)²] 对比（k̄, l̄ 同时给理论界与数值界）

clear; close all; clc;

here   = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end

logf = fullfile(here, 'main_gamma_scan.txt');
if exist(logf, 'file'), delete(logf); end      % 每次运行覆盖上一次
diary(logf);
cleanupObj = onCleanup(@() diary('off'));

% ==================== 算例与公共参数 ====================
N     = 100;
lam0  = 20;  dl = 8;                     % lam(x) = 20 + 8cos(pi x) ∈ [12,28]
lamf  = @(x) lam0 + dl*cos(pi*x);
u0f   = @(x) sin(pi*x);
Tsim  = 1.5;   dt0 = 1e-3;
Lproj = 60;                              % 投影界（>= ||lam||_inf = 28）
lam_bar = lam0 + dl;
base  = struct('N',N, 'T',Tsim, 'dt',dt0, 'lam',lamf, 'u0',u0f, ...
               'Lproj',Lproj, 'compatU',true, 'recordEvery',0);

fprintf('==== 1.3 gamma 扫描：lam(x) = %g + %g cos(pi x) ∈ [%g, %g] ====\n', ...
        lam0, dl, lam0-dl, lam0+dl);
fprintf('u0 = sin(pi x)，T = %.2f s，dt = %.0e，N = %d，Lproj = %g\n\n', Tsim, dt0, N, Lproj);

% ==================== (1) gamma 扫描（3 个 λ̂0 档）====================
ah0 = [22 8;      % 形状正确、幅值略低（几乎"猜对"）
       16 4;      % 形状与幅值都偏低
       26 0];     % 形状完全不对（常数）
tag = {'\lambda_0 = 22+8cos (near truth)', ...
       '\lambda_0 = 16+4cos (under-estimated)', ...
       '\lambda_0 = 26 (flat, wrong shape)'};

gam = logspace(-2, 2.5, 13).';           % 0.01 ... 316
ng  = numel(gam);

t90m = nan(ng,3);  Em = nan(ng,3);
ldm  = nan(ng,3);  okm = false(ng,3);

for c = 1:3
    lh = @(x) ah0(c,1) + ah0(c,2)*cos(pi*x);
    fprintf('---- 档 %d：%s ----\n', c, tag{c});
    fprintf('%10s %9s %12s %12s %10s %8s\n', 'gamma','t90','E','max|U|','||lh-l||','conv');
    for i = 1:ng
        p = base;  p.gamma = gam(i);  p.lamhat0 = lh;
        o = sim_closedloop(p);
        okm(i,c)  = o.converged;
        t90m(i,c) = o.t90;
        Em(i,c)   = o.E;
        ldm(i,c)  = o.ldiff(end);
        fprintf('%10.3g %9s %12.3e %12.3f %10.3f %8d\n', gam(i), ...
                num2str(o.t90,'%.3f'), o.E, o.Umax, o.ldiff(end), o.converged);
    end
    fprintf('\n');
end

% ==================== (2) 临界增益 gamma*_sim（对数二分）====================
fprintf('---- 临界增益 gamma*_sim（沿 gamma 增大方向的第一个失稳点）----\n');
crit = nan(1,3);
for c = 1:3
    lh = @(x) ah0(c,1) + ah0(c,2)*cos(pi*x);
    lo = gam(1);  hi = gam(end);
    pl = base; pl.gamma = lo; pl.lamhat0 = lh;  ol = sim_closedloop(pl);
    ph = base; ph.gamma = hi; ph.lamhat0 = lh;  oh = sim_closedloop(ph);
    if ~ol.converged || oh.converged
        fprintf('  档 %d：端点条件不满足（lo 收敛=%d, hi 收敛=%d），跳过二分\n', ...
                c, ol.converged, oh.converged);
        continue;
    end
    it = 0;
    for it = 1:24
        mid = sqrt(lo*hi);
        pm = base; pm.gamma = mid; pm.lamhat0 = lh;
        om = sim_closedloop(pm);
        if om.converged, lo = mid; else, hi = mid; end
        if hi/lo < 1.02, break; end
    end
    crit(c) = sqrt(lo*hi);
    fprintf('  档 %d：gamma*_sim ≈ %.3f （收敛侧 %.3f / 失稳侧 %.3f，二分 %d 次）\n', ...
            c, crit(c), lo, hi, it);
end
fprintf('\n');

% ==================== (3) 临界点的 dt 复核 ====================
fprintf('---- dt 复核（档 1，gamma = gamma*_sim 与 2×gamma*_sim）----\n');
lh1 = @(x) ah0(1,1) + ah0(1,2)*cos(pi*x);
dtlist = [1e-3 5e-4 2.5e-4];
fprintf('%10s %10s %10s %12s %10s\n','gamma','dt','t90','nu_end','conv');
for gchk = [crit(1), 2*crit(1)]
    for k = 1:numel(dtlist)
        p = base; p.gamma = gchk; p.lamhat0 = lh1; p.dt = dtlist(k);
        o = sim_closedloop(p);
        fprintf('%10.3f %10.0e %10s %12.3e %10d\n', gchk, dtlist(k), ...
                num2str(o.t90,'%.3f'), o.nu(end), o.converged);
    end
end
fprintf('\n');

% ==================== (4) 与解析界对比 ====================
% gamma*(eps=0) = (1/4) / [(1+lbar)^2 (1+kbar)^2]，其中（论文定义）
%   kbar = lam_bar*exp(2*lam_bar) + eps,  lbar = kbar*exp(kbar)
eps_k   = 0;
kbar_th = lam_bar*exp(2*lam_bar) + eps_k;
lbar_th = kbar_th*exp(kbar_th);
g_th    = 0.25/((1+lbar_th)^2*(1+kbar_th)^2);

% 数值界：max|k| 与 max|l|（l 用递推 l(x,y)=k(x,y)+∫_y^x k(x,ξ)l(ξ,y)dξ 数值解）
G0    = kernel_box(lamf, N);
Kinf  = max(abs(G0(:)));
[Jg, Lg] = meshgrid(0:N, 0:N);
idxQ  = (Jg+Lg+1) + max(Jg-Lg,0)*(2*N+1);     % k(x_X,y_J)
Kmat  = G0(idxQ) .* (Jg >= Lg);
Lxy   = kernel_inverse(Kmat, N, 1/N);
Linf  = max(abs(Lxy(:)));
g_num = 0.25/((1+Linf)^2*(1+Kinf)^2);

fprintf('---- 解析界 vs 实测 ----\n');
fprintf('理论界（论文定义 kbar = lam_bar e^{2 lam_bar}, lbar = kbar e^kbar）:\n');
fprintf('   kbar = %.3e , lbar = %.3e , gamma*(eps=0) = %.3e\n', kbar_th, lbar_th, g_th);
fprintf('   log10(kbar) = %.1f  =>  gamma* 在双精度下已经下溢为 0\n', log10(kbar_th));
fprintf('数值界（用真实核的范数代替最坏情形界）:\n');
fprintf('   ||k||_inf = %.3f , ||l||_inf = %.3f , gamma*_num = %.3e\n', Kinf, Linf, g_num);
fprintf('   若再乘回式(113) 里的 e^{2 lam_bar} = %.3e : gamma*_num = %.3e\n', ...
        exp(2*lam_bar), g_num/exp(2*lam_bar));
fprintf('实测    gamma*_sim = %.3f （档 1；档 2 = %.3f，档 3 = %.3f）\n', crit(1), crit(2), crit(3));
fprintf('保守倍数 gamma*_num / gamma*_sim = %.2e  （即解析界小 %.1f 个数量级）\n\n', ...
        g_num/crit(1), -log10(g_num/crit(1)));

% ==================== 图 ====================
fig = figure('Position', [60 60 1280 880], 'Color', 'w');
set(fig, 'DefaultAxesFontSize', 13, 'DefaultTextFontSize', 13);
cols = [0.00 0.45 0.74; 0.85 0.33 0.10; 0.47 0.67 0.19];

% (a) t90 vs gamma（t90 跨度不到一个数量级 -> 线性纵轴）
ax1 = subplot(2,2,1);
ymark = 1.25;                       % 未收敛点画在这条水平线上
for c = 1:3
    y = t90m(:,c);
    semilogx(ax1, gam, y, 'o-', 'Color', cols(c,:), 'LineWidth', 1.6, 'MarkerFaceColor', cols(c,:));
    hold(ax1, 'on');
    bad = ~okm(:,c);
    if any(bad)
        semilogx(ax1, gam(bad), ymark*ones(sum(bad),1), 'x', 'Color', [0.8 0 0], 'MarkerSize', 8);
    end
end
hold(ax1,'off'); grid(ax1,'on'); box(ax1,'on');
set(ax1, 'XScale','log', 'YScale','linear', 'YLim', [0.15 1.35]);
xlabel(ax1,'\gamma'); ylabel(ax1,'t_{90}  (s)');
title(ax1,'convergence time');
lgd = legend(ax1, tag); lgd.FontSize = 9; lgd.Location = 'northwest';

% (b) 控制能量 vs gamma
ax2 = subplot(2,2,2);
for c = 1:3
    loglog(ax2, gam, Em(:,c), 's-', 'Color', cols(c,:), 'LineWidth', 1.6, 'MarkerFaceColor', cols(c,:));
    hold(ax2, 'on');
end
set(ax2,'XScale','log','YScale','log');
hold(ax2,'off'); grid(ax2,'on'); box(ax2,'on');
xlabel(ax2,'\gamma'); ylabel(ax2,'(1/T)\int U^2 dt');
title(ax2,'control effort');
lgd2 = legend(ax2, tag); lgd2.FontSize = 9; lgd2.Location = 'southeast';

% (c) 参数估计误差 vs gamma
ax3 = subplot(2,2,3);
for c = 1:3
    semilogx(ax3, gam, ldm(:,c), 'd-', 'Color', cols(c,:), 'LineWidth', 1.6, 'MarkerFaceColor', cols(c,:));
    hold(ax3, 'on');
end
hold(ax3,'off'); grid(ax3,'on'); box(ax3,'on');
xlabel(ax3,'\gamma'); ylabel(ax3,'||\lambda - \lambda||_\infty');
title(ax3,'final parameter error');
lgd3 = legend(ax3, tag); lgd3.FontSize = 9; lgd3.Location = 'northwest';

% (d) 最终 lambda_hat 分布
ax4 = subplot(2,2,4);
xj = (0:N).'/N;
[~, i1] = min(abs(gam-1));   [~, i2] = min(abs(gam-30));
p = base; p.lamhat0 = lh1; p.gamma = gam(i1);  o1 = sim_closedloop(p);
p.gamma = gam(i2);  o2 = sim_closedloop(p);
p.gamma = 0;        o0 = sim_closedloop(p);
plot(ax4, xj, lamf(xj), 'k-', 'LineWidth', 2.2);
hold(ax4, 'on');
plot(ax4, xj, o0.lamhat, ':', 'Color', cols(1,:), 'LineWidth', 1.8);
plot(ax4, xj, o1.lamhat, '-', 'Color', cols(2,:), 'LineWidth', 1.6);
plot(ax4, xj, o2.lamhat, '-', 'Color', cols(3,:), 'LineWidth', 1.6);
hold(ax4,'off'); grid(ax4,'on'); box(ax4,'on');
xlabel(ax4,'x'); ylabel(ax4,'\lambda(x),  \lambda(x)');
title(ax4,'estimate after T: drift grows with \gamma');
lgd4 = legend(ax4, {'true \lambda', '\gamma=0 (frozen)', ...
                    sprintf('\\gamma=%.2f', gam(i1)), sprintf('\\gamma=%.2f', gam(i2))});
lgd4.FontSize = 9; lgd4.Location = 'northeast';

print(fig, fullfile(figdir, 'fig_gamma_scan.png'), '-dpng', '-r300');
fprintf('[图] %s\n', fullfile(figdir, 'fig_gamma_scan.png'));
fprintf('==== 1.3 结束 ====\n');

% ----------------------------------------------------------------------
function Lxy = kernel_inverse(Kmat, N, h)
% 逆核 l(x,y) = k(x,y) + ∫_y^x k(x,ξ) l(ξ,y) dξ
% 对每个固定的 y_J，把 [J,N] 上的三角积分方程离散成下三角线性系统
%   l(X) - Σ_{ξ≤X} W(X,ξ) k(x_X,y_ξ) l(ξ) = k(x_X, y_J),   W = 梯形权重
% 用前向代入求解（LAPACK，快）。
Lxy = zeros(N+1, N+1);
for J = 0:N
    Xs = (J:N)';
    n  = numel(Xs);
    Ksub = Kmat(Xs+1, Xs+1);          % (X, ξ) = k(x_X, y_ξ)
    Wt = h*tril(ones(n));
    Wt(:,1) = 0.5*h;                  % ξ = J（区间起点）
    Wt(1:n+1:end) = 0.5*h;            % ξ = X（区间终点）
    rhs = Kmat(Xs+1, J+1);
    Lxy(Xs+1, J+1) = (eye(n) - Ksub.*Wt) \ rhs;
end
end
