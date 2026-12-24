%% main_check_kernel.m — 阶段 1.1：增益核求解器的精度与交叉验证
%
%   三件事：
%   (1) λ ≡ 常数时与 Bessel 闭式对照，比较两种箱式格式
%         box4 —— 箱式格式右端四点各取各自 y 处的 λ（= 参考实现
%                 controller_kernel_solver_box，本项目默认）
%         box1 —— 四点平均统一用箱中心 λ（简化，λ 常数时与 box4 完全相同）
%       评估点全在格点上，无插值误差混入；k(1,y) 是控制律 U=∫k(1,y)u dy 的权重，单独统计。
%   (2) λ 空变时与 Python 参考实现逐点交叉验证（参照由 code/experiments/ref_kernel_python.py 生成）
%   (3) λ 空变时的自收敛（Richardson）：N 的解与 2N 的解在公共格点上的相对差，
%       用于在没有闭式解的情形下估计观测阶。
%
%   复现（可选，生成参照数据）：
%     python experiments/ref_kernel_python.py

clear; close all; clc;

here   = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
datdir = fullfile(here, '..', 'data');
if ~exist(figdir, 'dir'), mkdir(figdir); end

logf = fullfile(here, 'main_check_kernel.txt');
if exist(logf, 'file'), delete(logf); end      % 每次运行覆盖上一次
diary(logf);
cleanupObj = onCleanup(@() diary('off'));

lam0  = 25;                          % 论文 §6 的 λ∈[0,50] 量级
Nlist = [25 50 100 200];
schemes = {'box4', 'box1'};

lamfun_cos = @(x) 20 + 8*cos(pi*x);                          % 本项目主算例
lamfun_t9  = @(x) 25*cos(9*acos(min(max(x,0),1))) + 25;      % 论文 §6

% ==================== (1) 常系数 vs Bessel 闭式 ====================
fprintf('==== 1.1 核求解器精度：lam(x) = %g （常系数，对照 Bessel 闭式）====\n', lam0);
fprintf('闭式 k(x,y) = -lam0*y*I1(s)/s, s = sqrt(lam0*(x^2-y^2))\n\n');

err_hist = nan(numel(Nlist), numel(schemes));
G100     = struct();
for sc = 1:numel(schemes)
    fprintf('---- 格式 %s ----\n', schemes{sc});
    fprintf('%5s %9s %12s %12s %9s %14s\n', ...
            'N', 'h', 'max|err|', 'rel err(F)', 'order', 'max|err| k(1,y)');
    fprintf('%s\n', repmat('-', 1, 74));
    for n = 1:numel(Nlist)
        N = Nlist(n);  h = 1/N;
        G = kernel_box(lam0, N, schemes{sc});

        [J, L] = meshgrid(0:N, 0:N);
        mask   = (L <= J);
        Jv = J(mask);  Lv = L(mask);
        idx = ((Jv+Lv)+1) + (Jv-Lv)*(2*N+1);
        Kn  = G(idx);
        Ke  = kernel_bessel(lam0, Jv*h, Lv*h);
        E   = abs(Kn - Ke);
        emax = max(E);
        erel = norm(E)/norm(Ke);

        l   = (0:N).';
        k1n = G((N+l+1) + (N-l)*(2*N+1));
        e1  = max(abs(k1n - kernel_bessel(lam0, 1, l*h)));

        if n == 1
            ordstr = '     -';
        else
            ordstr = sprintf('%8.3f', log2(err_hist(n-1,sc)/erel));
        end
        err_hist(n,sc) = erel;
        fprintf('%5d %9.4f %12.4e %12.4e %9s %14.4e\n', N, h, emax, erel, ordstr, e1);

        if N == 100
            G100.(schemes{sc}) = G;
        end
    end
    fprintf('%s\n', repmat('-', 1, 74));
    fprintf('相对误差观测收敛阶 = %.3f / %.3f / %.3f   （箱式格式理论值 2）\n\n', ...
            log2(err_hist(1,sc)/err_hist(2,sc)), log2(err_hist(2,sc)/err_hist(3,sc)), ...
            log2(err_hist(3,sc)/err_hist(4,sc)));
end

% ---- 边界条件核对（N=100, box4）
N = 100; h = 1/N;
G = G100.box4;
fprintf('边界核对（N=%d, box4）：\n', N);
for xv = [0.25 0.5 0.75 1.0]
    j = round(xv/h);
    fprintf('  x=%.2f  k(x,x)=%9.5f   理论 -lam0*x/2=%9.5f\n', ...
            xv, G((j+j+1) + 0*(2*N+1)), -lam0*xv/2);
end
jj = (0:N).';
fprintf('  max|k(x,0)| = %.3e\n\n', max(abs(G((jj+1) + jj*(2*N+1)))));

% ==================== (2) λ 空变：与 Python 参考实现交叉验证 ====================
fprintf('==== 空变 λ：与参考实现 controller_kernel_solver_box 对照 ====\n');
[sJ, sL] = meshgrid(0:N, 0:N);
smask = (sL <= sJ);
sidx  = ((sJ(smask)+sL(smask))+1) + (sJ(smask)-sL(smask))*(2*N+1);
tags  = {'cos', 't9'};
xref  = nan(numel(tags), 3);
for t = 1:numel(tags)
    fk = fullfile(datdir, sprintf('ref_kernel_%s_N%d.csv', tags{t}, N));
    fl = fullfile(datdir, sprintf('ref_kernel_%s_N%d_lam.csv', tags{t}, N));
    if ~exist(fk, 'file')
        fprintf('  [跳过] 缺少 %s（先运行 code/ref_kernel_python.py）\n', fk);
        continue;
    end
    Kref = readmatrix(fk);
    lamv = readmatrix(fl);
    G4 = kernel_box(lamv, N, 'box4');
    G1 = kernel_box(lamv, N, 'box1');
    K4 = G4(sidx);  K1 = G1(sidx);
    % 注意 meshgrid 的行列与矩阵索引相反：mask 的“行”是 L（y 索引）、“列”是 J（x 索引），
    % 而 Kref(i+1,j+1) = k(x_i, y_j)，故要用 Kref 的转置来对齐 (J,L) 顺序。
    KrefT = Kref.';
    Kr = KrefT(smask);

    d_py   = max(abs(K4 - Kr));                   % 与 Python 参考实现的最大差
    rel_py = norm(K4 - Kr)/norm(Kr);
    d_fmt  = max(abs(K4 - K1));                   % 两种格式之间的差
    rel_fmt= norm(K4 - K1)/norm(K1);
    xref(t,:) = [d_py, rel_py, rel_fmt];
    fprintf(['  %-4s lam∈[%6.2f,%6.2f]  与 Python 参考: max|d|=%.3e (rel %.2e) ; ' ...
             'box4 vs box1: max|d|=%.3e (rel %.2e)\n'], ...
            tags{t}, min(lamv), max(lamv), d_py, rel_py, d_fmt, rel_fmt);
end
fprintf('\n');

% ==================== (3) λ 空变：自收敛（Richardson）====================
fprintf('==== 空变 λ：自收敛（N 的解 vs 2N 的解，在公共格点上的相对差）====\n');
Nrich = [25 50 100];
for t = 1:numel(tags)
    if t == 1, lamf = lamfun_cos; else, lamf = lamfun_t9; end
    fprintf('  %-4s ', tags{t});
    e = nan(1, numel(Nrich));
    for n = 1:numel(Nrich)
        N1 = Nrich(n);  N2 = 2*N1;
        G1 = kernel_box(lamf, N1, 'box4');
        G2 = kernel_box(lamf, N2, 'box4');
        l  = (0:N1).';
        k1 = G1((N1+l+1) + (N1-l)*(2*N1+1));
        k2 = G2((N2+2*l+1) + (N2-2*l)*(2*N2+1));   % 细网格上的同一批 y
        e(n) = norm(k1-k2)/norm(k2);
        fprintf('N=%3d: %.2e   ', N1, e(n));
    end
    fprintf('| 观测阶 %.2f / %.2f\n', log2(e(1)/e(2)), log2(e(2)/e(3)));
end
fprintf('\n');

% ==================== 图 ====================
fig = figure('Position', [80 80 1500 430], 'Color', 'w');
set(fig, 'DefaultAxesFontSize', 13, 'DefaultTextFontSize', 13);
l   = (0:N).';
k1e = kernel_bessel(lam0, 1, l*h);
k1b4 = G100.box4((N+l+1) + (N-l)*(2*N+1));
k1b1 = G100.box1((N+l+1) + (N-l)*(2*N+1));

ax1 = subplot(1, 3, 1);
plot(ax1, l*h, k1e, 'k-', 'LineWidth', 2.0);
hold(ax1, 'on');
plot(ax1, l*h, k1b4, 'r--', 'LineWidth', 1.4);
plot(ax1, l*h, k1b1, 'b:',  'LineWidth', 1.4);
hold(ax1, 'off'); grid(ax1, 'on'); box(ax1, 'on');
xlabel(ax1, 'y'); ylabel(ax1, 'k(1,y)');
title(ax1, sprintf('\\lambda_0=%g, N=%d', lam0, N));
lgd = legend(ax1, {'Bessel closed form', 'box4 (4-point \lambda)', 'box1 (box-centre \lambda)'});
lgd.FontSize = 9; lgd.Location = 'southwest';

ax2 = subplot(1, 3, 2);
mark = {'bo-', 'rs-'};
for sc = 1:2
    loglog(ax2, Nlist, err_hist(:,sc), mark{sc}, 'LineWidth', 1.6, 'MarkerFaceColor', mark{sc}(1));
    hold(ax2, 'on');
end
loglog(ax2, Nlist, err_hist(1,1)*(Nlist/Nlist(1)).^(-2), 'k--', 'LineWidth', 1.0);
hold(ax2, 'off'); grid(ax2, 'on'); box(ax2, 'on');
set(ax2, 'XTick', Nlist);
xlabel(ax2, 'N  (h = 1/N)'); ylabel(ax2, 'relative error (Frobenius)');
title(ax2, 'grid refinement vs O(h^2)  (\lambda const \Rightarrow box4 \equiv box1)');
lgd2 = legend(ax2, {'box4', 'box1', 'slope -2'}); lgd2.FontSize = 9; lgd2.Location = 'southeast';

ax3 = subplot(1, 3, 3);
% 空变 λ 下两种格式的差（无闭式可对照，用格式差说明“箱中心 λ”的代价）
Gc4 = kernel_box(lamfun_cos, N, 'box4');   Gc1 = kernel_box(lamfun_cos, N, 'box1');
Gt4 = kernel_box(lamfun_t9,  N, 'box4');   Gt1 = kernel_box(lamfun_t9,  N, 'box1');
pos = (N+l+1) + (N-l)*(2*N+1);             % k(1,y_l)
dc  = abs(Gc4(pos) - Gc1(pos));
dt9 = abs(Gt4(pos) - Gt1(pos));
semilogy(ax3, l*h, max(dc,  1e-16), 'b-', 'LineWidth', 1.6);
hold(ax3, 'on');
semilogy(ax3, l*h, max(dt9, 1e-16), 'r-', 'LineWidth', 1.6);
set(ax3, 'YScale', 'log');
hold(ax3, 'off'); grid(ax3, 'on'); box(ax3, 'on');
xlabel(ax3, 'y'); ylabel(ax3, '|k_{box4}(1,y) - k_{box1}(1,y)|');
title(ax3, 'format difference on k(1,y), N=100');
lgd3 = legend(ax3, {'\lambda=20+8cos\pi x', '\lambda=T_9 (paper, [0,50])'});
lgd3.FontSize = 9; lgd3.Location = 'southwest';

print(fig, fullfile(figdir, 'fig_kernel_check.png'), '-dpng', '-r300');
fprintf('[图] %s\n', fullfile(figdir, 'fig_kernel_check.png'));
fprintf('==== 1.1 结束 ====\n');
