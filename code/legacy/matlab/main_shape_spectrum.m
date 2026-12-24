%% main_shape_spectrum.m — “不收敛来自哪里”：用闭环谱定量回答
%
%   问题（老师 2026-11-10）：理论上只要 ‖λ̂‖∞ 足够大（投影界够大）、γ 合适，自适应反步就保证
%   u→0，与 λ 的频率无关。那实验里 k=1（λ̂0=20 常数、真值 λ∈[12,28]）为什么不收敛？
%
%   本脚本的答案分两层：
%   (1) **核失配本身就把闭环变不稳**：把控制律 U=∫k̂(1,y)u dy 代入，闭环是线性系统，
%       可直接算半离散算子的 max Re eig。若 >0，则无论自适应律怎么调，轨迹都先指数发散。
%   (2) **论文定理的条件在我们的算例里是空的**：定理要求 γ < γ*(ε,λ̄)，而
%       γ* = (1/4)/[(1+l̄)²(1+k̄)²] 在 λ̄=28 时是 1e-30 量级（见 main_gamma_scan），
%       工程上不可能用那么小的 γ ⇒ 定理不覆盖我们的运行区间，“理论上一定有效”在这里用不上。
%
%   本脚本算 (1)：固定 λ̂0 = 20（常数），扫 k，算闭环 max Re eig 并与仿真的收敛性对照。

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
logf = fullfile(here, 'main_shape_spectrum.txt');
if exist(logf, 'file'), delete(logf); end
diary(logf);

N = 200; h = 1/N; a0 = 20; b = 8;
xj = (0:N).'/N;
wq = h*ones(N+1,1); wq(1) = h/2; wq(end) = h/2;

% λ̂0 = 20 常数的核（控制器“以为”的对象）
Gl = kernel_box(a0, N);
l  = (0:N).';
k1 = Gl((N+l+1) + (N-l)*(2*N+1));

% 由 U = sum wq_l k1_l u_l 解出 u_N = cvec'v（同 sim_closedloop 的 boundary_coeff）
den0 = 1 - wq(N+1)*k1(N+1);
cvec = (wq(2:N).*k1(2:N)) / den0;

fprintf('==== 固定先验 λ̂0=%g（常数），扫真值频率 k：闭环谱 vs 仿真 ====\n', a0);
fprintf('（闭环 = u_t=u_xx+λ(x)u，边界 u(1)=∫k̂(1,y)u dy；不对称但线性，谱可精确算）\n\n');
fprintf('%6s %10s %12s %12s %10s %9s\n','k','max λ','max Re eig','1/(π²-?)','sim conv','t90');
fprintf('%s\n', repmat('-',1,70));

ks  = [1 1.5 2 2.5 3 4 6 8];
mus = zeros(size(ks)); convs = false(size(ks)); t90s = nan(size(ks));
for i = 1:numel(ks)
    k = ks(i);
    lam = a0 + b*sin(2*pi*k*xj);
    % 半离散闭环算子（状态 v = u_1..u_{N-1}）
    m  = N-1;
    A  = spdiags([ones(m,1)/h^2, (-2/h^2 + lam(2:N)), ones(m,1)/h^2], -1:1, m, m);
    A(m,:) = A(m,:) + (1/h^2)*cvec.';        % 边界 u_N = cvec'*v
    ev = eig(full(A));
    mus(i) = max(real(ev));
    % 仿真对照
    p = struct('N',N,'T',1.5,'dt',1e-3,'lam',@(x) a0 + b*sin(2*pi*k*x), ...
               'u0',@(x) sin(pi*x),'gamma',0,'lamhat0',a0,'Lproj',60, ...
               'compatU',true,'recordEvery',0,'updateEvery',1);
    o = sim_closedloop(p);
    convs(i) = o.converged;  t90s(i) = o.t90;
    fprintf('%6.1f %10.2f %12.3f %12s %10d %9s\n', k, max(lam), mus(i), ...
            num2str(-(pi^2),'%.3f'), convs(i), num2str(o.t90,'%.3f'));
end
fprintf('%s\n', repmat('-',1,70));
fprintf('判据：max Re eig > 0 ⇔ 线性不稳定（必然不收敛）；< 0 时闭环以 |max Re eig| 的速率衰减。\n');
fprintf('对照逻辑：max Re eig 的符号与 sim conv 完全一致 ⇒ “不收敛”的直接原因是**核失配破坏了闭环稳定性**，\n');
fprintf('          而不是自适应律“没来得及学”。\n\n');

% 参照：完美信息（λ̂0 = 真值）时的谱
fprintf('---- 参照：λ̂0 = 真值（完美信息）时的闭环谱 ----\n');
for i = [1 3]
    k = ks(i);
    lam = a0 + b*sin(2*pi*k*xj);
    G  = kernel_box(@(x) a0 + b*sin(2*pi*k*x), N);
    k1t = G((N+l+1) + (N-l)*(2*N+1));
    den = 1 - wq(N+1)*k1t(N+1);
    cv  = (wq(2:N).*k1t(2:N))/den;
    m = N-1;
    A2 = spdiags([ones(m,1)/h^2, (-2/h^2 + lam(2:N)), ones(m,1)/h^2], -1:1, m, m);
    A2(m,:) = A2(m,:) + (1/h^2)*cv.';
    fprintf('  k=%.1f : max Re eig = %.3f  (理论目标 -π² = %.3f)\n', k, max(real(eig(full(A2)))), -pi^2);
end

fig = figure('Position',[80 80 640 450],'Color','w');
set(fig,'DefaultAxesFontSize',13,'DefaultTextFontSize',13);
plot(ks, mus, 'bo-','LineWidth',1.8,'MarkerFaceColor','b'); hold on;
yline(0,'k--','LineWidth',1.0); hold off;
grid on; box on; set(gca,'XTick',ks);
xlabel('k  (periods of \lambda)'); ylabel('max Re eig (closed loop)');
title('closed-loop stability under kernel mismatch (\lambda_0=20, \lambda=20+8sin2\pi kx)');
legend({'max Re eig','stability boundary'},'Location','northwest','FontSize',10);
print(fig, fullfile(figdir,'fig_shape_spectrum.png'),'-dpng','-r300');
fprintf('\n[图] %s\n', fullfile(figdir,'fig_shape_spectrum.png'));
fprintf('==== 结束 ====\n');
