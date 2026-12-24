%% main_freq_gammastar.m — 固定 λ 的幅值上界，只改频率：γ*_sim 与闭环保真时间怎么变
%
%   问题（老师 2026-11-10）：固定 λ 的上界/幅度时，频率会影响自适应增益 γ 的可选范围吗？
%   猜测：越低频，需要的 γ 越小。（极限 k=0 是常数 λ，理论上应退化为教科书结论。）
%
%   控制变量（关键）：
%     * 固定幅值上界  λ_max = 28   —— 常数算例取 λ≡28；空变算例取 λ=20+8sin(2πkx)
%     * 固定先验      λ̂0 = 20 常数（控制器只知道"名义装填量"，不知道形状/频率）
%     * 固定 Λ_proj=60、N=100、dt=1e-3、T=1.5 s、u0=sin πx
%   测量（每个 k）：
%     ‖k‖∞（真值核强度）、λ̂0 核造成的闭环 max Re eig（廉价指标）、γ*_sim（对数二分）、t90@γ*_sim
%
%   γ*_sim 定义（改干净版）：沿 γ 增大方向第一个**失稳**的点。
%     失稳 = sim_closedloop 的 diverged（max|u|>1e8 或 NaN）；
%     "在 T 内没降到 10%" 只算"慢"，不算失稳 —— 两者必须分开，否则 k≈1 那种
%     "核失配导致衰减率只有 -1.1/s" 的例子会被误判成 γ 有问题。

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
logf = fullfile(here, 'main_freq_gammastar.txt');
if exist(logf, 'file'), delete(logf); end
diary(logf);

N = 100; h = 1/N; a0 = 20; b = 8; lmax = 28;
lh0 = 20;                       % 控制器先验（常数）
u0f = @(x) sin(pi*x);
Tsim = 1.5; dt = 1e-3; Lproj = 60;
xj = (0:N).'/N;
wq = h*ones(N+1,1); wq(1) = h/2; wq(end) = h/2;
l = (0:N).';

% λ̂0 的核（固定）—— 用于算"核失配下的闭环谱"这个廉价指标
Gl  = kernel_box(lh0, N);
k1l = Gl((N+l+1) + (N-l)*(2*N+1));
den0 = 1 - wq(N+1)*k1l(N+1);
cvec = (wq(2:N).*k1l(2:N))/den0;

fprintf('==== 固定幅值上界 λ_max=%g，只改频率 k：γ*_sim 与 t90 ====\n', lmax);
fprintf('常数极限 = λ≡%g；空变 = λ=%g+%gsin(2πkx)（两者 λ_max 相同）；λ̂0=%g 常数，N=%d\n\n', ...
        lmax, a0, b, lh0, N);
fprintf('%6s %8s %10s %12s %12s %10s %8s %8s\n', ...
        'k','mean λ','‖k‖∞','maxReEig','γ*_sim','t90@γ*','γ侧/γ*','status');
fprintf('%s\n', repmat('-',1,84));

ks = [0 0.5 1 1.5 2 3 4];
gamma_star = nan(size(ks));  t90s = nan(size(ks));
kn = nan(size(ks));  mus = nan(size(ks));
for i = 1:numel(ks)
    k = ks(i);
    if k == 0
        lamf = @(x) lmax + 0*x;                 % 常数极限（幅值上界 28）
    else
        lamf = @(x) a0 + b*sin(2*pi*k*x);       % 幅值上界同为 28
    end
    lamv = lamf(xj);

    % (a) 真值核强度
    G = kernel_box(lamf, N);
    kn(i) = max(abs(G(:)));

    % (b) 核失配下的闭环谱（用固定先验 λ̂0 的核）
    m = N-1;
    A = spdiags([ones(m,1)/h^2, (-2/h^2 + lamv(2:N)), ones(m,1)/h^2], -1:1, m, m);
    A(m,:) = A(m,:) + (1/h^2)*cvec.';
    mus(i) = max(real(eig(full(A))));

    % (c) γ*_sim（对数二分）
    base = struct('N',N,'T',Tsim,'dt',dt,'lam',lamf,'u0',u0f,'lamhat0',lh0, ...
                  'Lproj',Lproj,'compatU',true,'recordEvery',0,'updateEvery',1);
    lo = 1e-2; hi = 1e3;
    p = base; p.gamma = lo; ol = sim_closedloop(p);
    p.gamma = hi;          oh = sim_closedloop(p);
    if ol.diverged
        fprintf('%6.1f %8.2f %10.3f %12.3f %12s %10s %8s %8s\n', k, mean(lamv), kn(i), mus(i), ...
                'γ=0.01 已失稳', '-', '-', '-');
        continue;
    end
    if ~oh.diverged
        fprintf('%6.1f %8.2f %10.3f %12.3f %12s %10s %8s %8s\n', k, mean(lamv), kn(i), mus(i), ...
                '>1000 (不失稳)', num2str(oh.t90,'%.3f'), '-', 'slow-or-ok');
        gamma_star(i) = inf;
        t90s(i) = oh.t90;
        continue;
    end
    for it = 1:14
        mid = sqrt(lo*hi);
        p.gamma = mid; o = sim_closedloop(p);
        if ~o.diverged, lo = mid; t90s(i) = o.t90; else, hi = mid; end
        if hi/lo < 1.02, break; end
    end
    gamma_star(i) = sqrt(lo*hi);
    fprintf('%6.1f %8.2f %10.3f %12.3f %12.3f %10s %8.2f %8s\n', k, mean(lamv), kn(i), mus(i), ...
            gamma_star(i), num2str(t90s(i),'%.3f'), lo/gamma_star(i), 'ok');
end
fprintf('%s\n', repmat('-',1,84));
fprintf('\n趋势检查（固定 λ_max=%g）：\n', lmax);
for i = 1:numel(ks)
    if isnan(gamma_star(i)) || isinf(gamma_star(i)), continue; end
    fprintf('  k=%.1f : γ*_sim=%.2f , ‖k‖∞=%.2f , 闭环 maxReEig(核失配)=%.2f\n', ...
            ks(i), gamma_star(i), kn(i), mus(i));
end

fig = figure('Position',[80 80 1180 450],'Color','w');
set(fig,'DefaultAxesFontSize',13,'DefaultTextFontSize',13);
ax1 = subplot(1,2,1);
semilogy(ax1, ks, gamma_star, 'bo-','LineWidth',1.8,'MarkerFaceColor','b');
grid(ax1,'on'); box(ax1,'on'); set(ax1,'XTick',ks);
xlabel(ax1,'k  (periods; 0 = constant)'); ylabel('\gamma^\star_{sim}');
title(ax1,'admissible adaptive gain vs frequency (\lambda_{max} fixed)','Interpreter','none');

ax2 = subplot(1,2,2);
plot(ax2, ks, mus, 'rs-','LineWidth',1.8,'MarkerFaceColor','r'); hold on;
yline(ax2, 0, 'k--'); hold off;
grid(ax2,'on'); box(ax2,'on'); set(ax2,'XTick',ks);
xlabel(ax2,'k  (periods; 0 = constant)'); ylabel('max Re eig');
title(ax2,'closed-loop spectrum under kernel mismatch');
print(fig, fullfile(figdir,'fig_freq_gammastar.png'),'-dpng','-r300');
fprintf('\n[图] %s\n', fullfile(figdir,'fig_freq_gammastar.png'));
fprintf('==== 结束 ====\n');
