%% main_shape_probe.m — 形状预探：固定幅值、只改频率 k，看核与可控性怎么变
%
%   假设（老师 2026-11-10 提出）：λ(x)=a+b sin(2πk x) 里固定 a,b 只增 k（峰谷更多）时，
%   核函数变小、系统更好控。解析支撑：Goursat 问题的边界数据 k(x,x)=-1/2∫λ，
%   而 ∫_0^x b sin(2πk s)ds = b(1-cos2πkx)/(2πk) ~ b/k ⇒ 高频分量的"有效幅值"按 1/k 衰减。
%
%   本脚本三步：
%   (1) 扫 k = 1..8（a=20,b=8 固定，λ∈[12,28]），记录 ‖k‖∞ 与闭环指标；
%       控制器用 λ̂0 = a（只知道平均活性，不知道形状/频率）—— 与"λ 未知"的设定一致。
%   (2) 对 k=8 做网格收敛（N=100/200/400），把"数值抹平"与"物理抹平"分开；
%   (3) 出图：‖k‖∞ vs k、t90 vs k。

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
logf = fullfile(here, 'main_shape_probe.txt');
if exist(logf, 'file'), delete(logf); end
diary(logf);

a0 = 20; b = 8;                 % λ ∈ [12, 28]
u0f = @(x) sin(pi*x);
Tsim = 1.5; dt = 1e-3; Lproj = 60; gamma = 1;

fprintf('==== 形状预探：λ(x)=%g+%gsin(2πk x)，λ̂0=%g（常数，不知形状），N=200 ====\n', a0, b, a0);
fprintf('%4s %10s %10s %9s %10s %9s %9s %6s\n', ...
        'k','‖k‖∞','‖k(1,·)‖₂','t90','max|U|','E','drift','conv');
fprintf('%s\n', repmat('-',1,78));

N = 200;
ks = [1 2 3 4 6 8];
kn = zeros(numel(ks),1); k2 = zeros(numel(ks),1);
t90v = nan(numel(ks),1); umax = nan(numel(ks),1); Ev = nan(numel(ks),1);
drift = nan(numel(ks),1); okv = false(numel(ks),1);
for i = 1:numel(ks)
    k = ks(i);
    lamf = @(x) a0 + b*sin(2*pi*k*x);
    % 核（用真值 λ 求，评估"核有多大"）
    G = kernel_box(lamf, N);
    l = (0:N).'; h = 1/N;
    k1 = G((N+l+1) + (N-l)*(2*N+1));
    kn(i) = max(abs(G(:)));
    k2(i) = sqrt(h*sum(k1.^2));
    % 闭环（控制器只知道平均活性）
    p = struct('N',N,'T',Tsim,'dt',dt,'lam',lamf,'u0',u0f,'gamma',gamma, ...
               'lamhat0',a0,'Lproj',Lproj,'compatU',true,'recordEvery',0,'updateEvery',1);
    o = sim_closedloop(p);
    t90v(i) = o.t90; umax(i) = o.Umax; Ev(i) = o.E; drift(i) = o.ldiff(end); okv(i) = o.converged;
    fprintf('%4d %10.3f %10.3f %9s %10.3f %9.2e %9.3f %6d\n', k, kn(i), k2(i), ...
            num2str(o.t90,'%.3f'), o.Umax, o.E, o.ldiff(end), o.converged);
end
fprintf('%s\n', repmat('-',1,78));

% ---- (2) 网格收敛：k=8 时把数值抹平与物理抹平分清
fprintf('\n---- 高频 (k=8) 的网格收敛：若 t90 随 N 明显变化 ⇒ 存在数值伪影 ----\n');
lam8 = @(x) a0 + b*sin(2*pi*8*x);
fprintf('%5s %10s %10s %9s %10s\n','N','t90','max|U|','‖k‖∞','conv');
for N2 = [100 200 400]
    G = kernel_box(lam8, N2);
    p = struct('N',N2,'T',Tsim,'dt',dt,'lam',lam8,'u0',u0f,'gamma',gamma, ...
               'lamhat0',a0,'Lproj',Lproj,'compatU',true,'recordEvery',0,'updateEvery',1);
    o = sim_closedloop(p);
    fprintf('%5d %10s %10.3f %9.3f %10d\n', N2, num2str(o.t90,'%.3f'), o.Umax, max(abs(G(:))), o.converged);
end

fig = figure('Position',[80 80 1180 450],'Color','w');
set(fig,'DefaultAxesFontSize',13,'DefaultTextFontSize',13);
ax1 = subplot(1,2,1);
loglog(ax1, ks, kn, 'bo-','LineWidth',1.8,'MarkerFaceColor','b'); hold on;
loglog(ax1, ks, kn(1)./ks, 'k--','LineWidth',1.0); hold off;
grid(ax1,'on'); box(ax1,'on'); set(ax1,'XTick',ks);
xlabel('k  (number of periods)'); ylabel('||k||_\infty');
title(ax1,'kernel magnitude vs frequency');
legend({'||k||_\infty','slope -1 (b/k prediction)'},'Location','southwest','FontSize',10);

ax2 = subplot(1,2,2);
semilogx(ax2, ks, t90v, 'rs-','LineWidth',1.8,'MarkerFaceColor','r'); hold on;
bad = ~okv;
if any(bad)
    semilogx(ax2, ks(bad), 1.3*ones(sum(bad),1), 'kx','MarkerSize',9,'LineWidth',1.4);
end
hold off; grid(ax2,'on'); box(ax2,'on'); set(ax2,'XTick',ks);
xlabel('k  (number of periods)'); ylabel('t_{90} (s)');
title(ax2,'controllability vs frequency (\times = not converged)');
print(fig, fullfile(figdir,'fig_shape_probe.png'),'-dpng','-r300');
fprintf('\n[图] %s\n', fullfile(figdir,'fig_shape_probe.png'));
fprintf('==== 结束 ====\n');
