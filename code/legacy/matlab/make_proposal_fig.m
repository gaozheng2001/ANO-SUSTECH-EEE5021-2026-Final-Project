%% make_proposal_fig.m — proposal 用的 teaser 图
%   同一均值 a=20、同一落差 b=8，只改周期数 k：λ(x) 的形状 → 闭环收敛速度
%   左：λ(x)；右：‖u(·,t)‖ 衰减（含 t90 与闭环主特征值标注）
%   输出：report/proposal/fig-teaser.png（300 dpi，宽约 9 cm，供一页 proposal 用）

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
out  = fullfile(here, '..', 'report', 'proposal', 'fig-teaser.png');

N = 100; h = 1/N; a0 = 20; b = 8; lh0 = 20;
xj = (0:N).'/N;
wq = h*ones(N+1,1); wq(1) = h/2; wq(end) = h/2; l = (0:N).';
% λ̂0 = 20 常数的核（控制器只知道平均水平）
Gl = kernel_box(lh0, N);
k1 = Gl((N+l+1) + (N-l)*(2*N+1));
den0 = 1 - wq(N+1)*k1(N+1);
cvec = (wq(2:N).*k1(2:N))/den0;

ks = [1 2 4];
cols = [0.85 0.33 0.10; 0.00 0.45 0.74; 0.47 0.67 0.19];
lab = cell(1,3);
mus = zeros(1,3); t90v = nan(1,3); nus = cell(1,3); ts = cell(1,3);

for i = 1:numel(ks)
    k = ks(i);
    lamf = @(x) lam_profile(a0, b, k, 0, x);   % integer k: identical to a0 + b*sin
    % 闭环谱（用固定先验 λ̂0 的核）
    m = N-1;
    A = spdiags([ones(m,1)/h^2, (-2/h^2 + lamf(xj(2:N))), ones(m,1)/h^2], -1:1, m, m);
    A(m,:) = A(m,:) + (1/h^2)*cvec.';
    mus(i) = max(real(eig(full(A))));
    % 闭环（γ=0：核冻结在先验上，对应“控制器不知道形状”）
    p = struct('N',N,'T',3.2,'dt',1e-3,'lam',lamf,'u0',@(x) sin(pi*x),'gamma',0, ...
               'lamhat0',lh0,'Lproj',60,'compatU',true,'recordEvery',0,'updateEvery',1);
    o = sim_closedloop(p);
    t90v(i) = o.t90;  nus{i} = o.nu;  ts{i} = o.t;
    if isnan(o.t90)
        lab{i} = sprintf('k=%d: >%.1f s  (\\mu_1=%.1f)', k, 3.2, mus(i));
    else
        lab{i} = sprintf('k=%d: t_{90}=%.2f s  (\\mu_1=%.1f)', k, o.t90, mus(i));
    end
end

fig = figure('Units','centimeters','Position',[2 2 17 4.4],'Color','w');
set(fig,'DefaultAxesFontSize',8,'DefaultTextFontSize',8,'DefaultLineLineWidth',1.3);

ax1 = subplot(1,2,1);
for i = 1:numel(ks)
    plot(ax1, xj, a0 + b*sin(2*pi*ks(i)*xj), '-', 'Color', cols(i,:)); hold(ax1,'on');
end
plot(ax1, [0 1], [a0 a0], 'k:', 'LineWidth', 0.8);
hold(ax1,'off'); grid(ax1,'on'); box(ax1,'on');
xlim(ax1,[0 1]); ylim(ax1,[a0-b-2 a0+b+2]);
xlabel(ax1,'x'); ylabel(ax1,'\lambda(x)');
title(ax1,'\lambda(x)=a+b sin(2\pi k x),  a=20,  b=8','FontWeight','normal');
lgd = legend(ax1, {'k=1','k=2','k=4','mean'}); lgd.FontSize = 7; lgd.Location = 'southeast';

ax2 = subplot(1,2,2);
for i = 1:numel(ks)
    semilogy(ax2, ts{i}, nus{i}, '-', 'Color', cols(i,:)); hold(ax2,'on');
end
yl = ylim(ax2);
yline(ax2, 0.1*nus{1}(1), 'k--', 'LineWidth', 0.9);
text(ax2, 3.1, 0.1*nus{1}(1)*0.25, '10% of ||u_0||', 'FontSize', 7, 'HorizontalAlignment','right');
ylim(ax2, [1e-7 3]); xlim(ax2, [0 3.2]);
set(ax2,'YScale','log'); hold(ax2,'off'); grid(ax2,'on'); box(ax2,'on');
xlabel(ax2,'t  (s)'); ylabel(ax2,'||u(\cdot,t)||_{L^2}');
title(ax2,'closed-loop decay, adaptation frozen (\gamma=0), phase \phi=0','FontWeight','normal');
lgd2 = legend(ax2, lab); lgd2.FontSize = 7; lgd2.Location = 'southeast';

print(fig, out, '-dpng', '-r300');
fprintf('[图] %s\n', out);
fprintf('谱: k=%d %.2f | k=%d %.2f | k=%d %.2f\n', ks(1), mus(1), ks(2), mus(2), ks(3), mus(3));
fprintf('t90: k=1 %s | k=2 %.4f | k=4 %.4f\n', num2str(t90v(1)), t90v(2), t90v(3));
