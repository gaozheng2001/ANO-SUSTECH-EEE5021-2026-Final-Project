%% main_fidelity_gammastar.m — 保真度如何移动可行域边界（临界自适应增益）
%
%   动机：main_fidelity_probe 显示"可行域内部"的 t90 对网格阶 N 几乎不敏感（差 1%），
%   所以"min 计算量 s.t. t90<=tau"在内部是平凡的。真正可能敏感的是**可行域边界**：
%   论文 γ*(ε) = (1/4 - 3(1+l̄)ε)/[(1+l̄)²(1+k̄)²] 的分子含核误差 ε ⇒ 网格越粗、ε 越大、
%   允许的 γ 越小。本脚本直接在数值上检验这条链：γ*_sim 是否依赖 N。
%
%   设定：λ = 20+8cos(πx)（真值），λ̂0 = 22+8cos，Λ_proj = 60，T = 1.5 s，dt = 1e-3，M = 1
%   方法：对每个 N，沿 γ 做对数二分（判定 = t90 存在且未发散），得 γ*_sim(N)。

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
logf = fullfile(here, 'main_fidelity_gammastar.txt');
if exist(logf, 'file'), delete(logf); end
diary(logf);

lamf = @(x) 20 + 8*cos(pi*x);
lh   = @(x) 22 + 8*cos(pi*x);
u0f  = @(x) sin(pi*x);
Tsim = 1.5; dt = 1e-3; Lproj = 60; nt = round(Tsim/dt);

Nlist = [25 50 100 200];
fprintf('==== γ*_sim 对网格阶 N 的依赖（λ=20+8cos，λ̂0=22+8cos，M=1）====\n');
fprintf('%5s %12s %14s %12s %12s %12s\n','N','γ*_sim','收敛侧 γ','t90@γ*','cost/步','wall/次(s)');
fprintf('%s\n', repmat('-',1,80));

gstar = nan(size(Nlist));
tt90  = nan(size(Nlist));
walls = nan(size(Nlist));
for k = 1:numel(Nlist)
    N = Nlist(k);
    base = struct('N',N,'T',Tsim,'dt',dt,'lam',lamf,'u0',u0f,'lamhat0',lh, ...
                  'Lproj',Lproj,'compatU',true,'recordEvery',0,'updateEvery',1);
    lo = 1e-2;  hi = 3e2;
    % 端点检查
    p = base; p.gamma = lo; ol = sim_closedloop(p);
    p.gamma = hi;           oh = sim_closedloop(p);
    if ~ol.converged
        fprintf('%5d  端点 γ=%.2g 已不收敛，跳过\n', N, lo);  continue;
    end
    if oh.converged
        fprintf('%5d  端点 γ=%.2g 仍收敛（γ* 超出扫描范围）\n', N, hi); continue;
    end
    for it = 1:16
        mid = sqrt(lo*hi);
        p = base; p.gamma = mid;
        tic; o = sim_closedloop(p); tw = toc;
        if o.converged, lo = mid; tt90(k) = o.t90; else, hi = mid; end
        walls(k) = tw;
        if hi/lo < 1.02, break; end
    end
    gstar(k) = sqrt(lo*hi);
    cost = nt*((N+1) + 2*(N+1)^2 + (2*N+1)*(N+1));
    fprintf('%5d %12.3f %14.3f %12s %12.3e %12.2f\n', N, gstar(k), lo, ...
            num2str(tt90(k),'%.3f'), cost, walls(k));
end
fprintf('%s\n', repmat('-',1,80));

% 参照：用最细档 N=200 当"真实边界"
[~, iref] = max(Nlist);
if ~isnan(gstar(iref))
    fprintf('\n以 N=%d 的 γ*_sim=%.2f 为参照：\n', Nlist(iref), gstar(iref));
    for k = 1:numel(Nlist)
        if isnan(gstar(k)), continue; end
        fprintf('  N=%3d : γ*_sim=%.2f , 相对参照 %+.1f%% , 计算量比 %.2f×\n', ...
                Nlist(k), gstar(k), 100*(gstar(k)/gstar(iref)-1), ...
                (Nlist(k)/Nlist(iref))^2);
    end
end

fig = figure('Position',[80 80 620 450],'Color','w');
set(fig,'DefaultAxesFontSize',13,'DefaultTextFontSize',13);
semilogx(Nlist, gstar, 'bo-','LineWidth',1.8,'MarkerFaceColor','b');
hold on;
semilogx(Nlist, gstar(iref)*ones(size(Nlist)), 'k--','LineWidth',1.0);
hold off; grid on; box on;
set(gca,'XTick',Nlist);
xlabel('N  (grid order, plant and kernel)'); ylabel('\gamma^\star_{sim}');
title('\gamma^\star_{sim} vs fidelity');
legend({'\gamma^\star_{sim}(N)', 'fine-grid reference'}, 'Location','best','FontSize',10);
print(fig, fullfile(figdir,'fig_fidelity_gammastar.png'), '-dpng','-r300');
fprintf('\n[图] %s\n', fullfile(figdir,'fig_fidelity_gammastar.png'));
fprintf('==== 结束 ====\n');
