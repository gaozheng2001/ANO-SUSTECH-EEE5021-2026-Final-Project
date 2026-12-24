%% main_fidelity_probe.m — 保真度探针：网格阶 N 与核重解周期 M 的代价/收益
%
%   问题（约束单目标，见 docs/系统定义与问题建模.md §10）：
%       min  在线计算负载  s.t.  t90 <= tau, 闭环稳定, max|U| <= Umax
%   本脚本只做第一步（固定控制参数，扫保真度档位）：
%       N  in {25,50,100,200}      % plant 与核同网格（零插值），故 N 同时决定两者精度
%       M  in {1,2,5,10}           % 核重解周期（每 M 步重解一次）
%   记录 t90 / E / max|U| / λ̂ 漂移 / 是否收敛 / 操作计数 / 实测墙钟。
%
%   操作计数（每步，除常数因子）：
%       plant 三对角 O(N)  +  w 变换与更新律两次 N×N 乘 O(2N²)  +  核求解 O(2N²)/M
%     => cost_per_step ≈ (N+1) + 2(N+1)^2 + (2N+1)(N+1)/M ，总 cost = nt * cost_per_step
%   （用操作计数而非墙钟作为 "计算负载"，避免被 MATLAB 循环开销污染结论；墙钟仅作参考）

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here, '..', 'figures');
if ~exist(figdir, 'dir'), mkdir(figdir); end
logf = fullfile(here, 'main_fidelity_probe.txt');
if exist(logf, 'file'), delete(logf); end
diary(logf);

lam0 = 20; dl = 8;
lamf = @(x) lam0 + dl*cos(pi*x);
lh   = @(x) 22 + 8*cos(pi*x);       % 估计初值（形状正确、幅值略低）
u0f  = @(x) sin(pi*x);
Tsim = 1.5; dt = 1e-3; Lproj = 60; gamma = 1;
nt   = round(Tsim/dt);

Nlist = [25 50 100 200];
Mlist = [1 2 5 10];

fprintf('==== 保真度探针：lam(x)=%g+%gcos(pi x)，lamhat0=22+8cos，gamma=%g，T=%.1f，dt=%.0e ====\n', ...
        lam0, dl, gamma, Tsim, dt);
fprintf('注：N 同时决定 plant 与核的网格（零插值）；M = 核重解周期\n\n');
fprintf('%4s %4s %9s %11s %9s %9s %10s %12s %8s\n', ...
        'N','M','t90','E','max|U|','drift','cost','wall(s)','conv');
fprintf('%s\n', repmat('-',1,92));

res = struct('N',{},'M',{},'t90',{},'E',{},'Umax',{},'drift',{},'cost',{},'wall',{},'conv',{});
for N = Nlist
    for M = Mlist
        p = struct('N',N,'T',Tsim,'dt',dt,'lam',lamf,'u0',u0f,'gamma',gamma, ...
                   'lamhat0',lh,'Lproj',Lproj,'compatU',true,'recordEvery',0, ...
                   'updateEvery',M);
        tic; o = sim_closedloop(p); tw = toc;
        cost = nt * ((N+1) + 2*(N+1)^2 + (2*N+1)*(N+1)/M);
        fprintf('%4d %4d %9s %11.3e %9.3f %9.3f %10.3e %12.2f %8d\n', ...
                N, M, num2str(o.t90,'%.3f'), o.E, o.Umax, o.ldiff(end), cost, tw, o.converged);
        res(end+1) = struct('N',N,'M',M,'t90',o.t90,'E',o.E,'Umax',o.Umax, ...
                            'drift',o.ldiff(end),'cost',cost,'wall',tw,'conv',o.converged);
    end
end
fprintf('%s\n', repmat('-',1,92));

% ---- 参照：最细档（N=200, M=1）当作"真值裁判"
ref = res([res.N]==200 & [res.M]==1);
fprintf('\n参照（真值裁判）：N=200, M=1 -> t90=%.4f, E=%.3e, drift=%.3f\n', ref.t90, ref.E, ref.drift);
for tau_mul = [1.0 1.2 1.5]
    tau = tau_mul*ref.t90;
    ok  = [res.conv] & ([res.t90] <= tau);
    if any(ok)
        c = [res(ok).cost];  i = find(ok);  [cmin, j] = min(c);
        best = res(i(j));
        fprintf('tau=%.2fx 参照(%.3f s)：最小代价 = %.3e 于 N=%d,M=%d（t90=%.3f, 相对参照 %+.1f%%）\n', ...
                tau_mul, tau, cmin, best.N, best.M, best.t90, 100*(best.t90/ref.t90-1));
    else
        fprintf('tau=%.2fx 参照(%.3f s)：无可行档位\n', tau_mul, tau);
    end
end

% ---- 图：代价 vs t90
fig = figure('Position',[80 80 1180 470],'Color','w');
set(fig,'DefaultAxesFontSize',13,'DefaultTextFontSize',13);
ax = subplot(1,2,1);
cls = lines(numel(Nlist));
for k = 1:numel(Nlist)
    sel = ([res.N]==Nlist(k)) & [res.conv];
    lg = loglog(ax, [res(sel).t90], [res(sel).cost], 'o-', 'Color', cls(k,:), ...
                'LineWidth',1.6,'MarkerFaceColor',cls(k,:),'MarkerSize',7);
    hold(ax,'on');
end
bad = ~[res.conv];
if any(bad)
    loglog(ax, [res(bad).t90], [res(bad).cost], 'kx', 'MarkerSize',9, 'LineWidth',1.4);
    hold(ax,'on');
end
set(ax,'XScale','log','YScale','log'); grid(ax,'on'); box(ax,'on');
xlabel(ax,'t_{90}  (s)'); ylabel(ax,'operation count  (arb. unit)');
title(ax,'cost vs convergence time (curves = same N, points = M)');
lgd = legend(ax,[arrayfun(@(n) sprintf('N=%d',n), Nlist, 'UniformOutput',false), ...
                 {'not converged'}]);
lgd.FontSize = 10; lgd.Location = 'southwest';

ax2 = subplot(1,2,2);
sel = ([res.M]==1);
t90_N = [res(sel).t90]; cst_N = [res(sel).cost]; Ns = [res(sel).N];
semilogx(ax2, Ns, t90_N, 'bo-','LineWidth',1.8,'MarkerFaceColor','b');
hold(ax2,'on');
yline(ax2, ref.t90, 'k--', 'N=200 reference', 'FontSize',10);
hold(ax2,'off'); grid(ax2,'on'); box(ax2,'on');
set(ax2,'XTick',Nlist);
xlabel(ax2,'N  (grid order)'); ylabel(ax2,'t_{90} (s)');
title(ax2,'fidelity vs reported performance (M=1)');
print(fig, fullfile(figdir,'fig_fidelity_probe.png'), '-dpng','-r300');
fprintf('\n[图] %s\n', fullfile(figdir,'fig_fidelity_probe.png'));
fprintf('==== 结束 ====\n');
