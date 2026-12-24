%% diag_beta.m — 检验 AMMO 的比例因子 β = f/c 是否稳定
%   Lecture 11 的 AMMO：β(x)=f(x)/c(x)，代理 s_k=β_k·c。若 β 稳定，一阶修正就够用。
%   我们取 c(θ) = ln10/|μ_max(θ)|（谱给出，10 ms），f(θ) = 仿真 t90（1.4 s）。
%   扫 (b,k,φ) 的 24 个点，报告 β = t90_sim / c 的分布。
clear; close all; clc;
N = 100; h = 1/N; a0 = 20; xj = (0:N).'/N;
wq = h*ones(N+1,1); wq(1) = h/2; wq(end) = h/2; m = N-1;
lh0 = 20;   % 控制器先验：只知道均值（与 proposal 设定一致）
Gl = kernel_box(lh0, N); l = (0:N).';
k1 = Gl((N+l+1) + (N-l)*(2*N+1));
cvec = (wq(2:N).*k1(2:N)) / (1 - wq(N+1)*k1(N+1));   % 核定常，只算一次

bs = [4 8 12]; ks = [1.5 2 3 4]; phis = [0 pi/4];
fprintf('真值 λ = %g + b sin(2πk x + φ)，控制器先验 λ̂0 ≡ %g（核定常）\n', a0, lh0);
fprintf('%5s %5s %7s %11s %10s %10s %8s\n','b','k','phi','max Re μ','c=ln10/|μ|','t90','β=t90/c');
fprintf('%s\n', repmat('-',1,64));
B = []; Cs = []; T90s = [];
for b = bs
  for k = ks
    for ph = phis
      lamf = @(x) lam_profile(a0, b, k, ph, x);   % zero-mean re-offset: integral(lambda) dx = a
      A = spdiags([ones(m,1)/h^2, (-2/h^2 + lamf(xj(2:N))), ones(m,1)/h^2], -1:1, m, m);
      A(m,:) = A(m,:) + (1/h^2)*cvec.';
      mu = max(real(eig(full(A))));
      if mu >= 0, fprintf('%5.1f %5.2f %7.2f %11.3f %10s %10s %8s\n', b,k,ph,mu,'-','-','-'); continue; end
      c = log(10)/abs(mu);
      p = struct('N',N,'T',3.0,'dt',1e-3,'lam',lamf,'u0',@(x) sin(pi*x),'gamma',0, ...
                 'lamhat0',lh0,'Lproj',60,'compatU',true,'recordEvery',0,'updateEvery',1);
      o = sim_closedloop(p);
      if isnan(o.t90), fprintf('%5.1f %5.2f %7.2f %11.3f %10.3f %10s %8s\n', b,k,ph,mu,c,'>3','-'); continue; end
      be = o.t90/c; B(end+1) = be; Cs(end+1) = c; T90s(end+1) = o.t90; %#ok<SAGROW>
      fprintf('%5.1f %5.2f %7.2f %11.3f %10.3f %10.3f %8.3f\n', b,k,ph,mu,c,o.t90,be);
    end
  end
end
fprintf('%s\n', repmat('-',1,64));
fprintf('β: 中位 %.3f  范围 [%.3f, %.3f]  均值 %.3f  标准差 %.3f  （n=%d）\n', ...
        median(B), min(B), max(B), mean(B), std(B), numel(B));
fprintf('⇒ β 若集中在 1–1.2，AMMO 的“一阶比例修正”即够用；谱可当 coarse model。\n');

%% 图：谱预测 c = ln10/|mu|  vs  仿真 t90（AMMO 比例因子 beta 的散点证据）
fig = figure('Position',[100 100 460 400]);
loglog(Cs, T90s, 'o', 'MarkerSize', 7, 'MarkerFaceColor', [0.85 0.33 0.10], ...
       'MarkerEdgeColor', 'none'); hold on;
lims = [min([Cs T90s])*0.9, max([Cs T90s])*1.05];
plot(lims, lims, 'k--', 'LineWidth', 0.9);
set(gca, 'XTick', [0.1 0.15 0.2 0.25 0.3], 'YTick', [0.1 0.15 0.2 0.25 0.3]);
xlabel('c = ln10/|\mu_{max}|   (spectrum, 10 ms)');
ylabel('t_{90}   (simulation, 1.4 s)');
title(sprintf('\\beta = t_{90}/c = %.3f \\pm %.3f   (n=%d)', median(B), std(B), numel(B)));
axis([lims lims]); grid on; box on;
outfig = '../../report/proposal/ppt/fig-beta.png';
print(fig, outfig, '-dpng', '-r300');
fprintf('[图] %s\n', outfig);
