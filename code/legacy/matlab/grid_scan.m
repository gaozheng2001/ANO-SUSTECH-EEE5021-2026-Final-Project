function S = grid_scan(a, N, T, dt, bv, kv, phv)
%GRID_SCAN 在 (b,k,phi) 上做密集网格扫描，得到"地面真值"最优与地势图数据。
%   S = grid_scan(a)                      默认 a=20, N=100, T=1.5, dt=1e-3
%   S 字段：b,k,ph (网格), T90 (三维数组), mu (谱), c (粗模型), best* (最优)
if nargin < 1 || isempty(a),  a  = 20; end
if nargin < 2 || isempty(N),  N  = 100; end
if nargin < 3 || isempty(T),  T  = 1.5; end
if nargin < 4 || isempty(dt), dt = 1e-3; end
if nargin < 5 || isempty(bv),  bv  = 0:1:12; end
if nargin < 6 || isempty(kv),  kv  = 1:0.25:4; end
if nargin < 7 || isempty(phv), phv = 0:pi/4:7*pi/4; end

nb = numel(bv); nk = numel(kv); nph = numel(phv);
S = struct('a',a,'N',N,'T',T,'dt',dt,'b',bv,'k',kv,'ph',phv, ...
           'T90',nan(nb,nk,nph),'MU',nan(nb,nk,nph));
[~, cvec] = spec_mu(0, 2, 0, a, N);
fprintf('grid_scan: a=%g, %dx%dx%d = %d 点\n', a, nb,nk,nph, nb*nk*nph);
t0 = tic; n = 0;
for ib = 1:nb
  for ik = 1:nk
    for ip = 1:nph
      b = bv(ib); k = kv(ik); ph = phv(ip);
      S.MU(ib,ik,ip)  = spec_mu(b, k, ph, a, N, cvec);
      S.T90(ib,ik,ip) = sim_eval(b, k, ph, a, struct('N',N,'T',T,'dt',dt));
      n = n + 1;
      if mod(n, 200) == 0
        fprintf('  %d/%d  %.1f s\n', n, nb*nk*nph, toc(t0));
      end
    end
  end
end
% 最优（t90 有限者中最小）
[~, idx] = min(S.T90(:));
[i1,i2,i3] = ind2sub(size(S.T90), idx);
S.best = struct('b',bv(i1),'k',kv(i2),'ph',phv(i3),'t90',S.T90(idx), ...
                'mu',S.MU(idx),'c',log(10)/abs(S.MU(idx)));
S.nEval = nb*nk*nph;
S.wall  = toc(t0);
fprintf('最优: b=%.2f k=%.2f phi=%.3f -> t90=%.4f s (mu=%.3f)\n', ...
        S.best.b, S.best.k, S.best.ph, S.best.t90, S.best.mu);
fprintf('总 %d 次评估, %.1f s (%.3f s/次)\n', S.nEval, S.wall, S.wall/S.nEval);
end
