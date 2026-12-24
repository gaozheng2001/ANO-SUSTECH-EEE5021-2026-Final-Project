function [mu, cvec] = spec_mu(b, k, ph, a, N, cvec, lamhat0)
%SPEC_MU 冻结自适应(gamma=0)时的闭环主特征值 max Re mu（物理"粗模型"，一次 eig ~10 ms）。
%
%   [mu, cvec] = spec_mu(b, k, ph, a, N)            首调用：内部算核系数并返回缓存
%   mu         = spec_mu(b, k, ph, a, N, cvec)      复用缓存（批量扫时快很多）
%
%   cvec 是核在 x=1 处由 u(x)=0 边界反解出的系数：u_N = cvec' * u(1:N)，
%   与 sim_closedloop / kernel_box 的约定完全一致（同网格、零插值）。
if nargin < 6 || isempty(cvec)
    if nargin < 7 || isempty(lamhat0), lamhat0 = a; end
    h  = 1/N;
    wq = h*ones(N+1,1); wq(1) = h/2; wq(end) = h/2;
    Gl = kernel_box(lamhat0, N);
    l  = (0:N).';
    k1 = Gl((N+l+1) + (N-l)*(2*N+1));
    cvec = (wq(2:N).*k1(2:N)) / (1 - wq(N+1)*k1(N+1));
end
h = 1/N; m = N-1; xj = (0:N).'/N;
lamv = lam_profile(a, b, k, ph, xj(2:N));
A = spdiags([ones(m,1)/h^2, (-2/h^2 + lamv), ones(m,1)/h^2], -1:1, m, m);
A(m,:) = A(m,:) + (1/h^2)*cvec.';
mu = max(real(eig(full(A))));
end
