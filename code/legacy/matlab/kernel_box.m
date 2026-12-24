function [G, xi, eta] = kernel_box(lam, N, scheme)
%KERNEL_BOX  用箱式(box)格式在特征坐标下求解反步增益核 PDE。
%
%   被控对象:  u_t = u_xx + lam(x) u,  u(0)=0, u(1)=U(t)
%   增益核   :  k_xx - k_yy = lam(y) k,   0 <= y <= x <= 1
%               k(x,0) = 0,   k(x,x) = -1/2 * int_0^x lam(y) dy
%
%   特征坐标 xi = x+y, eta = x-y 把 PDE 化为
%               G_xi eta = (1/4) lam((xi-eta)/2) G ,  G(xi,eta) = k(x,y)
%   域为 0 <= eta <= xi <= 2-eta。
%
%   用法
%     [G, xi, eta] = kernel_box(lam, N);            % h = 1/N，默认 'box4'（二阶）
%     [G, xi, eta] = kernel_box(lam, N, 'box1');    % 简化二阶（四点平均用箱中心 λ）
%
%   输入
%     lam : 常数标量 | 长度 N+1 的向量（在 x_j = j/N, j=0..N 上的值）| 函数句柄
%     N   : 网格档数, h = 1/N（xi 方向 2N 格, eta 方向 N 格）
%
%   输出（G 在 (xi,eta) 格点上）：
%     G(i+1,k+1) = k 在 xi_i = i*h, eta_k = k*h 处的值
%     xi  = (2N+1)x1, eta = (N+1)x1
%
%   *** 零插值误差的使用方式 ***
%   令查询网格与核网格同间距 h：x_j = j*h, y_l = l*h，则
%       k(x_j, y_l) = G(j+l+1, j-l+1)        % j >= l
%       k(y_l, x_j) = G(l+j+1, l-j+1)        % l >= j
%       k(1,   y_l) = G(N+l+1, N-l+1)        % x = 1 = N*h
%   都精确落在格点上，无需插值（见 sim_closedloop.m）。
%
%   离散（二阶，O(h^2)）：每个箱 [xi_{i-1},xi_i] x [eta_{k-1},eta_k] 上积分 PDE，
%   G_xi eta 用四点差分、右端用四点平均；默认 'box4' 让四点各取各自角点处的 lam，
%   'box1' 则统一用箱中心 lam。同一反对角线 s = i+k 上的点互相独立，故按 s 推进向量化。

if nargin < 3 || isempty(scheme), scheme = 'box4'; end

h = 1/N;

% ---- 统一成"半格点值"lamhalf：lamhalf(k+1) = lam(k*h/2), k = 0..2N
if isnumeric(lam) && isscalar(lam)
    lamhalf = lam * ones(2*N+1, 1);
elseif isnumeric(lam)
    lam = lam(:);
    assert(numel(lam) == N+1, 'kernel_box: 向量 lam 的长度必须是 N+1');
    lamhalf = zeros(2*N+1, 1);
    lamhalf(1:2:end) = lam;                                  % x = j*h
    lamhalf(2:2:end) = 0.5*(lam(1:end-1) + lam(2:end));      % x = (j+1/2)*h
else
    lamhalf = lam((0:2*N).' * h / 2);
    lamhalf = lamhalf(:);
end

xi  = (0:2*N).' * h;
eta = (0:N).'   * h;

G = zeros(2*N+1, N+1);

% ---- 边界 eta = 0（即 x = y）:  k(x,x) = -1/2 int_0^x lam
%   为与参考实现（_char_diag_and_lambda）逐点一致，
%   先在粗网格 x_j = j h 上累积梯形积分，再取半格点值（奇点取相邻两点平均）。
lamN  = lamhalf(1:2:end);                                   % lam(x_j), j=0..N
integ = [0; cumsum(0.5*(lamN(1:end-1) + lamN(2:end))*h)];    % integ(j+1) = ∫_0^{x_j}
diagv = zeros(2*N+1, 1);
diagv(1:2:end) = integ;                                     % m = 2i
diagv(2:2:end) = 0.5*(integ(1:end-1) + integ(2:end));       % m = 2i+1
G(:,1) = -0.5 * diagv;

% ---- 边界 y = 0（即 eta = xi, i=k<=N）:  k = 0
for k = 0:N
    G(k+1, k+1) = 0;
end

% ---- 反对角线推进（线性索引: 元素 (r,c) -> r + (c-1)*stride, r=i+1, c=k+1）
%   scheme = 'box4'（默认，二阶）：箱式格式右端用**四个角点各自的 y 处 λ**
%       A(1 - c0*lam_m) = P - G3 + c0*( lam_m*G3 + lam_{m+1}*G(i,k-1) + lam_{m-1}*G(i-1,k) )
%     （与参考实现 controller_kernel_solver_box 同一个格式）
%   scheme = 'box1'（二阶，简化）：四点平均统一用箱中心值 lam_m
%       A(1-c) = P(1+c) - G3,  c = c0*lam_m
%   λ 常数时两者完全相同；λ 变化快时 box4 更准（见 main_check_kernel.m 的对比）。
stride = 2*N+1;
c0 = h^2/16;
for s = 2:2*N                          % s = i + k
    kmax = min(floor((s-1)/2), N);     % 需 k <= i-1 且 k <= N
    if kmax < 1, continue; end
    kk = (1:kmax).';
    ii = s - kk;                       % 自动满足 1 <= ii <= 2N-1
    m  = ii - kk;                      % 箱四角对应的 y 索引（y = m*h/2），m >= 1

    idx  = (ii+1) +  kk   *stride;     % G(i,k)   <- 待求
    idx1 =  ii    +  kk   *stride;     % G(i-1,k)
    idx2 = (ii+1) + (kk-1)*stride;     % G(i,k-1)
    idx3 =  ii    + (kk-1)*stride;     % G(i-1,k-1)

    P  = G(idx1) + G(idx2);
    G3 = G(idx3);

    if strcmpi(scheme, 'box4')
        lam_m  = lamhalf(m+1);         % (i,k)   与 (i-1,k-1) 的 y 相同
        lam_ip = lamhalf(m+2);         % (i,k-1) 处 y = (m+1)h/2
        lam_im = lamhalf(m);           % (i-1,k) 处 y = (m-1)h/2
        rhs = P - G3 + c0*(lam_m.*G3 + lam_ip.*G(idx2) + lam_im.*G(idx1));
        G(idx) = rhs ./ (1 - c0*lam_m);
    else
        c = c0*lamhalf(m+1);
        G(idx) = P .* (1+c) ./ (1-c) - G3;
    end
end

end
