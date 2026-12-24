function out = sim_closedloop(p)
%SIM_CLOSEDLOOP  1D 反应扩散对象 + 反步边界控制 + Lyapunov 型参数自适应的闭环仿真。
%
%   被控对象（真值 λ(x) 未知给控制器）:
%       u_t = u_xx + lam(x) u ,  u(0,t)=0 ,  u(1,t)=U(t)
%   控制律与估计器:
%       U(t)      = int_0^1 k(1,y,t) u(y,t) dy
%       lamhat_t  = Proj( gamma * u/(1+||w||^2)
%                         * ( w(x,t) - int_x^1 k(y,x,t) w(y,t) dy ), lamhat )
%       w(x,t)    = u(x,t) - int_0^x k(x,y,t) u(y,t) dy
%   核 k 解自  k_xx - k_yy = lamhat(y) k, k(x,0)=0, k(x,x)=-1/2 int_0^x lamhat
%   （kernel_box.m，箱式格式 O(h^2)），自适应时每个时间步重解。
%
%   数值方案
%     空间: 与核网格同间距 h=1/N（x_j = j h），无插值误差
%     时间: Crank–Nicolson 作用于内部点（矩阵只依赖真值 λ，预先做 Thomas 分解），
%           边界 u_N 由控制律显式给定（u_N^{n+1} = U^n），故时间精度 O(dt)。
%           自适应律对 lamhat 用显式 Euler。
%
%   p 字段（除 N/T/dt/lam/u0 外均可省略）
%     .N       网格数（h = 1/N）
%     .T .dt   时程与步长
%     .lam     真值 λ 的句柄或 (N+1) 向量
%     .u0      初值句柄或 (N+1) 向量（须满足 u0(0)=0）
%     .gamma   自适应增益；0 或缺省 => 关闭自适应（核用 lamhat0 解一次）
%     .lamhat0 λ̂ 初值句柄或向量（默认 = lam，即精确核）
%     .Lproj   投影界（默认 inf；自适应时应给有限值）
%     .scheme   'cn'（默认，Crank–Nicolson 隐式）或 'explicit'（前向 Euler，按 CFL 取 dt）
%     .updateEvery  核重解周期（默认 1；多保真时取 >
%     .recordEvery  轨迹快照周期（默认 0 = 不存）
%
%   out 字段
%     .t .nu .Uhist .t90 .E .Umax .diverged .lamdiff .lamhat .nu0 .record .tsnap
%     nu = ||u(.,t)||_L2（梯形权重）；E = (1/T) int U^2 dt；t90 用最终 ‖u0‖
%     的 10% 判据；diverged = 出现 NaN/Inf 或 max|u| > 1e8。

N  = p.N;  h = 1/N;
T  = p.T;  dt = p.dt;
scheme = 'cn';
if isfield(p,'scheme') && ~isempty(p.scheme), scheme = lower(p.scheme); end
if strcmp(scheme,'explicit')
    % 前向 Euler：CFL 安全步长 dt <= h^2/(2*max lam)（取 0.4 倍保守）
    lamvec = [];
    if isnumeric(p.lam), lamvec = p.lam(:);
    else, lamvec = p.lam((0:N).'/N); end
    dtCFL = 0.4*h^2/max(lamvec);
    dt = min(dt, dtCFL);
end
nt = round(T/dt);

xj  = (0:N).' * h;              % 物理坐标 x_j = j h
lam = eval_on(p.lam, xj);  lam = lam(:);
u   = eval_on(p.u0,  xj);  u   = u(:);
u(1) = 0;

% 梯形积分权重
wq = h*ones(N+1,1);  wq(1) = h/2;  wq(end) = h/2;

% ---- 与该网格对应的核索引（一次预计算）
[J, L] = meshgrid(0:N, 0:N);
idxQ  = (J + L + 1) + max(J - L, 0)*(2*N+1);   % k(x_j,y_l)
maskQ = (J >= L);
idxT  = (J + L + 1) + max(L - J, 0)*(2*N+1);   % k(y_l,x_j)
maskT = (L >= J);
wcoef  = ones(N+1);  wcoef(L == 0 | L == J)  = 0.5;   % 0->x_j 的梯形端点
twcoef = ones(N+1);  twcoef(L == N | L == J) = 0.5;   % x_j->1 的梯形端点
ll   = (0:N).';
idx1 = (N + ll + 1) + (N - ll)*(2*N+1);        % k(1,y_l)

% ---- 估计器设置
adaptive = isfield(p,'gamma') && ~isempty(p.gamma) && p.gamma ~= 0;  % 负值仅用于符号诊断
if isfield(p,'lamhat0') && ~isempty(p.lamhat0)
    lamhat = eval_on(p.lamhat0, xj);  lamhat = lamhat(:);
else
    lamhat = lam;
end
if adaptive && isfield(p,'Lproj') && ~isempty(p.Lproj)
    Lproj = p.Lproj;
else
    Lproj = inf;
end
lamhat = max(min(lamhat, Lproj), -Lproj);

if isfield(p,'updateEvery') && ~isempty(p.updateEvery)
    updateEvery = p.updateEvery;
else
    updateEvery = 1;
end
if isfield(p,'recordEvery') && ~isempty(p.recordEvery)
    recordEvery = p.recordEvery;
else
    recordEvery = 0;
end

% ---- 首次核求解
G = kernel_box(lamhat, N);
[k1, Wmat, Tmat] = kernel_ops(G, idxQ, maskQ, idxT, maskT, ...
                              wcoef, twcoef, idx1, h);

% ---- 可选：把初值改成与边界条件 u(1)=U(0) 兼容
%       u0 := u0 + c*x，由 c = U(u0) = U(base) + c*U(x) 解出 c。
%       只要 U 是线性的，一次就到位（教科书仿真常用此处理，避免 t=0 的边界冲击）。
if isfield(p,'compatU') && ~isempty(p.compatU) && p.compatU
    U0 = wq.'*(k1.*u);
    Ux = wq.'*(k1.*xj);
    c  = U0/(1 - Ux);
    u  = u + c*xj;
    u(1) = 0;
end

% ---- plant 的 Crank–Nicolson（矩阵只依赖真值 lam，Thomas 因子预分解）
a  = dt/2;
m  = N-1;
bd = 1 + a*(2/h^2 - lam(2:N));       % 隐式对角
bu = -a/h^2 * ones(m-1,1);
bl = -a/h^2 * ones(m-1,1);
den = zeros(m,1);  cp = zeros(m,1);
den(1) = bd(1);
if m > 1, cp(1) = bu(1)/den(1); end
for i = 2:m
    den(i) = bd(i) - bl(i-1)*cp(i-1);
    if i < m, cp(i) = bu(i)/den(i); end
end
ed = 1 - a*(2/h^2 - lam(2:N));       % 显式对角
eu =  a/h^2 * ones(m-1,1);
el =  a/h^2 * ones(m-1,1);

% ---- 边界 u(1)=U 的隐式处理（Sherman–Morrison，秩一修正）
%   u_N = sum_l wq_l k1_l u_l  =>  u_N = cvec'*v  （v = u_1..u_{N-1}，u_0=0）
%       cvec_l = wq_l k1_l / (1 - wq_N k1_N)
%   完全隐式的 CN：
%       (A0 - beta*e_m*cvec') v^{n+1} = (I + a*Ad) v^n + beta*(cvec'v^n) e_m,  beta = a/h^2
%   其中 A0 = I - a*Ad 与真值 λ 有关（常数，Thomas 预分解），故每步只需两次 O(N) 回代。
%   （旧版把 u_N 显式化，等于给边界加了一个 ~1/h^2 的显式耦合，N=200 时会失稳。）
v2  = zeros(m,1);                     % v2 = A0^{-1} e_m （常数，预计算）
r2        = zeros(m,1);  r2(end) = 1;
d2        = zeros(m,1);
d2(1)     = r2(1)/den(1);
for i = 2:m
    d2(i) = (r2(i) - bl(i-1)*d2(i-1))/den(i);
end
v2(m) = d2(m);
for i = m-1:-1:1
    v2(i) = d2(i) - cp(i)*v2(i+1);
end
beta  = a/h^2;
cvec  = boundary_coeff(k1, wq, N);    % 依赖 k1，核重解时更新

% ---- 主循环
ns   = nt + 1;
tt   = zeros(ns,1);
nu   = zeros(ns,1);
Uhis = zeros(ns,1);
lmean = zeros(ns,1);      % lamhat 的空间均值（诊断参数漂移）
ldiff = zeros(ns,1);      % max|lamhat - lam|（估计误差）
if recordEvery > 0
    nsnap  = floor(nt/recordEvery) + 1;
    record = zeros(N+1, nsnap);
    tsnap  = zeros(nsnap,1);
    isnap  = 1;
    record(:,1) = u;  tsnap(1) = 0;
else
    record = [];  tsnap = [];  isnap = 0;
end

nu(1)   = sqrt(wq.'*(u.^2));
Uhis(1) = wq.'*(k1.*u);
lmean(1) = mean(lamhat);
ldiff(1) = max(abs(lamhat - lam));
diverged = false;
tdiv     = NaN;

for n = 1:nt
    t      = n*dt;
    Un     = Uhis(n);                 % 控制量用 u^n 计算（边界显式）

    if strcmp(scheme,'explicit')
        % --- 前向 Euler：u_i^{n+1} = u_i + dt*( (u_{i+1}-2u_i+u_{i-1})/h^2 + lam_i u_i )
        un = u;
        u(2:N) = un(2:N) + dt*((un(3:N+1) - 2*un(2:N) + un(1:N-1))/h^2 + lam(2:N).*un(2:N));
        u(N+1) = Un;                     % 边界由控制律给定
        u(1)   = 0;
    else
    % --- CN 推进内部点（边界隐式，见上面的 Sherman–Morrison）
    v   = u(2:N);
    rhs = ed.*v;
    rhs(1:end-1) = rhs(1:end-1) + eu.*v(2:end);
    rhs(2:end)   = rhs(2:end)   + el.*v(1:end-1);
    uNn         = cvec.'*v;                       % u_N^n（显式部分）
    rhs(end)    = rhs(end) + beta*uNn;
    % Thomas 前代/回代：v1 = A0^{-1} rhs
    d = zeros(m,1);
    d(1) = rhs(1)/den(1);
    for i = 2:m
        d(i) = (rhs(i) - bl(i-1)*d(i-1))/den(i);
    end
    v1 = zeros(m,1);
    v1(m) = d(m);
    for i = m-1:-1:1
        v1(i) = d(i) - cp(i)*v1(i+1);
    end
    % Sherman–Morrison 修正：(A0 + U V')^{-1} = ...,  U = e_m, V = -beta*cvec
    v = v1 + v2 * (beta*(cvec.'*v1) / (1 - beta*(cvec.'*v2)));
    u(2:N)  = v;
    u(N+1)  = cvec.'*v;                           % 与代数关系一致
    end                                          % <- 结束 explicit/cn 分支

    % --- 估计器：w 与 lamhat 更新
    if adaptive
        w    = u - Wmat*u;
        nw2  = wq.'*(w.^2);
        phi  = p.gamma * u/(1 + nw2) .* (w - Tmat*w);
        stop = (abs(lamhat) >= Lproj - 1e-12) & (phi.*lamhat > 0);
        phi(stop) = 0;
        lamhat = lamhat + dt*phi;
        lamhat = max(min(lamhat, Lproj), -Lproj);
        if mod(n, updateEvery) == 0
            G = kernel_box(lamhat, N);
            [k1, Wmat, Tmat] = kernel_ops(G, idxQ, maskQ, idxT, maskT, ...
                                          wcoef, twcoef, idx1, h);
            cvec = boundary_coeff(k1, wq, N);
        end
    end

    % --- 记录
    tt(n+1)   = t;
    Uhis(n+1) = wq.'*(k1.*u);
    nu(n+1)   = sqrt(wq.'*(u.^2));
    lmean(n+1) = mean(lamhat);
    ldiff(n+1) = max(abs(lamhat - lam));

    if recordEvery > 0 && mod(n, recordEvery) == 0 && isnap < nsnap
        isnap = isnap + 1;
        record(:, isnap) = u;  tsnap(isnap) = t;
    end

    % --- 发散判据
    if mod(n, 10) == 0
        mx = max(abs(u));
        if ~isfinite(mx) || mx > 1e8 || ~isfinite(nu(n+1))
            diverged = true;  tdiv = t;
            tt = tt(1:n);  nu = nu(1:n);  Uhis = Uhis(1:n);
            lmean = lmean(1:n);  ldiff = ldiff(1:n);
            break;
        end
    end
end

out = struct();
out.t       = tt;
out.nu      = nu;
out.Uhist   = Uhis;
out.nu0     = nu(1);
out.diverged = diverged;
out.tdiv    = tdiv;
out.Umax    = max(abs(Uhis));
if numel(tt) >= 2
    out.E   = trapz(tt, Uhis.^2)/max(tt(end), eps);
else
    out.E   = NaN;      % 发散/首步就终止：tt 只有 1 个点，trapz 会报维度错
end
out.lamhat  = lamhat;
out.lmean   = lmean;
out.ldiff   = ldiff;
out.lamdiff = max(abs(lamhat - lam));
out.record  = record;
out.tsnap   = tsnap;
out.adaptive = adaptive;
out.scheme   = scheme;
out.dtUsed   = dt;
out.nt       = nt;

% --- 收敛时间 t90 = inf{ t : ||u|| <= 0.1 ||u0|| }
thr = 0.1*out.nu0;
k90 = find(nu <= thr, 1, 'first');
if isempty(k90)
    out.t90 = NaN;
else
    out.t90 = tt(k90);
end
if diverged && isnan(out.t90), out.t90 = NaN; end
out.converged = ~diverged && ~isnan(out.t90);

end

% ----------------------------------------------------------------------
function [k1, Wmat, Tmat] = kernel_ops(G, idxQ, maskQ, idxT, maskT, ...
                                       wcoef, twcoef, idx1, h)
% 从 (xi,eta) 网格上的核矩阵抽出闭环所需的三个算子
%   Wmat : w = u - Wmat*u        （正变换，k(x_j,y_l)）
%   Tmat : int_x^1 k(y,x) w dy   （更新律里的转置积分，k(y_l,x_j)）
%   k1   : k(1,y_l)              （控制律权重）
KQ   = G(idxQ) .* maskQ;
KT   = G(idxT) .* maskT;
Wmat = h * (KQ .* wcoef);
Tmat = h * (KT .* twcoef);
k1   = G(idx1);
end

function c = boundary_coeff(k1, wq, N)
%BOUNDARY_COEFF  由控制律 U = sum_l wq_l k1_l u_l 解出 u_N = c'*[u_1..u_{N-1}]
%   u_N(1 - wq_N k1_N) = sum_{l=1}^{N-1} wq_l k1_l u_l
den0 = 1 - wq(N+1)*k1(N+1);
if abs(den0) < 1e-8
    error('sim_closedloop: 边界反馈自洽点 nearby (1 - wq_N k1_N = 0)，请检查 k1/网格');
end
c = (wq(2:N).*k1(2:N)) / den0;
end

function v = eval_on(f, x)
% 允许 标量 / 向量 / 函数句柄 三种输入
if isa(f, 'function_handle')
    v = f(x);
elseif isscalar(f)
    v = f * ones(size(x));
else
    v = reshape(f, size(x));
end
end
