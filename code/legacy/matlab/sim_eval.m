function [t90, info] = sim_eval(b, k, ph, a, opts)
%SIM_EVAL 在 (b,k,ph) 上跑一次闭环仿真，返回 t90（超时或发散记 Inf）。
%
%   t90 = sim_eval(b,k,ph,a)                 用默认档：N=100, T=1.5 s, dt=1e-3
%   t90 = sim_eval(b,k,ph,a,struct('T',4))   验证档
%
%   与 sim_closedloop 的约定一致：冻结自适应(gamma=0)、核由标称均值 a 构造、
%   初值 u0=sin(pi x) 且与边界条件兼容。
if nargin < 5, opts = struct(); end
N  = getopt(opts,'N',100);
T  = getopt(opts,'T',1.5);
dt = getopt(opts,'dt',1e-3);
lamf = @(x) lam_profile(a, b, k, ph, x);
p = struct('N',N,'T',T,'dt',dt,'lam',lamf,'u0',@(x) sin(pi*x),'gamma',0, ...
           'lamhat0',a,'Lproj',60,'compatU',true,'recordEvery',0,'updateEvery',1);
o = sim_closedloop(p);
if o.diverged || isnan(o.t90)
    t90 = Inf;
else
    t90 = o.t90;
end
info = struct('Umax',o.Umax,'diverged',o.diverged,'t90raw',o.t90);
end

function v = getopt(s, name, default)
if isfield(s, name) && ~isempty(s.(name)), v = s.(name); else, v = default; end
end
