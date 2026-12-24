% 同 N 下 CN（不同 M）与显式（CFL）的交叉验证
a=20; b=12; k=1; ph=pi;
lamf = @(x) lam_profile(a,b,k,ph,x);
N = 50; T = 1.0;   % 小规模，显式可跑
fprintf('=== N=%d, T=%g, 真值 b=%g k=%g phi=pi, gamma=1, lamhat0=10 ===\n', N, T, b, k);
fprintf('%10s %8s %10s %10s %10s %8s\n','scheme','M','dt','t90','max|U|','wall(s)');
base = struct('N',N,'T',T,'lam',lamf,'u0',@(x) sin(pi*x),'gamma',1,'lamhat0',10, ...
              'Lproj',50,'compatU',true,'recordEvery',0,'updateEvery',1);
for M = [500 1000 2000 4000]
    p = base; p.dt = T/M; p.scheme = 'cn';
    t0=tic; o = sim_closedloop(p); el=toc(t0);
    fprintf('%10s %8d %10.2e %10.4f %10.3f %8.2f\n','cn',M,p.dt,o.t90,o.Umax,el);
end
p = base; p.dt = T; p.scheme = 'explicit';   % dt 会被 CFL 覆写
t0=tic; o = sim_closedloop(p); el=toc(t0);
fprintf('%10s %8d %10.2e %10.4f %10.3f %8.2f\n','explicit',o.nt,o.dtUsed,o.t90,o.Umax,el);
