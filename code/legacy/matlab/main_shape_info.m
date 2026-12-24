%% main_shape_info.m — k=1 的"不可控"是绝对的，还是因为控制器不知道形状？
%
%   背景：main_shape_probe 显示 λ(x)=20+8sin(2πx)（k=1，单周期）在 λ̂0=20（常数）下不可控，
%   而 k>=2 全部可控。可能的解释有两种，必须分清：
%     (i) 物理上单周期分布就是难控（局部高活性区沿轴很长）；
%     (ii) 仅仅因为控制器不知道形状（λ̂0 是常数），即"信息不足"。
%
%   做法：固定真值 λ(x)=20+8sin(2πx)（k=1），只改控制器拿到的先验 λ̂0：
%     A. 常数 20                     （完全不知形状 —— 已知不可控）
%     B. 真值 20+8sin(2πx)            （完美信息：精确核）
%     C. 相位错 20+8cos(2πx)          （形状对、峰谷错位）
%     D. 幅值半 20+4sin(2πx)          （形状对、幅值低估一半）
%     E. 频率错 20+8sin(4πx)          （幅值对、层数猜成 2）
%   每个先验下再分 γ=0（冻结，纯靠初始核）与 γ=1（自适应参与）。
%
%   注：这组对照同时暴露一个逻辑要点——若 λ(x) 是"工艺设计值"，控制器其实是**知道标称值**的；
%   未知的是实际值相对标称的偏差（老化/批次）。所以本表 B/C/D/E 正是"标称与实际的偏差"的不同形态。

clear; close all; clc;
here = fileparts(mfilename('fullpath'));
logf = fullfile(here, 'main_shape_info.txt');
if exist(logf, 'file'), delete(logf); end
diary(logf);

lamf = @(x) 20 + 8*sin(2*pi*x);          % k=1 真值
u0f  = @(x) sin(pi*x);
Tsim = 1.5; dt = 1e-3; Lproj = 60; N = 200;
xj = (0:N).'/N;
fprintf('==== k=1 真值 λ=20+8sin(2πx)：只改控制器的先验 λ̂0 ====\n');
fprintf('真值：λ∈[%.1f, %.1f]，开环增长率 ≈ max λ - π² = %.2f /s（各先验相同，都与 λ̂0 无关）\n\n', ...
        min(lamf(xj)), max(lamf(xj)), max(lamf(xj)) - pi^2);
fprintf('%6s %-34s %6s %9s %9s %9s %9s\n', 'case','λ̂0(x)','γ','t90','max|U|','drift','conv');
fprintf('%s\n', repmat('-',1,86));

cases = {
  'A', '20  (常数，不知形状)',        @(x) 20 + 0*x;
  'B', '20+8sin(2πx)  (完美信息)',    @(x) 20 + 8*sin(2*pi*x);
  'C', '20+8cos(2πx)  (相位错 π/4)',  @(x) 20 + 8*cos(2*pi*x);
  'D', '20+4sin(2πx)  (幅值半)',      @(x) 20 + 4*sin(2*pi*x);
  'E', '20+8sin(4πx)  (层数猜错)      ', @(x) 20 + 8*sin(4*pi*x);
};
for i = 1:size(cases,1)
    for gamma = [0 1]
        p = struct('N',N,'T',Tsim,'dt',dt,'lam',lamf,'u0',u0f,'gamma',gamma, ...
                   'lamhat0',cases{i,3},'Lproj',Lproj,'compatU',true, ...
                   'recordEvery',0,'updateEvery',1);
        o = sim_closedloop(p);
        fprintf('%6s %-34s %6d %9s %9.3f %9.3f %9d\n', cases{i,1}, cases{i,2}, gamma, ...
                num2str(o.t90,'%.3f'), o.Umax, o.ldiff(end), o.converged);
    end
end
fprintf('%s\n', repmat('-',1,86));
fprintf('（drift = ‖λ̂(T)-λ‖∞；γ=0 时 λ̂ 冻结在先验上，故 drift 即先验误差）\n');
fprintf('==== 结束 ====\n');
