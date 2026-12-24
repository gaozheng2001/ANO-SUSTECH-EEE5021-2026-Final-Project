%% main_midterm_exp.m — 中期主实验：代理优化 vs 基线（等预算），并对网格真最优
%  输出：../../report/midterm/exp_results.mat + 打印汇总表
clear; clc;
outdir = '../../report/midterm';
if ~exist(outdir,'dir'), mkdir(outdir); end
logf = fullfile(outdir,'main_midterm_exp.txt');
if exist(logf,'file'), delete(logf); end
diary(logf); cleanup = onCleanup(@() diary('off')); %#ok<NASGU>

a = 20; B = 60; seeds = 1:5;
MV = {'surrogate_prior','surrogate_noprior','lhs','random'};
BS = nan(B, numel(MV), numel(seeds));
BEST = nan(numel(MV), numel(seeds));
XBest = nan(numel(MV), 3, numel(seeds));
WALL = nan(numel(MV), numel(seeds));

fprintf('=== 中期主实验：a=%g, B=%d, seeds=%d ===\n', a, B, numel(seeds));
for im = 1:numel(MV)
    for is = 1:numel(seeds)
        sd = seeds(is); t0 = tic;
        switch MV{im}
            case 'surrogate_prior'
                R = opt_surrogate(a, B, struct('seed',sd,'nPool',300,'nInit',10));
            case 'surrogate_noprior'
                R = opt_surrogate(a, B, struct('seed',sd,'nPool',300,'nInit',10,'usePrior',false));
            case 'lhs'
                R = opt_lhs_random(a, B, 'lhs', struct('seed',sd));
            case 'random'
                R = opt_lhs_random(a, B, 'random', struct('seed',sd));
        end
        BS(:,im,is) = R.bestSoFar;
        BEST(im,is) = R.bestF; XBest(im,:,is) = R.bestX;
        WALL(im,is) = toc(t0);
        fprintf('%-18s seed%d: best=%.4f  (%.1f s)\n', MV{im}, sd, R.bestF, WALL(im,is));
    end
end

% 网格真最优（若已存在则读，否则跳过）
truthFile = fullfile(outdir,'grid_a20.mat');
if exist(truthFile,'file')
    G = load(truthFile); truth = G.S.best.t90;
    fprintf('\n网格真最优 t90* = %.4f (b=%.2f,k=%.2f,phi=%.2f)\n', truth, G.S.best.b, G.S.best.k, G.S.best.ph);
else
    truth = NaN;
end

% 汇总：中位数 best-so-far 与"达到 1.1*truth 的评估次数"
fprintf('\n=== 汇总（中位/最差）===\n');
fprintf('%-18s %10s %10s %12s\n','method','median','worst','nEval@1.1x');
thr = 1.1*truth;
nHit = nan(numel(MV),1);
for im = 1:numel(MV)
    med = median(BEST(im,:)); wr = max(BEST(im,:));
    if isfinite(thr)
        cnt = zeros(numel(seeds),1);
        for is = 1:numel(seeds)
            idx = find(BS(:,im,is) <= thr, 1, 'first');
            cnt(is) = ifelse_(idx, idx, B+1);
        end
        nHit(im) = median(cnt);
    end
    fprintf('%-18s %10.4f %10.4f %12s\n', MV{im}, med, wr, num2str(nHit(im)));
end

save(fullfile(outdir,'exp_results.mat'),'a','B','seeds','MV','BS','BEST','XBest','WALL','truth','thr','nHit');
fprintf('\n已保存 %s\n', fullfile(outdir,'exp_results.mat'));

function v = ifelse_(idx, a, b)
if isempty(idx), v = b; else, v = a; end
end
