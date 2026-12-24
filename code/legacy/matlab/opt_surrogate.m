function R = opt_surrogate(a, B, opts)
%OPT_SURROGATE 本项目方法：LHS 初始设计 -> GP(log t90，谱作均值) + 约束 EI -> 序贯加样本。
%
%   R = opt_surrogate(20, 60)
%   R = opt_surrogate(20, 60, struct('usePrior',false))   消融：常数均值（无物理先验）
%   R = opt_surrogate(20, 60, struct('seed',3,'nInit',12))
%
%   决策空间 b in [0,12], k in [1,4], phi in [0,2pi)；目标 t90（Inf = 右删失/发散）。
%   GP 建在 log t90 上，物理均值 m(x)=log(ln10/|mu(x)|) 通过"去趋势"接入：
%       训练 y - m  ->  predict(gp) + m
%   发散点用 logistic 分类器给"可行概率"，采集函数 = EI * Pr(valid)。
if nargin < 3, opts = struct(); end
usePrior = getopt(opts,'usePrior',true);
nInit    = getopt(opts,'nInit',12);
Nfid     = getopt(opts,'N',100);
Tfid     = getopt(opts,'T',1.5);
dtfid    = getopt(opts,'dt',1e-3);
nPool    = getopt(opts,'nPool',400);
seed     = getopt(opts,'seed',1);
rng(seed);

lb = [0 1 0]; ub = [12 4 2*pi];
[~, cvec] = spec_mu(0, 2, 0, a, Nfid);

% ---------- 候选池 + 谱（粗模型，10 ms，不算预算） ----------
Xpool = lb + (ub-lb).*lhsdesign(nPool, 3, 'criterion', 'maximin');
MUpool = zeros(nPool,1);
for i = 1:nPool
    MUpool(i) = spec_mu(Xpool(i,1), Xpool(i,2), Xpool(i,3), a, Nfid, cvec);
end
priorPool = log(max(log(10)./abs(MUpool), eps));
priorPool(MUpool >= 0) = NaN;          % 不稳定：粗模型不提供信息

% ---------- 初始设计 ----------
X = nan(B,3); F = nan(B,1); idxHist = nan(B,1);
% 初始设计：一半按粗模型排序（利用物理趋势），一半按 maximin 分散（防止被
% 先验的系统性偏差带偏 —— 实测谱在 k=0.75 与 k=1 处排序会反转）。
if usePrior
    nPrior = ceil(nInit/2);
    score  = priorPool; score(isnan(score)) = inf;
    [~, ord] = sort(score);
    picked = [];
    for i = 1:numel(ord)
        cand = ord(i);
        if isempty(picked) || min(vecnorm(Xpool(picked,:)-Xpool(cand,:),2,2)) > 1.0
            picked(end+1) = cand; %#ok<AGROW>
            if numel(picked) >= nPrior, break; end
        end
    end
    rest = setdiff(1:nPool, picked);
    picked2 = [];
    for i = 1:numel(rest)                      % maximin 补点
        cand = rest(i);
        d = min(vecnorm(Xpool([picked, picked2],:)-Xpool(cand,:),2,2));
        if isempty(picked2) || d > 0.9
            picked2(end+1) = cand; %#ok<AGROW>
            if numel(picked) + numel(picked2) >= nInit, break; end
        end
    end
    use = [picked, picked2];
else
    use = randperm(nPool, nInit);
end
for i = 1:numel(use)
    X(i,:) = Xpool(use(i),:); idxHist(i) = use(i);
    F(i) = sim_eval(X(i,1), X(i,2), X(i,3), a, struct('N',Nfid,'T',Tfid,'dt',dtfid));
end
nUsed = numel(use);
bestSoFar = nan(B,1);
cur = min(F(1:nUsed));
bestSoFar(1:nUsed) = cur;
bestSoFar(nUsed+1:end) = cur;

% ---------- 序贯 ----------
for it = (nUsed+1):B
    Xtr = X(1:it-1,:); ytr = log(F(1:it-1)); ok = isfinite(ytr);
    if nnz(ok) < 4
        % 可行点太少：退回粗模型挑（保底，不让循环卡死）
        [~, j] = min(priorPool + 1e-6*randn(nPool,1));
        X(it,:) = Xpool(j,:); idxHist(it) = j;
    else
        idxTr = idxHist(1:it-1);
        mTr   = priorPool(idxTr(ok));  mTr(isnan(mTr)) = mean(priorPool(~isnan(priorPool)));
        if usePrior
            gp = fitrgp(Xtr(ok,:), ytr(ok)-mTr, 'KernelFunction','ardsquaredexponential', ...
                        'Standardize', false);
        else
            gp = fitrgp(Xtr(ok,:), ytr(ok), 'KernelFunction','ardsquaredexponential', ...
                        'Standardize', false);
        end
        priorZ = priorPool; priorZ(isnan(priorZ)) = mean(priorPool(~isnan(priorPool)));
        [gpMean, gpStd] = predict_fun(gp, Xpool, priorZ, usePrior);
        % 可行概率（logistic）
        if nnz(ok) < numel(ok)
            ws = warning('off','stats:glmfit:PerfectSeparation');
            gm = fitglm(Xtr, double(ok), 'Distribution','binomial');
            warning(ws);
            pv = predict(gm, Xpool);
        else
            pv = ones(nPool,1);
        end
        fbest = min(ytr(ok));
        z  = (fbest - gpMean)./max(gpStd,1e-6);
        EI = (fbest - gpMean).*normcdf(z) + max(gpStd,1e-6).*normpdf(z);
        EI = EI .* pv;
        for i = 1:it-1                                   % 去掉已评估过的池点
            EI(vecnorm(Xpool - X(i,:),2,2) < 1e-9) = -inf;
        end
        [~, j] = max(EI);
        X(it,:) = Xpool(j,:); idxHist(it) = j;
    end
    F(it) = sim_eval(X(it,1), X(it,2), X(it,3), a, struct('N',Nfid,'T',Tfid,'dt',dtfid));
    cur = min([cur, F(it)]);
    bestSoFar(it) = cur;
end

[fb, ib] = min(F);
R = struct('a',a,'B',B,'X',X,'F',F,'bestSoFar',bestSoFar,'usePrior',usePrior, ...
           'bestX',X(ib,:),'bestF',fb,'nEval',B,'idxHist',idxHist);
end

% ---------------- helpers ----------------
function m = prior_of(X, a, N, cvec, usePrior)
if ~usePrior, m = zeros(size(X,1),1); return; end
m = zeros(size(X,1),1);
for i = 1:size(X,1)
    mu = spec_mu(X(i,1), X(i,2), X(i,3), a, N, cvec);
    m(i) = log(max(log(10)/abs(mu), eps));
end
end

function [mz, sz] = predict_fun(gp, Z, priorZ, usePrior)
[mu, s] = predict(gp, Z);
if usePrior, mz = mu + priorZ; else, mz = mu; end   % 加回物理趋势
sz = s;
end

function v = getopt(s, name, default)
if isfield(s, name) && ~isempty(s.(name)), v = s.(name); else, v = default; end
end
