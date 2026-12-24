function R = opt_lhs_random(a, B, kind, opts)
%OPT_LHS_RANDOM 两个无模型基线：kind='random'（纯随机）或 'lhs'（拉丁超立方）。
if nargin < 4, opts = struct(); end
if isfield(opts,'seed') && ~isempty(opts.seed), rng(opts.seed); else, rng(1); end
lb = [0 1 0]; ub = [12 4 2*pi];
switch lower(kind)
    case 'random'
        X = lb + (ub-lb).*rand(B,3);
    case 'lhs'
        X = lb + (ub-lb).*lhsdesign(B,3,'criterion','maximin');
    otherwise
        error('kind 只能是 random / lhs');
end
F = nan(B,1);
for i = 1:B
    F(i) = sim_eval(X(i,1), X(i,2), X(i,3), a);
end
bs = nan(B,1); cur = inf;
for i = 1:B
    if isfinite(F(i)), cur = min(cur, F(i)); end
    bs(i) = cur;
end
[fb, ib] = min(F);
R = struct('a',a,'B',B,'X',X,'F',F,'bestSoFar',bs,'bestX',X(ib,:),'bestF',fb,'nEval',B);
end
