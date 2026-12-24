function lam = lam_profile(a, b, k, ph, x)
%LAM_PROFILE Spatially varying reaction rate with zero-mean re-offsetting.
%
%   raw(x) = a + b*sin(2*pi*k*x + ph)
%
%   For non-integer k,  integral_0^1 sin(2*pi*k*x+ph) dx = I(k,ph) ~= 0, so the raw
%   form has mean a + b*I and would violate the constraint  integral(lambda) dx = a.
%   Shift the whole profile by b*I:
%
%       lambda(x) = (a - b*I) + b*sin(2*pi*k*x + ph),
%       I = (cos(ph) - cos(2*pi*k + ph)) / (2*pi*k)
%
%   For integer k, I = 0 and this reduces to the plain form (the k = 1,2,4 figure is
%   unaffected). Bound: |I| <= 1/(pi*k) <= 1/pi for k >= 1, so |b*I| <= 0.318*b;
%   with b <= 12 the shift is <= 3.8 and lambda_min >= a - 4.2 > 0 for a >= 5.
assert(k > 0, 'k must be positive');
if nargin < 4 || isempty(ph), ph = 0; end
I = (cos(ph) - cos(2*pi*k + ph)) / (2*pi*k);
lam = (a - b*I) + b*sin(2*pi*k*x + ph);
end
