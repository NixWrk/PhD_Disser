function u=replay_pulse(fit,record,p)
% Same log-conductivity pulse and median of per-beat differences as pulse_compare.
pairs=record.pairs{p}; vv=record.vv;
assert(~isempty(pairs));
dv=vv(:,pairs(:,2))-vv(:,pairs(:,1));
w=1./max(abs(fit.V_pred),eps);
free=~fit.fixed;
J=(w.*fit.S(:,free)).*fit.sigma(free).';
d=w.*dv;
c=pinv(J)*d;
dx=nan(size(fit.sigma)); dx(free)=median(c,2);
u.rho=1./fit.sigma;
u.delta=u.rho.*expm1(-dx);
u.pct=100*expm1(-dx);
u.cycle_delta=-1+exp(-c);
u.n=size(pairs,1);
u.res=100*median(vecnorm(d-J*c)./vecnorm(d));
u.plain=100*median(vecnorm(dv-(J*c)./w)./vecnorm(dv));
v=vv(:,record.st(p):record.sp(p));
noise=sqrt(2)*std(diff(v,2,2),0,2)/sqrt(6);
u.noise=100*norm(w.*noise)/median(vecnorm(d));
u.cond=cond(J);
u.rel=100*median(vecnorm(dv))/norm(fit.V_pred);
u.pos=sum(u.cycle_delta>0,2); u.free=free;
u.p25=prctile(u.cycle_delta,25,2).*u.rho(free);
u.p75=prctile(u.cycle_delta,75,2).*u.rho(free);
end
