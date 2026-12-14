function f=e04_fit(op,y,start,fixed,exact,test_fd,bounds)
% Same damping, objective, stopping rule and positivity as E03, gain fixed at 1.
% bounds (optional) is n by 2, ordered by increasing resistivity.
sigma=start(:); free=~fixed(:); y=y(:);
assert(all(sigma>0) && all(isfinite(sigma)) && all(isfinite(y)));
lo=-inf(size(sigma)); hi=inf(size(sigma));
if nargin>=7 && ~isempty(bounds)
    lo=-log(bounds(:,2)); hi=-log(bounds(:,1));
    sigma(free)=exp(min(hi(free),max(lo(free),log(sigma(free)))));
end
[s,v]=replay_sensitivity(op,[],sigma);
[r,J,D]=system_at(y,v,s,sigma,free);
f.start=sigma; f.fd=[];
if test_fd
    % All free columns, not only the accepted descent direction.
    h=1e-4; idx=find(free); T=zeros(size(D));
    for j=1:length(idx)
        e=zeros(size(sigma)); e(idx(j))=h;
        [~,a]=replay_sensitivity(op,[],sigma.*exp(e));
        [~,b]=replay_sensitivity(op,[],sigma.*exp(-e));
        assert(all(a.*b>0) && all(min(abs(a),abs(b))>eps));
        T(:,j)=((y-b)./abs(b)-(y-a)./abs(a))/(2*h);
    end
    f.fd=[idx(:) (vecnorm(T-D)./vecnorm(T)).' (vecnorm(T-J)./vecnorm(T)).'];
    fprintf('FD exact %.4g old %.4g\n',max(f.fd(:,2)),max(f.fd(:,3)));
    assert(all(f.fd(:,2)<1e-5));
end
mu=1e-3; converged=false; why='iterations'; trial=0;
hist=[norm(r),100*norm(y-v)/norm(y),0,0,(1./sigma).'];
for it=1:40
    if exact, A=D; else, A=J; end
    H=A.'*A; g=A.'*r; accepted=false;
    for tries=1:8
        trial=trial+1;
        B=H+mu*diag(diag(H));
        if rcond(B)<1e-15, why='singular'; break; end
        dx=B\g;
        if any(isfinite(lo(free)) | isfinite(hi(free)))
            dx=box_step(B,g,lo(free)-log(sigma(free)),hi(free)-log(sigma(free)));
            if max(abs(dx))<1e-10 && tries==1
                converged=true; why='projected'; break
            end
        end
        st=sigma; st(free)=st(free).*exp(dx);
        if any(~isfinite(st) | st<=0), mu=mu*5; continue; end
        [s2,v2]=replay_sensitivity(op,[],st);
        [r2,J2,D2]=system_at(y,v2,s2,st,free);
        if norm(r2)<norm(r)
            accepted=true; mu=max(mu/3,1e-9); break
        end
        mu=mu*5;
    end
    if ~accepted
        if strcmp(why,'iterations'), why='rejected'; end
        break
    end
    sigma=st; s=s2; v=v2; r=r2; J=J2; D=D2;
    hist(end+1,:)=[norm(r),100*norm(y-v)/norm(y),max(abs(dx)),tries,(1./sigma).']; %#ok<AGROW>
    if max(abs(dx))<1e-4, converged=true; why='step'; break; end
end
assert(all(diff(hist(:,1))<0) && all(sigma(fixed)==start(fixed)));
f.sigma=sigma; f.fixed=fixed(:); f.S=s; f.V_pred=v; f.y=y;
f.converged=converged; f.stop=why; f.hist=hist; f.trials=trial;
f.condition=cond(D); f.raw_grad=norm(D.'*r,inf); f.obj=norm(r);
f.residual_pct=100*norm(y-v)/norm(y); f.names=op.cm.names;
f.vol=op.cm.volume_m3(:)*1e6; f.exact=exact;
f.bound=abs(log(sigma)-lo)<1e-7 | abs(log(sigma)-hi)<1e-7;
end

function [r,J,D]=system_at(y,v,s,sigma,free)
w=1./max(abs(v),eps); r=w.*(y-v);
J=(w.*s(:,free)).*sigma(free).';
% D = -dr/dlog(sigma). Under a constant epsilon floor the old formula applies.
scale=ones(size(v)); k=abs(v)>eps; scale(k)=y(k)./v(k);
D=scale.*J;
end

function result=box_step(B,g,lower,upper)
% Enumerate the faces of the low-dimensional box. Minimize the damped
% quadratic on each face, choosing the best feasible step.
m=numel(g); best=Inf; result=[];
for k=0:3^m-1
    a=mod(floor(k./(3.^(0:m-1))),3).';
    t=zeros(m,1); t(a==1)=lower(a==1); t(a==2)=upper(a==2);
    u=a==0; if any(~isfinite(t)), continue; end
    if any(u), t(u)=B(u,u)\(g(u)-B(u,~u)*t(~u)); end
    if any(t<lower-1e-12 | t>upper+1e-12), continue; end
    val=.5*t.'*B*t-g.'*t;
    if val<best, best=val; result=t; end
    if k==0, break; end
end
assert(~isempty(result));
end
