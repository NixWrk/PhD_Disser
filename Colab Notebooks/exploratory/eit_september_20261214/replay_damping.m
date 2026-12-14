function replay_damping()
% Replay all eight trials of the first rejected update for the 06 reference.
% The exact derivative is a local diagnostic. It never replaces a published fit.
x=load('state_frc.mat'); f=x.f;
assert(~f.converged && isequal(f.sigma0,f.sigma));
d=load('bench06.mat','op');
v=f.V_pred; y=x.y; free=~f.fixed; s=f.sigma;
r=(y-v)./abs(v);
J=(f.S(:,free)./abs(v)).*s(free).';
D=(y./v).*J;
records=zeros(16,6);
for method=1:2
    if method==1, A=J; else, A=D; end
    H=A.'*A; g=A.'*r;
    for k=1:8
        mu=.001*5^(k-1);
        step=(H+mu*diag(diag(H)))\g;
        s2=s; s2(free)=s(free).*exp(step);
        [~,v2]=replay_sensitivity(d.op,[],s2);
        val=norm((y-v2)./abs(v2));
        records(8*(method-1)+k,:)=[method,k,mu,norm(r),val,100*norm(y-v2)/norm(y)];
    end
end
assert(all(records(1:8,5)>=records(1:8,4)));
T=array2table(records,'VariableNames',{'derivative','trial','mu','start_weighted_norm','end_weighted_norm','plain_pct'});
writetable(T,'damping.csv');disp(T)
end
