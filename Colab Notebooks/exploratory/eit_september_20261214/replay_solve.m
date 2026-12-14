function replay_solve()
% A replay of the base branch, conditioned on the two published belt layouts.
replay_setup();
a=load('frames06.mat'); b=load('frames08.mat');
assert(isequal(a.frames,204) && isequal(b.frames,[82 281 462 659 854 1029 1208]));
assert(isequal(cellfun(@(x)size(x,1),[a.pairs b.pairs]),[15 8 7 7 8 8 7 8]));
sigma0=1./[5;1.35;50;10;10];
fix={'bones'}; fix5=[fix {'lungs_ventral'}];
t0=tic;
for m=[0 6 8]
    d=load(sprintf('bench%02d.mat',m),'op','relV','relS');
    assert(max(d.relV,d.relS)<1e-8);
    op=d.op;
    fprintf('Starting layout %d\n',m);
    switch m
        case 0
            s=sigma0; s(4)=1/30.09;
            start6=initial(op,a.vv(:,204),sigma0,fix,'start6');
            start8=initial(op,b.vv(:,854),s,fix5,'start8');
        case 6
            rwin=winner(op,a.vv(:,204),start6,fix,'win6');
            fr=fit(op,a.vv(:,204),rwin.sigma,fix,'frc');
            emit(fr,a,1,'frc');
            s=rwin.sigma;
            for p=1:7
                f=fit(op,b.vv(:,b.frames(p)),s,fix,sprintf('alt%d',p));
                s=f.sigma;
                vent(p)=s(4);
                emit(f,b,p,sprintf('alt%d',p));
            end
        case 8
            f=winner(op,b.vv(:,854),start8,fix5,'win8');
            s=f.sigma;
            for p=1:7
                y=b.vv(:,b.frames(p)); s(4)=vent(p);
                ra=fit(op,y,s,fix5,sprintf('fixed%d',p));
                rb=fit(op,y,ra.sigma,fix,sprintf('step%d',p));
                emit(rb,b,p,sprintf('step%d',p));
                s=ra.sigma;
            end
    end
    toc(t0);
end
end

function s=initial(op,y,s0,fix,label)
r=fit(op,y,s0,fix,label);
if isequal(r.sigma,s0)
    q=replay_gn(op,y,s0,struct('method','linear','fixed',{fix}));
    r=fit(op,y,q.sigma,fix,[label '_restart']);
end
s=r.sigma;
end

function r=winner(op,y,s,fix,label)
q=replay_gn(op,y,s,struct('method','linear','fixed',{fix}));
r=fit(op,y,q.sigma,fix,label,20);
end

function f=fit(op,y,s,fix,label,n)
if nargin<6, n=40; end
file=['state_' label '.mat'];
if isfile(file)
    saved=load(file); f=saved.f;
    assert(isequal(f.sigma0,s) && isequal(saved.y,y) && isequal(saved.fix,fix) && saved.n==n);
    return
end
t=tic;
f=replay_gn(op,y,s,struct('method','gn','fixed',{fix},'max_iterations',n));
f=rmfield(f,{'C','fwd_model'});
fprintf('%s in %.1f s, %d accepted steps, converged %d, residual %.6f%%, rho %s\n',...
    label,toc(t),size(f.history.sigma,1)-1,f.converged,f.residual_pct,mat2str(1./f.sigma.',8));
save(file,'f','y','fix','n','-v7');
end

function emit(f,record,p,label)
pulse=replay_pulse(f,record,p);
fprintf('%s: delta rho %s, pulse residual %.6f%%\n',label,mat2str(pulse.delta.',7),pulse.res);
save(['pulse_' label '.mat'],'pulse','-v7');
end
