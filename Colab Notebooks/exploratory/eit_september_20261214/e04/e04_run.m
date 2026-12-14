function e04_run(kind,mode)
% Use only the E03 state files as inputs. All outputs have a new location.
root=getenv('E04_ROOT'); prior=fullfile(root,'arc'); out=fullfile(root,'e04',[kind '_' mode]);
assert(isfile(fullfile(root,'e04','frozen.local.json')));
assert(~isfolder(out)); mkdir(out);
assert(ismember(string(mode),["exact","old","box","cold"]));
assert(ismember(string(kind),["united","split","fat"]));
exact=~strcmp(mode,'old'); bounded=strcmp(mode,'box');
for rec=[6,8]
    if rec==6, name='frames06'; else, name='solo08'; end
    data=load(fullfile(prior,[name '.mat']));
    d=load(fullfile(prior,sprintf('bench%02d.mat',rec)),'op');
    op=d.op;
    assert(isequal(string(op.cm.names(:)),["background";"blood";"bones";"lungs_ventral";"lungs_dorsal"]));
    vol=op.cm.volume_m3(:);
    if ~strcmp(kind,'split')
        op.K{4}=op.K{4}+op.K{5}; op.K(5)=[];
        op.cm.names={'background';'blood';'bones';'lungs'};
        op.cm.volume_m3=[vol(1:3);sum(vol(4:5))];
        op.cm.C=[op.cm.C(:,1:3) sum(op.cm.C(:,4:5),2)];
        op.cm.n_comp=4;
    end
    if strcmp(kind,'fat')
        op=e04_fat(op,prior,rec,root);
    end
    for p=1:numel(data.frames)
        if rec==6, i=0; label='frc'; else, i=p; label=sprintf('step%d',p); end
        a=load(fullfile(prior,['state_' label '.mat']));
        y=data.vv(:,data.frames(p)); assert(isequal(a.y,y));
        initial=a.f.sigma0(:); s=initial;
        if ~strcmp(kind,'split')
            s=[s(1:3);vol(4:5).'*s(4:5)/sum(vol(4:5))];
            if strcmp(kind,'fat'), s(5)=s(1); end
        end
        if strcmp(mode,'cold')
            s=1./[5;1.35;50;10];
            if strcmp(kind,'split'), s(5)=.1; elseif strcmp(kind,'fat'), s(5)=1/23; end
        end
        fixed=false(size(s)); fixed(3)=true;
        bounds=[];
        if bounded
            bounds=[2 3;1.35 4.6488;50 50;3.6817 17];
            if strcmp(kind,'fat'), bounds(5,:)=[4.6465 41.6899]; end
            if strcmp(kind,'split'), bounds(5,:)=bounds(4,:); end
        end
        fd=strcmp(mode,'exact') && (i==0 || i==7);
        t=tic;
        f=e04_fit(op,y,s,fixed,exact,fd,bounds);
        pulse=replay_pulse(f,data,p);
        f.pairs=data.pairs{p}; f.frame=data.frames(p);
        if strcmp(kind,'split') && strcmp(mode,'old')
            assert(norm(f.sigma-a.f.sigma)/norm(a.f.sigma)<1e-8);
        end
        save(fullfile(out,[label '.mat']),'f','pulse','-v7');
        fprintf('%s %s %d %s # %d obj %.7g -> %.7g base %.5f pulse %.5f rho %s (%.1fs)\n',...
            kind,mode,i,f.stop,size(f.hist,1)-1,f.hist(1,1),f.obj,f.residual_pct,pulse.res,mat2str(1./f.sigma.',7),toc(t));
    end
end
end
