function e05_sweep(mode,levels)
% Independent fixed-baseline fits on E04 geometry. Never fix pulse fat by accident.
if nargin<2, levels=[5 10 15 20 25 30 40]; end
assert(ismember(string(mode),["free","box"]));
assert(all(ismember(levels,[5 10 15 20 25 30 40])));
root=getenv('E04_ROOT'); prior=fullfile(root,'arc'); out=fullfile(root,'e05',mode);
assert(isfile(fullfile(root,'e04','frozen.local.json')));
if ~isfolder(out), mkdir(out); end
for rec=[6,8]
    if rec==6, name='frames06'; else, name='solo08'; end
    data=load(fullfile(prior,[name '.mat']));
    op=e05_regions(prior,rec,root);
    for p=1:numel(data.frames)
        if rec==6, i=0; label='frc'; else, i=p; label=sprintf('step%d',p); end
        a=load(fullfile(prior,['state_' label '.mat']));
        y=data.vv(:,data.frames(p)); assert(isequal(a.y,y));
        initial=a.f.sigma0(:);
        start=[initial(1:3);vol(4:5).'*initial(4:5)/sum(vol(4:5));1];
        for rho_fat=levels
            file=fullfile(out,sprintf('s%d_f%02d.mat',i,rho_fat));
            assert(~isfile(file),'Choose a fresh destination');
            s=start; s(5)=1/rho_fat;
            bounds=[];
            if strcmp(mode,'box')
                bounds=[2 3;1.35 4.6488;50 50;3.6817 17;rho_fat rho_fat];
            end
            t=tic;
            f=e04_fit(op,y,s,logical([0;0;1;0;1]),true,false,bounds);
            assert(f.sigma(5)==s(5) && f.sigma(3)==s(3));
            f.pairs=data.pairs{p}; f.frame=data.frames(p);
            zero=replay_pulse(f,data,p);
            fp=f; fp.fixed(5)=false;
            pulse=replay_pulse(fp,data,p);
            assert(all(pulse.free==logical([1;1;0;1;1])));
            save(file,'f','pulse','zero','rho_fat','-v7');
            fprintf('%s %d f%02d %s %d obj %.6f base %.4f pulse %.4f heart %.6f / %+.6f (%.1fs)\n',...
                mode,i,rho_fat,f.stop,size(f.hist,1)-1,f.obj,f.residual_pct,pulse.res,1/f.sigma(2),pulse.delta(2),toc(t));
        end
    end
end
end
