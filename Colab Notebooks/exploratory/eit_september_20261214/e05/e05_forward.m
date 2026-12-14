function e05_forward(part)
% Fixed baseline and fixed log increments. Check the linear prediction by
% solving the full CEM at each perturbed state. No additional inverse fit.
assert(ismember(part,[1 2]));
root=getenv('E04_ROOT'); prior=fullfile(root,'arc'); out=fullfile(root,'e05');
dest=fullfile(out,sprintf('part%d',part)); assert(~isfolder(dest)); mkdir(dest);
for rec=[6,8]
    if rec==6 && part==2, continue; end
    if rec==6, name='frames06'; else, name='solo08'; end
    data=load(fullfile(prior,[name '.mat']));
    op=e05_regions(prior,rec,root);
    for p=1:numel(data.frames)
        if rec==6, i=0; else, i=p; end
        if mod(i,2)~=part-1, continue; end
        for level=[5 10 15 20 25 30 40]
            file=sprintf('s%d_f%02d.mat',i,level);
            z=load(fullfile(out,'box',file),'f','pulse'); f=z.f;
            assert(isequal(f.pairs,data.pairs{p}));
            [s,v]=replay_sensitivity(op,[],f.sigma);
            assert(norm(v-f.V_pred)<1e-10*norm(v) && norm(s-f.S,'fro')<1e-10*norm(s,'fro'));
            idx=z.pulse.free; dx=-log1p(z.pulse.cycle_delta);
            pred=zeros(length(v),size(dx,2));
            for k=1:size(dx,2)
                sigma=f.sigma;
                sigma(idx)=sigma(idx).*exp(dx(:,k));
                [~,v1]=replay_sensitivity(op,[],sigma);
                pred(:,k)=v1-v;
            end
            save(fullfile(dest,file),'pred','-v7');
            fprintf('Forward %d f%02d n%d\n',i,level,size(dx,2));
        end
    end
end
end
