function replay_frames(records)
% Same frame selection as the September reference_frame and photo_heart_figures.
rng(0);
FR=20;
stim=cr_default_stim(16,struct('current_ma',7.234));
if nargin==0, records=[6 8]; prefix='frames'; else, prefix='solo'; end
for r=records
    vv=real(eidors_readdata(sprintf('rec%02d.eit',r),'eit'));
    if r==8, vv=double(vv); end
    N=size(vv,2);
    assert(stim.n_meas==208 && size(vv,1)==208 && N==600+760*(r==8) && all(isfinite(vv(:))));
    g=sum(vv,1);
    if r==6
        trend=movmean(g,FR);
        level=median(trend(round(.25*N):round(.5*N)));
        [st,sp]=runs(abs(trend-level)<.003*abs(level));
        [~,k]=max(sp-st); st=st(k); sp=sp(k);
    else
        trend=movmean(g,1.5*FR);
        [st,sp]=runs(abs(gradient(trend))*FR./abs(trend)<.006);
        k=sp-st>=3*FR;
        st=st(k)+FR/2; sp=sp(k)-FR/2;
        assert(numel(st)==7);
    end
    fprintf('record %d, %d frames, windows\n',r,N); disp([st(:),sp(:)]);
    fl=mk_library_model('adult_male_16el');
    [fl.stimulation,fl.meas_select]=mk_stim_patterns(16,1,[0 1],[0 1],{'rotate_meas'});
    opt=struct('imgsz',[32 32],'square_pixels',true,'noise_figure',.5);
    dimdl=mk_GREIT_model(mk_image(fl,1),.2,[],opt);
    win=st(1):sp(1);
    imgr=inv_solve(dimdl,mean(vv(:,win),2),vv);
    z=sum(imgr.elem_data,1);
    if r==6
        ac=z(win)-movmean(z(win),FR);
        prom=.3*range(ac); idx=win;
    else
        ac=z-movmean(z,FR);
        mask=false(1,N);
        for p=1:numel(st), mask(st(p):sp(p))=true; end
        prom=.5*std(ac(mask)); idx=1:N;
    end
    low=idx(islocalmin(ac,'MinProminence',prom,'MinSeparation',round(.4*FR)));
    high=idx(islocalmax(ac,'MinProminence',prom,'MinSeparation',round(.4*FR)));
    pairs=cell(size(st)); frames=zeros(size(st));
    for p=1:numel(st)
        ed=low(low>=st(p)&low<=sp(p)); sy=high(high>=st(p)&high<=sp(p));
        [~,i]=min(abs(ed-(st(p)+sp(p))/2)); frames(p)=ed(i);
        for a=ed
            b=sy(find(sy>a & sy<a+FR,1));
            if ~isempty(b), pairs{p}(end+1,:)=[a b]; end
        end
        fprintf('Record %d step %d frame %d, %d pairs\n',r,p,frames(p),size(pairs{p},1));
    end
    vv=double(vv);
    save(sprintf('%s%02d.mat',prefix,r),'vv','st','sp','frames','pairs','z','low','high','-v7');
end
end

function [a,b]=runs(x)
d=diff([false x false]); a=find(d==1); b=find(d==-1)-1;
end
