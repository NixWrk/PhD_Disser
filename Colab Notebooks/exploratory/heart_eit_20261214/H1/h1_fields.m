function h1_fields()
% A small serial experiment. Reuse E05 CEM and E04 optimization as supplied.
code=fileparts(mfilename('fullpath'));
nb=fileparts(fileparts(fileparts(code)));
src=fullfile(nb,'exploratory','eit_september_20261214');
run=fullfile(nb,'.notebook-runs','eit_september_20261214');
arc=fullfile(run,'arc');
out=fullfile(nb,'.notebook-runs','heart_eit_20261214','H1');
assert(isfolder(out) && ~isempty(getenv('EIT_EIDORS')));
cd(out);
addpath(src,fullfile(src,'e04'),fullfile(src,'e05'),fullfile(arc,'PrepareSTLModel'));
maxNumCompThreads(1);
set(0,'DefaultFigureVisible','off');
pstl_setup_eidors(getenv('EIT_EIDORS'));
eidors_msg('log_level',1);
op=e05_regions(arc,8,run);
d=load(fullfile(arc,'solo08.mat'));
for step=[7 5]
    dest=fullfile(out,sprintf('fields%d.mat',step));
    assert(~isfile(dest),'Output already exists');
    q=load(fullfile(run,'e05','box',sprintf('s%d_f05.mat',step)),'f');
    q40=load(fullfile(run,'e05','box',sprintf('s%d_f40.mat',step)),'f');
    base=q.f;
    [S,V]=replay_sensitivity(op,[],base.sigma);
    check=[norm(S-base.S,'fro')/norm(base.S,'fro'), norm(V-base.V_pred)/norm(base.V_pred)];
    assert(max(check)<1e-10);
    % Independent perturbations, common scale, fat alone and complementary block.
    R=(1./base.sigma(:)).*ones(1,8);
    R(:,1:5)=R(:,1:5).*(1-0.1*eye(5));
    R(:,6)=0.9*R(:,6);
    R(5,7)=40;
    R(1:4,8)=1./q40.f.sigma(1:4);
    SS=zeros(208,5,8); VV=zeros(208,8);
    for j=1:size(R,2)
        [SS(:,:,j),VV(:,j)]=replay_sensitivity(op,[],1./R(:,j));
    end
    b=[2 3;1.35 4.6488;50 50;3.6817 17;5 5];
    next=d.pairs{step}(find(d.pairs{step}(:,1)>base.frame,1),1);
    Y=[d.vv(:,next),mean(d.vv(:,d.st(step):d.sp(step)),2)];
    for j=1:2
        ref(j)=e04_fit(op,Y(:,j),base.start,base.fixed,true,false,b); %#ok<AGROW>
        assert(ref(j).converged);
    end
    save(dest,'R','SS','VV','next','ref','step','check','-v7');
    fprintf('Step %d, anchor %d -> %d, max relative check %.4g\n',step,base.frame,next,max(check));
end
end
