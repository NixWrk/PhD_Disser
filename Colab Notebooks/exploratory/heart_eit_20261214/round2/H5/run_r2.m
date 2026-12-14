function run_r2
% One process. Reuse E03/E04, saved CT partitions and stage-one placements.
maxNumCompThreads(3); set(0,'DefaultFigureVisible','off'); rng(5)
h=fileparts(mfilename('fullpath')); nb=fileparts(fileparts(fileparts(fileparts(h))));
w=fullfile(nb,'.notebook-runs','heart_eit_20261214','H5');
work=fullfile(fileparts(w),'round2','H5');
e=fullfile(nb,'.notebook-runs','eit_september_20261214'); arc=fullfile(e,'arc');
code=fullfile(nb,'exploratory','eit_september_20261214');
addpath(code,fullfile(code,'e04'),fullfile(arc,'PrepareSTLModel'),fullfile(arc,'CompartmentReconstruction'));
pstl_setup_eidors(getenv('EIT_EIDORS')); eidors_cache('cache_size',64*1024^2); eidors_msg('log_level',1);
warning('off','backtrace')
for subject='AB'
    process(subject,nb,w,work,arc,e);
end
end

function process(s,nb,w,work,arc,e)
data=load(fullfile(work,'targets.mat')); names=fieldnames(data);
names=names(startsWith(names,s)); proto=load(fullfile(w,'signals.mat'),'I','M');
dst=fullfile(work,'private');
bounds=[2 3;1.35 4.6488;50 50;3.6817 17;20 20];
fixed=logical([0 0 1 0 1])';
if s=='A'
    layouts={'A2','A2','A2','A','A','A'}; pos=[1 2 3 1 2 3];
else
    layouts={'B','B'}; pos=[1 4];
end
getpath=@(j,id)fullfile(dst,sprintf('%s_%02d_%s.mat',layouts{j},pos(j),id));
if all(cellfun(@(k)isfile(getpath(numel(pos),k)),names)) && isfile(fullfile(dst,[s '_verify.mat']))
    fprintf('Previous finished %s\n',s); return
end
waitram(3+6*(s=='B'))
fprintf('Assembly %s %s\n',s,datetime)
plan=load(fullfile(w,['plan' layouts{1} '.mat']));
if s=='A'
    tmp=load(fullfile(arc,'model06.mat')); fm=tmp.fmdl;
    fm=attach(fm,plan,1); cm=tmp.cm; clear tmp
    cm.C=[cm.C(:,1:3),sum(cm.C(:,4:5),2)]; cm.names={'background','blood','bones','lungs'}; cm.n_comp=4;
    vol=cm.volume_m3(:); cm.volume_m3=[vol(1:3);sum(vol(4:5))];
    op=replay_assemble(fm,cm); op=e04_fat(op,arc,6,e);
    old=load(fullfile(w,'fitA22.mat')); sig=old.f.sigma; V=old.f.V_pred; S=old.f.S;
else
    path=fullfile(nb,'Отчёт_ГПХ_РНЦХ','pulmovista_check_20261028','local','patient_v3');
    tmp=load(fullfile(path,'eit_model.mat'),'fmdl','elec'); fm=tmp.fmdl;
    assert(max(vecnorm(plan.el(:,:,1)-tmp.elec,2,2))<1e-6); clear tmp
    old=load(fullfile(path,'reference_prediction.mat')); order=[1 4 3 2 5];
    sig=old.sigma(order); V=old.Vpred; S=old.S(:,order);
    assert(isequal(string(fm.mat_idx_labels(:)),["soft_background";"lung";"bone";"heart";"fat"]));
    bounds(fixed,:)=repmat(1./sig(fixed),1,2);
    cm=cr_compartments_from_mat_idx(fm); cm.C=cm.C(:,order);
    cm.names=cm.names(order); cm.volume_m3=cm.volume_m3(order);
    cm.n_elem=cm.n_elem(order); cm.centroid_m=cm.centroid_m(order,:);
    op=replay_assemble(fm,cm);
end
v=full([fm.stimulation.stim_pattern]); assert(isequal(size(v),[16 16]));
for k=1:16
    ix=(k-1)*13+(1:13);
    assert(max(abs(proto.I(ix,:)-v(:,k).'),[],'all')<1e-16 && isequal(full(fm.stimulation(k).meas_pattern),proto.M(ix,:)));
end
% Keep electrode unknowns last so the volume ordering works for every CEM block.
[~,ii]=sort(op.index); nodes=ii(1:end-16); K=op.K{1};
for k=2:5, K=K+op.K{k}; end
p=[nodes(dissect(K(nodes,nodes))) ii(end-15:end)]; clear K
op.index=op.index(p); op.K0=op.K0(p,p); op.B=op.B(p,:);
for k=1:5, op.K{k}=op.K{k}(p,p); end
fprintf('Assembled %s %s\n',s,datetime);
[s0,v0]=replay_sensitivity(op,[],sig);
errV=norm(V-v0)/norm(V); errS=norm(S-s0,'fro')/norm(S,'fro');
fprintf('Saved V S %.6g %.6g\n',errV,errS);
assert(max(errV,errS)<1e-6)
start=1./[2.5;2.5;bounds(3,1);10;bounds(5,1)];
for j=1:numel(pos)
    plan=load(fullfile(w,['plan' layouts{j} '.mat'])); i=pos(j);
    el=plan.el(:,:,i); par=plan.par(i,:);
    if j>1
        waitram(2+4*(s=='B'))
        mdl=attach(fm,plan,i); F=system_mat_fields(mdl);
        part=F(3*size(fm.elems,1)+1:end,op.index); op.K0=part.'*part; clear part F
    else
        mdl=fm;
    end
    en=arrayfun(@(x)x.nodes(:),mdl.electrode,'UniformOutput',false);
    assert(numel(unique(vertcat(en{:})))==numel(vertcat(en{:})) && all([mdl.electrode.z_contact]==.01));
    assert(isequal(plan.up(i,:),[0 0 1]) && par(4)==.01)
    for k=1:numel(names)
        id=names{k}; target=getpath(j,id);
        if isfile(target), continue; end
        waitram(2+2*(s=='B'))
        fprintf('Solving %s %d %s %s\n',layouts{j},i,id,datetime);
        if j==1
            f=e04_fit(op,data.(id),start,fixed,true,false,bounds);
            fprintf('Fit %s %d %.5f\n',f.stop,f.trials,f.residual_pct);
            assert(f.converged)
        else
            a=load(getpath(1,id)); f=struct('sigma',a.f.sigma);
            assert(isequal(a.f.y,data.(id)))
            [f.S,f.V_pred]=replay_sensitivity(op,[],f.sigma);
        end
        save(target,'f','el','par','en','bounds');
    end
    if j==1
        a=load(getpath(1,names{1})); sig=a.f.sigma; h=1e-4; dir=[1 -1 .5 -.5 1]';
        [~,v1]=replay_sensitivity(op,[],sig.*exp(h*dir));
        [~,v2]=replay_sensitivity(op,[],sig.*exp(-h*dir));
        fd=(v1-v2)/(2*h); pred=a.f.S*(sig.*dir); errFD=norm(fd-pred)/norm(fd);
        fprintf('Directional FD %.6g\n',errFD); assert(errFD<1e-5)
        save(fullfile(dst,[s '_verify.mat']),'errFD','errV','errS','fd','pred','dir','h');
    end
end
fprintf('Completed %s %s\n',s,datetime)
end
function mdl=attach(fm,plan,i)
opts=struct('shape','rect','width',.03,'height',.04,'Oz',plan.up(i,:),'z_contact',plan.par(i,4));
mdl=pstl_attach_electrodes(fm,plan.el(:,:,i),opts);
end
function waitram(floorGB)
[~,sys]=memory;
while sys.PhysicalMemory.Available<floorGB*1024^3
    fprintf('pause %s %.2f GiB available\n',datetime,sys.PhysicalMemory.Available/1024^3)
    pause(15); [~,sys]=memory;
end
end
