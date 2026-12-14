function run_h5(subject,extra)
% Sequential 3D CEM on saved CT meshes. All numeric files stay private.
if nargin<2, extra=false; end
maxNumCompThreads(3); set(0,'DefaultFigureVisible','off'); rng(5)
h=fileparts(mfilename('fullpath')); nb=fileparts(fileparts(fileparts(h)));
w=fullfile(nb,'.notebook-runs','heart_eit_20261214','H5');
e=fullfile(nb,'.notebook-runs','eit_september_20261214'); arc=fullfile(e,'arc');
code=fullfile(nb,'exploratory','eit_september_20261214');
addpath(code,fullfile(code,'e04'),fullfile(arc,'PrepareSTLModel'),fullfile(arc,'CompartmentReconstruction'));
pstl_setup_eidors(getenv('EIT_EIDORS')); eidors_cache('cache_size',64*1024^2); eidors_msg('log_level',1);
warning('off','backtrace')
subject=char(subject);
s=subject(1); plan=load(fullfile(w,['plan' strrep(subject,'B2','B') '.mat']));
data=load(fullfile(w,'signals.mat'),'A01','A02','B02','I','M');
fprintf('H5 %s %s\n',subject,datetime);
if s=='B'
    path=fullfile(nb,'Отчёт_ГПХ_РНЦХ','pulmovista_check_20261028','local','patient_v3');
    tmp=load(fullfile(path,'eit_model.mat'),'fmdl','elec'); fm=tmp.fmdl;
    assert(max(vecnorm(plan.el(:,:,1)-tmp.elec,2,2))<1e-6);
    ref=load(fullfile(path,'reference_prediction.mat'));
    assert(norm(mean(data.B02,2)-ref.Vref(:))<1e-13)
    assert(isequal(string(fm.mat_idx_labels(:)),["soft_background";"lung";"bone";"heart";"fat"]));
    sigma=ref.sigma(:); check=ref.Vpred(:);
    targets=ref.Vref(:);
    if strcmp(subject,'B2')
        sigma([1 2 4])=1./[2.5 10 4]'; check=[];
    end
    n=size(fm.nodes,1); m=size(fm.elems,1);
    fprintf('Nodes %d, elements %d, assembling %s\n',n,m,datetime);
    coef=zeros(m,1);
    for j=1:5, coef(fm.mat_idx{j})=sigma(j); end
    assert(all(coef>0))
    F=system_mat_fields(fm);
    F=F(1:3*m,1:n); G=F'*spdiags(repelem(coef,3),0,3*m,3*m)*F;
    clear F coef
    K={G}; clear G
else
    tmp=load(fullfile(arc,'model06.mat')); fm=tmp.fmdl; n=size(fm.nodes,1);
    fm=attach(fm,plan,1);
    cm=tmp.cm; cm.C=[cm.C(:,1:3),sum(cm.C(:,4:5),2)];
    cm.names={'background','blood','bones','lungs'}; cm.n_comp=4;
    vol=cm.volume_m3(:); cm.volume_m3=[vol(1:3);sum(vol(4:5))];
    op=replay_assemble(fm,cm); op=e04_fat(op,arc,6,e);
    bounds=[2 3;1.35 4.6488;50 50;3.6817 17;20 20]; sigma=zeros(5,2);
    targets=[mean(data.A01,2) mean(data.A02,2)]; check=[];
    for j=1:2
        fitfile=fullfile(w,sprintf('fit%s%d.mat',subject,j));
        if isfile(fitfile)
            saved=load(fitfile); f=saved.f; assert(isequal(f.y,targets(:,j)));
        else
            f=e04_fit(op,targets(:,j),1./[2.5;2.5;50;10;20],logical([0 0 1 0 1]),true,false,bounds);
            save(fitfile,'f');
        end
        assert(f.converged); disp(f.hist); sigma(:,j)=f.sigma; check(:,j)=f.V_pred;
        g=sparse(n+15,n+15);
        for k=1:5, g=g+op.K{k}*sigma(k,j); end
        a=sparse(n+16,n+16); a(op.index,op.index)=g;
        K{j}=a(1:n,1:n);
    end
    clear a g op
end
v=full([fm.stimulation.stim_pattern]); assert(isequal(size(v),[16 16]));
for k=1:16
    ix=(k-1)*13+(1:13);
    assert(max(abs(data.I(ix,:)-v(:,k).'),[],'all')<1e-16 && isequal(full(fm.stimulation(k).meas_pattern),data.M(ix,:)));
end
idx=1:n; idx(fm.gnd_node)=[]; perm=idx(dissect(K{1}(idx,idx)));
for j=1:numel(K), K{j}=K{j}(perm,perm); end
p=[perm n+(1:16)]; fprintf('assembled %s\n',datetime);
if extra
    assert(any(strcmp(subject,{'A2','B'})))
    eq=load(fullfile(w,'planA.mat'));
    M=double(data.M);
    for i=1:(1+2*(s=='A'))
        dst=fullfile(w,sprintf('extra%s_%02d.mat',subject,i));
        if isfile(dst)
            if i==1, x=load(dst); delta=x.delta; fd=x.fd; predicted=x.predicted; end
            continue
        end
        waitram(s)
        fprintf('additional %s %d %s\n',subject,i,datetime);
        if i==1, mdl=fm; else, mdl=attach(fm,plan,i); end
        [C,~,~,~,ok]=contact(mdl,plan.el(:,:,i),.01); assert(ok); C=C(p,p);
        reduced=pstl_attach_electrodes(fm,plan.el(:,:,i),struct('shape','rect','width',.024,'height',.032,'Oz',[0,0,1]));
        [D,area,dispmm,~,ok]=contact(reduced,plan.el(:,:,i),.01); assert(ok); D=D(p,p);
        even=[];
        if s=='A'
            [Q,~,~,~,ok]=contact(attach(fm,eq,i),eq.el(:,:,i),.01); assert(ok); Q=Q(p,p);
        end
        orig=load(fullfile(w,sprintf('%s_%02d.mat',subject,i)));
        for j=1:numel(K)
            if i==1
                [pred,J]=solvevol(K{j},C,v,M);
                assert(norm(pred-orig.pred(:,j))/norm(pred)<1e-8);
                % Bounded least squares in the 16 log contact impedances.
                r=targets(:,j)-pred;
                x=zeros(16,1);
                for it=1:500
                    last=x;
                    for l=1:16
                        a=J(:,l);
                        x(l)=max(-log(2),min(log(2),x(l)+a'*(r-J*x)/(a'*a)));
                    end
                    if norm(x-last,inf)<1e-10, break; end
                end
                assert(it<500); delta(:,j)=x; predicted(:,j)=pred+J*x;
                hf=1e-3;
                test=(solvevol(K{j},C*exp(-hf),v,M)-solvevol(K{j},C*exp(hf),v,M))/(2*hf);
                fd(j)=norm(test-sum(J,2))/norm(test); assert(fd(j)<1e-4);
            end
            mult=ones(n+15,1);
            for l=1:16, mult(C(:,n-1+l)~=0)=exp(-delta(l,j)); end
            T=spdiags(mult,0,numel(mult),numel(mult))*C;
            assert(norm(T-T','fro')<1e-12)
            mixed(:,j)=solvevol(K{j},T,v,M);
            small(:,j)=solvevol(K{j},D,v,M);
            if s=='A', even(:,j)=solvevol(K{j},Q,v,M); end
        end
        save(dst,'delta','mixed','small','even','area','dispmm','fd','predicted','-v7')
    end
    fprintf('Extra complete %s %s\n',subject,datetime); return
end
ii=1:size(plan.par,1);
for i=ii
    dst=fullfile(w,sprintf('%s_%02d.mat',subject,i));
    if isfile(dst), continue; end
    tic; fprintf('start %s %d %s\n',subject,i,datetime);
    waitram(s)
    if i==1, mdl=fm; else, mdl=attach(fm,plan,i); end
    [C,area,dispmm,ncomp,valid]=contact(mdl,plan.el(:,:,i),plan.par(i,4));
    par=plan.par(i,:); tag=plan.tag{i}; pred=[]; err=[];
    if valid
        C=C(p,p);
        for j=1:numel(K)
            pred(:,j)=solvevol(K{j},C,v,double(data.M));
            if i==1 && ~isempty(check)
                err(j)=norm(pred(:,j)-check(:,j))/norm(check(:,j));
                fprintf('reference error %.5g\n',err(j)); assert(err(j)<1e-7)
            end
        end
    end
    elapsed=toc;
    fprintf('done %s %d valid=%d maxcomp=%d area=%.2f:%.2f shift=%.3f elapsed %.2f\n',subject,i,valid,max(ncomp),min(area),max(area),max(dispmm),elapsed);
    save(dst,'par','tag','sigma','area','dispmm','ncomp','valid','pred','elapsed','err','-v7');
end
fprintf('H5 complete %s %s\n',subject,datetime);
end

function [pred,J]=solvevol(K,C,v,M)
n=size(K,1);
A=C+blkdiag(K,sparse(16,16)); A=(A+A')/2;
L=chol(A,'lower');
X=L\full([sparse(n,16);speye(16)]);
U=(X'*X)*v;
pred=sum(M.*repelem(U.',13,1),2);
if nargout>1
    F=L'\X; J=zeros(208,16);
    for k=1:16
        idx=find(C(:,n+k));
        U=(F(idx,:)'*(C(idx,idx)*F(idx,:)))*v;
        J(:,k)=sum(M.*repelem(U.',13,1),2);
    end
end
end

function waitram(s)
[~,sys]=memory; floorGB=3+2*(s=='B');
while sys.PhysicalMemory.Available<floorGB*1024^3
    fprintf('pause %s %.2f GiB available\n',datetime,sys.PhysicalMemory.Available/1024^3)
    pause(15); [~,sys]=memory;
end
end

function mdl=attach(fm,plan,i)
opts=struct('shape','rect','width',.03,'height',.04,'Oz',plan.up(i,:),'z_contact',plan.par(i,4));
mdl=pstl_attach_electrodes(fm,plan.el(:,:,i),opts);
end

function [C,area,dispmm,ncomp,valid]=contact(fm,el,zc)
% Equivalent to the EIDORS CEM block. Electrode unknowns follow the nodes.
n=size(fm.nodes,1); C=sparse(n+16,n+16); area=zeros(16,1); ncomp=area; dispmm=area;
nn=arrayfun(@(x)x.nodes(:),fm.electrode,'UniformOutput',false); nodes=vertcat(nn{:}); valid=numel(nodes)==numel(unique(nodes));
assert(all([fm.electrode.z_contact]==zc))
for k=1:16
    [ix,ar]=find_electrode_bdy(fm.boundary,fm.nodes,fm.electrode(k).nodes);
    f=double(fm.boundary(ix,:)); ar=ar(:);
    [~,~,edges]=unique(f); edges=reshape(edges,size(f));
    g=graph([edges(:,1);edges(:,2)],[edges(:,2);edges(:,3)]);
    ncomp(k)=max(conncomp(g)); area(k)=sum(ar)*1e6;
    cent=(fm.nodes(f(:,1),:)+fm.nodes(f(:,2),:)+fm.nodes(f(:,3),:))/3;
    dispmm(k)=norm(ar.'*cent/sum(ar)-el(k,:))*1000;
    valid=valid && ncomp(k)==1 && size(f,1)>0;
    D=[eye(3),-ones(3,1)]; block=D'*(ones(3)+eye(3))*D/12;
    f(:,4)=n+k; [r,c]=ndgrid(1:4);
    C=C+sparse(f(:,r(:)),f(:,c(:)),ar/zc*block(:).',n+16,n+16);
end
end


