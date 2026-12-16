function heart4(request)
% Full CEM. Eliminate the time-independent exterior by an exact Cholesky
% partition. Reconstruct every nodal potential and check the original system.
maxNumCompThreads(4);
p=jsondecode(fileread(request));
here=fileparts(mfilename('fullpath'));
addpath(fullfile(here,'..','..','..','electrode_search_20261215','series'));
addpath(fullfile(here,'..','..','..','electrode_search_20261215','paired'));
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.subject,'U1') && strcmp(p.device,'Scorpion') && p.frequency==100000);
assert(ismember(p.level,[1 2]) && strcmp(p.variant,'fresh'));
assert(strcmp(p.driver,trkg4_file_sha256(which('heart4'))));
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
assert(strcmp(p.contact_code,trkg4_file_sha256(which('contact_set'))));
assert(strcmp(p.boundary_code,trkg4_file_sha256(which('trkg4_cem_contact_matrix'))));
assert(strcmp(p.arm_code,trkg4_file_sha256(which('arm_faces'))));
stamp=trkg4_file_sha256(request);
for name=fieldnames(p.files)'
    f=p.files.(name{1});
    assert(strcmp(trkg4_file_sha256(f.path),f.sha));
end
outdir=fileparts(request);
s=load(p.files.region.path);
id=double(s.nodes(:)); G=s.G; n=p.nodes;
M=load(p.files.mesh.path,'nodes_mm');
assert(size(M.nodes_mm,1)==n && all(id>1) && numel(unique(id))==numel(id));
assert(max(abs(G*ones(numel(id),1)))<1e-12);
assert(max(abs(G*(M.nodes_mm(id,:)/1000)-kron(sqrt(s.volume(:)*1e-6),eye(3))),[],'all')<1e-10);
pd=load(p.files.pads.path); extra=load(p.files.support.path);
assert(pd.zc==.01);
[C,P]=contact_set(p,pd,extra,M);
clear M pd extra
v=load(p.files.parts.path);
rho=p.rho(:); assert(numel(rho)==9 && all(rho>0) && all(isfinite(rho)));
K=sparse(n,n); parts=cell(1,9);
for j=1:9
    parts{j}=v.(sprintf('k%d',j)); K=K+parts{j}/rho(j);
end
clear v
assert(norm(K*ones(n,1),inf)<1.e-9);
ng=size(P,1); np=size(P,2); m=n+ng;
H=C+blkdiag(K,sparse(ng,ng));
rhs=zeros(m,np); rhs(n+1:end,:)=P;
% Keep the exact gauge used in the original direct solver.
free=(2:m)'; outer=setdiff(free,id);
tic
a=dissect(H(outer,outer));
b=dissect(H(id,id));
id=id(b); G=G(:,b);
perm=[outer(a(:));id(:)];
assert(isequal(sort(perm),free));
[L,flag]=chol((H(perm,perm)+H(perm,perm)')/2,'lower');
assert(flag==0);
inside=numel(outer)+1:numel(perm);
R=L(inside,inside); Rt=R';
U0=zeros(m,np); U0(perm,:)=L'\(L\rhs(perm,:));
T0=P'*U0(n+1:end,:);
check0=qc(H,U0,rhs,T0,id,sparse(numel(id),numel(id)));
fprintf('FACTORED %s %.2fs %d %d\n',p.id,toc,nnz(L),nnz(R));
if p.pilot
    [Tref,J0,~]=trkg4_lateral_cem_response(K,C,parts,rho,P,1:9,1);
    assert(max(abs(T0-Tref),[],'all')<1e-7);
    for j=1:9
        jj=U0(1:n,:)'*(parts{j}*U0(1:n,:))/rho(j);
        assert(max(abs(jj-J0(:,:,j)),[],'all')<1e-7);
    end
end
clear parts
B0=U0(id,:); F0=G*B0;
e0=powerpairs(F0);
rows=cell(1,numel(p.items)); worst=0;
start=tic;
for j=1:numel(p.items)
    v=p.items(j);
    assert(strcmp(trkg4_file_sha256(v.path),v.sha));
    d=load(v.path);
    assert(isequal(size(d.dsigma),[size(G,1)/3,4]) && all(isfinite(d.dsigma),'all'));
    assert(all(d.heart>=0 & d.heart<=1,'all'));
    values=cell(1,numel(p.cols));
    for h=1:numel(p.cols)
        k=p.cols(h);
        change=d.dsigma(:,k);
        D=G'*(spdiags(repelem(change,3),0,size(G,1),size(G,1))*G);
        assert(norm(D*ones(size(D,1),1),inf)<1.e-10);
        [y,it]=iterate(R,Rt,D,B0);
        du=zeros(size(perm,1),np);
        du(inside,:)=y;
        U=U0; U(perm,:)=U(perm,:)+L'\du;
        T=P'*U(n+1:end,:);
        test=qc(H,U,rhs,T,id,D);
        assert(max(abs(T-T0+B0'*(D*U(id,:))),[],'all')<1.e-7);
        E=powerpairs(G*U(id,:));
        J=d.heart(:,ceil(k/2))'*E/rho(8);
        lin=-change'*e0;
        assert(all(isfinite([J lin])));
        err=[];
        if p.pilot && j==1 && h==numel(p.cols)
            [row,col,entry]=find(D);
            KK=K+sparse(id(row),id(col),entry,n,n);
            JH=G'*(spdiags(repelem(d.heart(:,ceil(k/2)),3),0,size(G,1),size(G,1))*G);
            [row,col,entry]=find(JH);
            [ref,der,~]=trkg4_lateral_cem_response(KK,C,{sparse(id(row),id(col),entry,n,n)},rho(8),P,1,1);
            err=[max(abs(T-ref),[],'all'),max(abs(J-diag(der(2:2:end,1:2:end))'))];
            assert(max(err)<1.e-7);
        end
        % Full masks retain private local adjoint integrals for blood-fraction tests.
        if v.full && k>=3
            save(fullfile(outdir,sprintf('E%d_%s.mat',k,v.name)),'E','-v7');
        end
        values{h}=struct('column',k,'T',T,'J',J,'from_static',lin,'qc',test,'steps',it,'reference_error',err);
        worst=max(worst,test.residual);
    end
    rows{j}=struct('name',v.name,'values',{values});
    if mod(j,10)==0 || j==1 || j==numel(p.items)
        fprintf('IV %s %d/%d %.2fs %.3g\n',p.id,j,numel(p.items),toc(start),worst);
    end
end
assert(strcmp(stamp,trkg4_file_sha256(request)));
ans4=struct('input_sha',stamp,'id',p.id,'version',p.version,'T0',T0,'qc0',check0,'rows',{rows});
file=fullfile(outdir,'response.json');
assert(~isfile(file));
fid=fopen([file '.pending'],'w');
assert(fid>0); fprintf(fid,'%s\n',jsonencode(ans4)); assert(fclose(fid)==0);
movefile([file '.pending'],file);
end

function E=powerpairs(A)
X=A(:,1:2:end).*A(:,2:2:end);
E=X(1:3:end,:)+X(2:3:end,:)+X(3:3:end,:);
end

function [x,it]=iterate(R,Rt,D,B)
% Independent conjugate gradients in the Cholesky coordinates of the block.
b=-(R\(D*B)); r=b; z=b;
x=zeros(size(b)); n=sum(r.^2,1);
for it=1:100
    act=find(n>1.e-22);
    if isempty(act),return;end
    p=z(:,act);
    v=p+R\(D*(Rt\p));
    den=sum(p.*v,1); assert(all(den>0));
    alpha=n(act)./den;
    x(:,act)=x(:,act)+p.*alpha;
    r(:,act)=r(:,act)-v.*alpha;
    t=sum(r(:,act).^2,1);
    z(:,act)=r(:,act)+p.*(t./n(act));
    n(act)=t;
end
error('No convergence');
end

function s=qc(H,U,rhs,T,id,D)
r=H*U-rhs;
r(id,:)=r(id,:)+D*U(id,:);
res=norm(r(2:end,:),'fro')/norm(rhs,'fro');
rec=max(abs(T-T'),[],'all');
assert(res<1e-7 && rec<1e-7 && all(isfinite(T),'all') && all(diag(T)>0));
s=struct('residual',res,'reciprocity',rec);
end
