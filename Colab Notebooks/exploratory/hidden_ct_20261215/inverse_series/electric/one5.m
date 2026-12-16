function one5(request)
% Identical CEM kernel for all single-CT derivatives and finite differences.
maxNumCompThreads(4);
p=jsondecode(fileread(request));
here=fileparts(mfilename('fullpath'));
addpath(fullfile(here,'..','..','..','electrode_search_20261215','series'));
addpath(fullfile(here,'..','..','..','electrode_search_20261215','paired'));
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.subject,'U1') && strcmp(p.device,'Scorpion') && p.frequency==100000);
assert(ismember(p.level,[1 2]) && strcmp(p.variant,'fresh'));
assert(strcmp(p.driver,trkg4_file_sha256(which('one5'))));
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
b=load(p.files.basis.path);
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
assert(isequal(size(b.delta),[numel(s.volume),2,5]) && ...
    isequal(size(b.probes),[numel(s.volume),33,2]));
policy=p.column;
assert(ismember(policy,[1 2]));
delta=squeeze(b.delta(:,policy,:));
assert(all(sum(delta,2)==0) && all(delta(:,3)==0) && min(s.original+delta,[],'all')>=0);
for j=1:9
    parts{j}=v.(sprintf('k%d',j));
    if j>4
        parts{j}=parts{j}+localmat(G,id,delta(:,j-4),n);
    end
    K=K+parts{j}/rho(j);
end
clear v
assert(norm(K*ones(n,1),inf)<1.e-9);
% Derivatives for geometry are -U' (dK/dq) U. Sign and units are applied in Python.
D=b.probes(:,:,policy);
A=[parts cell(1,16)];
for j=1:8
    first=2+4*(j-1);
    A{8+2*j}=localmat(G,id,D(:,first+2)-D(:,first+1),n);
    A{9+2*j}=localmat(G,id,D(:,first+3)-D(:,first),n);
end
[T,J,quality]=trkg4_lateral_cem_response(K,C,A,[rho;ones(16,1)],P,1:25,1);
clear A
rows=cell(1,numel(p.tests));
for j=1:numel(p.tests)
    test=p.tests(j);
    r=rho.*exp(test.step(:));
    Q=K;
    for k=1:9
        if r(k)~=rho(k)
            Q=Q+parts{k}*(1/r(k)-1/rho(k));
        end
    end
    if test.geometry>0
        assert(ismember(test.geometry,2:5) && all(r==rho));
        Q=Q+localmat(G,id,D(:,test.geometry),n);
    end
    [trial,~,qc]=trkg4_lateral_cem_response(Q,C,parts,r,P,[],1);
    rows{j}=struct('name',test.name,'T',trial,'qc',qc);
    fprintf('V %s %d/%d\n',p.id,j,numel(p.tests));
end
assert(strcmp(stamp,trkg4_file_sha256(request)));
ans5=struct('input_sha',stamp,'id',p.id,'version',p.version,'T',T,'J',J,'qc',quality,'rows',{rows});
assert(all(isfinite(J),'all'));
file=fullfile(outdir,'response.json');
assert(~isfile(file));
fid=fopen([file '.pending'],'w');
assert(fid>0); fprintf(fid,'%s\n',jsonencode(ans5)); assert(fclose(fid)==0);
movefile([file '.pending'],file);
end

function B=localmat(G,id,x,n)
d=repelem(x(:),3);
A=G'*(spdiags(d,0,numel(d),numel(d))*G);
[i,j,w]=find(A);
B=sparse(id(i),id(j),w,n,n);
end
