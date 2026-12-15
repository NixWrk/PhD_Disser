function cem_skt(work,whichset)
% Use only the 100 kHz L140_TT2x2 Scorpion mesh and own-drive ports.
p=jsondecode(fileread(fullfile(work,'paths.json')));
addpath(fileparts(p.kernel.path)); maxNumCompThreads(6);
assert(strcmp(which('trkg4_lateral_cem_response'),p.kernel.path));
if exist('gcp','file'),assert(isempty(gcp('nocreate')));end
c=load(p.contacts.path,'result'); c=c.result;
ss=c.scenarios;if ~iscell(ss),ss=num2cell(ss);end
ix=find(cellfun(@(s)strcmp(s.id,'L140_TT2x2_ttrkg'),ss));
assert(isscalar(ix));s=ss{ix}; C=s.grouped_contact_matrix_SI;
groups={s.ports.id};
pairs={{'TT_Ileft','TT_Iright'},{'TT_Uleft','TT_Uright'},{'A','B'},{'M','N'}};
if ~any(strcmp(groups,'TT_Ileft'))
 pairs(1:2)={{'TT_I0','TT_I1'},{'TT_U0','TT_U1'}};
end
P=zeros(numel(groups),4);
for j=1:4,[found,idx]=ismember(pairs{j},groups);assert(all(found));P(idx,j)=[1;-1];end
m=load(p.mesh.path,'nodes_mm');
assert(max(abs(m.nodes_mm/1000-c.nodes_lps_m),[],'all')<1e-12);
clear m c ss s
base=load(p.parts.path,'parts','identity');
model=jsondecode(fileread(p.forward.path));
assert(strcmp(base.identity.mesh_sha256,model.identity.mesh_sha256));
parts=base.parts(2,:);clear base
b=model.answers(strcmp({model.answers.case_id},'L140_TT2x2') & strcmp({model.answers.state},'inhale') & [model.answers.rule]==4096);
assert(isscalar(b));n=size(parts{1},1);
if strcmp(whichset,'audit')
    [T,J,qc]=solve(parts,b.rho_ohm_m,C,P,{},n);
    assert(max(abs(T-b.transfer_matrix_ohm),[],'all')<1e-7);
    assert(max(abs(J-b.jacobian_logrho),[],'all')<1e-7);
    save(fullfile(work,'audit.mat'),'T','J','qc','-v7');
    disp(version);disp(T);disp(qc);return
end
data=load(fullfile(work,'support.mat')); G=data.G; id=double(data.nodes(:));
assert(size(G,2)==numel(id)); v=data.volume(:);
assert(max(abs(G*ones(numel(id),1)))<1e-12);
% Exact gradient check in SI for the three coordinate functions.
m=load(p.mesh.path,'nodes_mm');
assert(max(abs(G*(m.nodes_mm(id,:)/1000)-kron(sqrt(v*1e-6),eye(3))),[],'all')<1e-10);
clear m data
names=splitlines(strtrim(fileread(fullfile(work,[whichset '.txt']))));
for j=1:numel(names)
    name=names{j}; inp=load(fullfile(work,[name '.mat']));
    fprintf('CEM %s %d/%d\n',name,j,numel(names));timer=tic;
    a=parts;
    for k=[1 2 4 5]
        a{k}=a{k}+component(G,inp.delta(:,k),id,n);
    end
    aux=cell(1,size(inp.probes,2));
    for k=1:numel(aux)
        aux{k}=component(G,inp.probes(:,k),id,n);
    end
    [T,J,qc]=solve(a,inp.rho,C,P,aux,n);
    elapsed=toc(timer);
    save(fullfile(work,['out_' name '.mat']),'T','J','qc','elapsed','-v7');
    fprintf('done %s %.2fs\n',name,elapsed);
    clear aux a
end
end

function A=component(G,x,id,n)
    B=G'*(spdiags(repelem(x,3),0,3*numel(x),3*numel(x))*G);
    [i,j,w]=find(B);
    A=sparse(id(i),id(j),w,n,n);
end

function [T,J,qc]=solve(parts,rho,C,P,aux,n)
K=sparse(n,n);
for k=1:5,K=K+parts{k}/rho(k);end
% Additional columns are signed adjoint probes (-dK), not terms of K.
[T,J,qc]=trkg4_lateral_cem_response(K,C,[parts aux],[rho(:);ones(numel(aux),1)],P,[1 2 4 5 6:5+numel(aux)],1);
end
