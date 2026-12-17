function driver7(requestFile)
% VII. Общие участки с ../size/size6.m проверяются дословно тестом Python.
% Для одной опоры и одних площадок. Вызывает только ведущий через общую очередь.
maxNumCompThreads(4);
fid=fopen(requestFile,'r','n','UTF-8');
assert(fid>0);
raw=fscanf(fid,'%c');
assert(fclose(fid)==0);
p=jsondecode(reshape(raw,1,[]));
assert(strcmp(p.study,'VII') && p.confirmed && strcmp(p.device,'Scorpion') && p.frequency==100000);
assert(any(strcmp(p.subject,{'U1','U2','U3'})) && startsWith(p.anchor,[p.subject '_']));
assert(ismember(p.level,[1 2]) && ismember(p.points,[1024 4096]));
assert((p.column==1 && strcmp(p.policy,'soft')) || (p.column==2 && strcmp(p.policy,'nearest')));
assert(~isempty(p.steps) && p.steps(1).dh_ml==0 && p.steps(1).z_mm==0);
assert(numel(unique(string({p.steps.key})))==numel(p.steps));
assert(numel(fieldnames(p.files))==numel(p.steps)+4);
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.driver,trkg4_file_sha256(which('driver7'))));
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
assert(strcmp(p.driver6,trkg4_file_sha256(fullfile(fileparts(mfilename('fullpath')),'..','size','size6.m'))));
stamp = trkg4_file_sha256(requestFile);
out = fullfile(fileparts(requestFile),'response.json');
assert(~isfile(out) && ~isfile([out '.pending']));
for key=fieldnames(p.files)'
    f=p.files.(key{1});
    assert(strcmp(trkg4_file_sha256(f.path),f.sha));
end
rho=p.rho(:);
base=[repmat(2.763585998155971,1,5),9.315252924705511,48.09767352557847,...
      4.648809057547718,23.040605218284004]';
assert(isequal(size(rho),[9 1]) && max(abs(rho-base))<1e-13);
M=load(p.files.mesh.path,'nodes_mm','boundary');
n=p.nodes;
assert(isequal(size(M.nodes_mm),[n 3]));
s=load(p.files.region.path);
[G,id]=regionGradient(M.nodes_mm,s);
C=contacts(load(p.files.pads.path),n,M.boundary,p.ports);
P=double(p.ports);
assert(size(P,2)==2*numel(p.leads) && numel(unique(string(p.leads)))==numel(p.leads));
assert(all(ismember(P,[-1 0 1]),'all') && all(sum(P==1,1)==1) && all(sum(P==-1,1)==1));
assert(~any(P(:,1:2:end).*P(:,2:2:end),'all'));
clear M
v=load(p.files.parts.path);
K=sparse(n,n);
for j=1:9
    A=v.(sprintf('k%d',j));
    assert(issparse(A) && isequal(size(A),[n n]) && norm(A-A',inf)<1.e-10);
    K=K+A/rho(j);
end
clear v A
assert(norm(K*ones(n,1),inf)<1.e-9);
rows=cell(1,numel(p.steps));
for j=1:numel(p.steps)
    f=p.files.(sprintf('step%d',j-1));
    data=load(f.path,'counts');
    assert(isequal(size(data.counts),[numel(s.volume),2,5]) && isa(data.counts,'uint16'));
    assert(all(sum(data.counts,3)==p.points,'all'));
    assert(isequal(data.counts(:,1,4),data.counts(:,2,4)));
    fractions=reshape(double(data.counts(:,p.column,:)),[],5)/p.points;
    if j==1
        bone=fractions(:,3);
        if p.points==4096, assert(isequal(bone,s.original(:,3))); end
    end
    assert(isequal(bone,fractions(:,3)));
    volume_ml=s.volume(:)'*fractions(:,4);
    assert(abs(volume_ml-p.steps(j).volume_ml)<1.e-7);
    % Изменение относительно неизменяемого оператора с 4096 точками.
    change=(fractions-s.original)*(1./rho(5:9));
    D=G'*(spdiags(repelem(change,3),0,size(G,1),size(G,1))*G);
    assert(norm(D*ones(size(D,1),1),inf)<1.e-10);
    [a,b,val]=find(D);
    Q=K+sparse(id(a),id(b),val,n,n);
    [T,~,qc]=trkg4_lateral_cem_response(Q,C,{},[],P,[],1);
    assert(all(diag(T)>0) && all(isfinite(T),'all'));
    rows{j}=struct('key',p.steps(j).key,'volume_ml',volume_ml,'T',T,'qc',qc);
end
assert(strcmp(stamp,trkg4_file_sha256(requestFile)));
answer=struct('id',p.id,'input_sha',stamp,'rows',{rows});
fid=fopen([out '.pending'],'w','n','UTF-8');
assert(fid>0); fprintf(fid,'%s\n',jsonencode(answer)); assert(fclose(fid)==0);
assert(~isfile(out) && movefile([out '.pending'],out));
end

function [G,id]=regionGradient(x,s)
% Градиенты P1 в СИ. Строки каждого тетраэдра идут в порядке x, y, z.
t=double(s.elem);
[id,~,indices]=unique(t(:));
indices=reshape(indices,size(t));
a=x(t(:,2),:)-x(t(:,1),:);
b=x(t(:,3),:)-x(t(:,1),:);
c=x(t(:,4),:)-x(t(:,1),:);
det6=sum(a.*cross(b,c,2),2);
V=s.volume(:);
assert(all(det6>0) && max(abs(det6/6000-V))<1.e-10);
assert(isequal(size(s.original),[numel(V),5]) && all(sum(s.original,2)==1));
scale=1000*sqrt(V*1.e-6)./det6;
grad=cat(3,cross(b,c,2).*scale,cross(c,a,2).*scale,cross(a,b,2).*scale);
grad=cat(3,-sum(grad,3),grad);
values=reshape(permute(grad,[2 1 3]),[],4);
rows=repmat((1:size(values,1))',1,4);
cols=repelem(indices,3,1);
G=sparse(rows(:),cols(:),values(:),3*size(t,1),numel(id));
assert(max(abs(G*ones(numel(id),1)))<1.e-12);
assert(max(abs(G*(x(id,:)/1000)-kron(sqrt(V*1.e-6),eye(3))),[],'all')<1.e-10);
end

function C=contacts(pd,n,boundary,P)
% Одинаковый номер вывода означает электрически соединённые площадки.
ng=size(P,1);
term=double(pd.terminal(:));
assert(pd.zc==.01 && isequal(unique(term),(1:ng)') && numel(term)==numel(pd.area_mm2));
C=sparse(n+ng,n+ng);
taken=false(n,1);
skin=false(n,1); skin(boundary(:))=true;
for i=1:numel(term)
    nodes=double(pd.(sprintf('nodes%d',i)));
    nodes=nodes(:);
    assert(numel(nodes)>=3 && numel(unique(nodes))==numel(nodes) && all(skin(nodes)) && ~any(taken(nodes)));
    taken(nodes)=true;
    B=double(pd.(sprintf('mass%d',i)));
    assert(isequal(size(B),[numel(nodes),numel(nodes)]) && max(abs(B-B'),[],'all')<1.e-12);
    assert(min(eig(full((B+B')/2)))>=-1.e-14 && min(B,[],'all')>=-1.e-14);
    w=sum(B,2);
    assert(all(w>0) && abs(sum(w)*pd.zc*1.e6-pd.area_mm2(i))<1.e-4);
    ids=[nodes;n+term(i)];
    [a,b,val]=find([B,-w;-w',sum(w)]);
    C=C+sparse(ids(a),ids(b),val,n+ng,n+ng);
end
assert(norm(C*ones(n+ng,1),inf)<1.e-10);
end
