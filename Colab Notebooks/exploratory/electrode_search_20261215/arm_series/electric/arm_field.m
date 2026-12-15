function arm_field(request)
% One subject, one mesh and one material variant per solve batch.
% In the separate support check no conductivity matrix is loaded or solved.
maxNumCompThreads(4);
req=jsondecode(fileread(request));
here=fileparts(mfilename('fullpath'));
addpath(fullfile(here,'..','..','series'));
addpath(fullfile(here,'..','..','paired'));
addpath(fullfile(req.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(req.device,'Scorpion') && req.frequency==100000);
assert(strcmp(req.driver,trkg4_file_sha256(which('arm_field'))));
assert(strcmp(req.arm_code,trkg4_file_sha256(which('arm_faces'))));
assert(strcmp(req.contact_code,trkg4_file_sha256(which('contact_set'))));
assert(strcmp(req.boundary_code,trkg4_file_sha256(which('trkg4_cem_contact_matrix'))));
assert(strcmp(req.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
assert(islogical(req.check_only) && (req.check_only || numel(req.batches)==1));
stamp=trkg4_file_sha256(request);
count=0;
for u=1:numel(req.batches)
    p=req.batches(u);
    assert(any(p.level==[0,1,2]) && ~strcmp(p.shape,'shift'));
    if p.level==0
        assert(strcmp(p.shape,'reference') && strcmp(p.variant,'fresh'));
        assert(ismember(string(p.material),["soft","mixed10"]) && numel(p.cases)==1);
    end
    for name=fieldnames(p.files)'
        f=p.files.(name{1});
        assert(strcmp(trkg4_file_sha256(f.path),f.sha));
    end
    m=load(p.files.nodes.path,'nodes_mm');
    n=size(m.nodes_mm,1);
    assert(size(m.nodes_mm,2)==3 && all(isfinite(m.nodes_mm),'all'));
    assert(p.level==0 || p.nodes==n);
    pd=load(p.files.pads.path);
    extra=load(p.files.support.path);
    assert(pd.zc==.01);
    if req.check_only
        original=load(p.files.mesh.path,'nodes_mm');
        assert(isequal(size(original.nodes_mm),[n,3]));
        symbols=whos('-file',p.files.delta.path);
        assert(numel(symbols)==11);
        for k=1:11
            a=symbols(strcmp({symbols.name},sprintf('d%d',k)));
            assert(a.sparse && isequal(a.size,[n,n]));
        end
        for j=1:numel(p.cases)
            c=p.cases(j);
            assert(strcmp(c.subject,p.subject));
            [C,P]=contact_set(c,pd,extra,m);
            ix=find(sum(spones(C(1:n,n+1:end)),2)>0);
            assert(isequal(original.nodes_mm(ix,:),m.nodes_mm(ix,:)));
            assert(size(P,1)==size(C,1)-n);
            count=count+1;
        end
        clear C P original m pd extra;
        continue
    end
    parts=operators(p,n);
    answers=struct();
    for mode={'base','heart_down'}
        key=mode{1};
        r=req.rho.(key)(:)';
        assert(numel(r)==11 && all(r>0) && all(isfinite(r)) && r(10)==r(7) && r(11)==r(9));
        K=parts{1}/r(1);
        for k=2:11
            K=K+parts{k}/r(k);
        end
        for j=1:numel(p.cases)
            c=p.cases(j);
            assert(strcmp(c.subject,p.subject));
            [C,P]=contact_set(c,pd,extra,m);
            [T,J,qc]=trkg4_lateral_cem_response(K,C,parts,r,P,1:11,1);
            vectors=zeros(numel(c.leads),11);
            for i=1:numel(c.leads)
                vectors(i,:)=reshape(J(2*i,2*i-1,:),1,11);
            end
            assert(all(isfinite(vectors),'all') && numel(c.id)<=namelengthmax);
            answers.(c.id).(key)=struct('T',T,'J',vectors,'qc',qc,'rho',r,'leads',{c.leads});
            fprintf('SOLVED %s %s\n',c.id,key);
            clear C P;
        end
        clear K;
    end
    assert(strcmp(stamp,trkg4_file_sha256(request)));
    out=struct('input_sha',stamp,'id',p.id,'version',req.version,'answers',answers);
    file=fullfile(fileparts(request),'response.json');
    assert(~isfile(file));
    fid=fopen([file,'.pending'],'w');
    assert(fid>0);
    fprintf(fid,'%s\n',jsonencode(out));
    assert(fclose(fid)==0);
    movefile([file,'.pending'],file);
end
if req.check_only
    fprintf('ARM_SUPPORTS %d %d\n',numel(req.batches),count);
end
end

function parts=operators(p,n)
if p.level==0
    s=load(p.files.zones.path);
    d=load(p.files.parts.path,'identity','parts','rules');
    assert(d.rules(2)==4096 && strcmp(d.identity.mesh_sha256,p.files.mesh.sha));
    v=d.parts(2,:);
    rest=v{1}-s.section1-s.section2-s.section3-s.section4;
    parts={s.section1,s.section2,s.section3,s.section4,rest,v{2:5}};
    clear v s d rest;
else
    d=load(p.files.parts.path);
    parts=cell(1,11);
    for k=1:9
        parts{k}=d.(sprintf('k%d',k));
    end
    clear d;
end
parts{10}=sparse(n,n);
parts{11}=sparse(n,n);
delta=load(p.files.delta.path);
for k=1:11
    change=delta.(sprintf('d%d',k));
    assert(issparse(change) && isequal(size(change),[n,n]));
    if nnz(change)>0
        parts{k}=parts{k}+change;
    end
    assert(issparse(parts{k}) && isequal(size(parts{k}),[n,n]));
    assert(norm(parts{k}*ones(n,1),inf)<1.e-9);
end
end
