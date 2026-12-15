function refined_field(plan)
% Use only the inherited or fresh nine P1 operators of this exact mesh.
maxNumCompThreads(4);
jobs=jsondecode(fileread(plan));
here=fileparts(mfilename('fullpath'));
addpath(fullfile(here,'..','series'));
addpath(fullfile(here,'..','paired'));
addpath(fullfile(jobs(1).root,'MATLAB_TRKG4_real_subjects','src'));
checkOnly=isfield(jobs,'cases');
assert(checkOnly || numel(jobs)==1);
count=0;
for u=1:numel(jobs)
    p=jobs(u);
    assert(strcmp(p.device,'Scorpion') && p.frequency==100000 && any(p.level==[1,2]));
    assert(strcmp(p.arm_code,trkg4_file_sha256(which('arm_faces'))));
    assert(strcmp(p.contact_code,trkg4_file_sha256(which('contact_set'))));
    assert(strcmp(p.boundary_code,trkg4_file_sha256(which('trkg4_cem_contact_matrix'))));
    assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
    assert(strcmp(p.driver,trkg4_file_sha256(which('refined_field'))));
    for name={'mesh','pads','support','parts'}
        f=p.files.(name{1});
        assert(strcmp(trkg4_file_sha256(f.path),f.sha));
    end
    m=load(p.files.mesh.path,'nodes_mm');
    pd=load(p.files.pads.path);
    extra=load(p.files.support.path);
    n=size(m.nodes_mm,1);
    assert(pd.zc==.01 && n==p.nodes);
    if checkOnly
        symbols=whos('-file',p.files.parts.path);
        assert(numel(symbols)==9);
        for k=1:9
            a=symbols(strcmp({symbols.name},sprintf('k%d',k)));
            assert(a.sparse && isequal(a.size,[n,n]));
        end
        for j=1:numel(p.cases)
            [C,P]=contact_set(p.cases(j),pd,extra,m);
            assert(size(P,1)==size(C,1)-n);
            count=count+1;
        end
        clear m pd extra C P;
        continue
    end
    [C,P]=contact_set(p,pd,extra,m);
    clear m pd extra;
    d=load(p.files.parts.path);
    r=p.rho(:)';
    assert(numel(r)==9 && all(r>0) && all(isfinite(r)));
    parts=cell(1,9);
    K=sparse(n,n);
    for k=1:9
        parts{k}=d.(sprintf('k%d',k));
        assert(issparse(parts{k}) && isequal(size(parts{k}),[n,n]));
        K=K+parts{k}/r(k);
    end
    clear d;
    [T,J,qc]=trkg4_lateral_cem_response(K,C,parts,r,P,1:9,1);
    vectors=zeros(numel(p.leads),9);
    for i=1:numel(p.leads)
        vectors(i,:)=reshape(J(2*i,2*i-1,:),1,9);
    end
    assert(all(isfinite(vectors),'all'));
    out=struct('input_sha',trkg4_file_sha256(plan),'id',p.id,'T',T,'J',vectors,'qc',qc);
    file=fullfile(fileparts(plan),'response.json');
    assert(~isfile(file));
    fid=fopen([file,'.pending'],'w');
    assert(fid>0);
    fprintf(fid,'%s\n',jsonencode(out));
    assert(fclose(fid)==0);
    movefile([file,'.pending'],file);
end
if checkOnly
    fprintf('REFINED_SUPPORTS %d\n',count);
end
end
