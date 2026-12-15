function solve_one(plan)
% One physical electrode set per job. Never read a completed answer as solver input.
maxNumCompThreads(4);
p=jsondecode(fileread(plan));
[pd,extra,m]=series_inputs(p);
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
for key={'zones','parts'}
    f=p.files.(key{1});
    assert(strcmp(trkg4_file_sha256(f.path),f.sha));
end
[C,P]=contact_set(p,pd,extra,m);
s=load(p.files.zones.path);
d=load(p.files.parts.path,'identity','parts','rules');
assert(d.rules(2)==4096 && strcmp(d.identity.mesh_sha256,p.files.mesh.sha));
v=d.parts(2,:);
remainder=v{1}-s.section1-s.section2-s.section3-s.section4;
parts={s.section1,s.section2,s.section3,s.section4,remainder,v{2:5}};
clear v s d remainder pd extra m;
r=p.rho(:)';
assert(numel(r)==9 && all(r>0) && all(isfinite(r)));
K=parts{1}/r(1);
for k=2:9
    K=K+parts{k}/r(k);
end
[T,J,qc]=trkg4_lateral_cem_response(K,C,parts,r,P,1:9,1);
n=numel(p.leads);
vectors=zeros(n,9);
for i=1:n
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
