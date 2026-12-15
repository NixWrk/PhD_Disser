function replay_arms(plan)
% Recompute the published fixed-geometry numerical control before changing tissue labels.
p=jsondecode(fileread(plan));maxNumCompThreads(4);
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
for i=1:numel(p.jobs)
 a=p.jobs(i);
 for key={'mesh','cem','parts'}
    k=key{1};assert(strcmp(trkg4_file_sha256(a.(k)),a.([k '_sha'])));
 end
 d=load(a.parts,'identity','parts','rules');
 assert(isequal(d.rules(:)',[1024 4096]) && strcmp(d.identity.mesh_sha256,a.mesh_sha));
 assert(strcmp(d.identity.cem_sha256,a.cem_sha));
 cc=load(a.cem,'result');sc=cc.result.scenarios;
 ix=find(cellfun(@(s)strcmp(s.id,'L60_TT1x1_ttrkg'),sc));assert(isscalar(ix));s=sc{ix};
 [ok,idx]=ismember(a.groups,{s.ports.id});assert(all(ok));
 P=zeros(numel(s.ports),4);P(idx,:)=[1 0 0 0;0 1 0 0;0 -1 0 0;-1 0 0 0;0 0 1 0;0 0 0 1;0 0 0 -1;0 0 -1 0];
 for q=[2,1]
    out=fullfile(p.work,sprintf('%s_original_q%d.json',a.subject,d.rules(q)));
    if isfile(out),r=jsondecode(fileread(out));assert(strcmp(r.manifest,trkg4_file_sha256(plan)));continue;end
    fprintf('BEGIN %s q%d\n',a.subject,d.rules(q));tick=tic;
    rho=p.rho(:)';parts=d.parts(q,:);K=parts{1}/rho(1);
    for k=2:5,K=K+parts{k}/rho(k);end
    [T,J,qc]=trkg4_lateral_cem_response(K,s.grouped_contact_matrix_SI,parts,rho,P,1:5,1);
    saved=jsondecode(fileread(a.answers{q}));
    assert(saved.rule==d.rules(q)&&max(abs(saved.rho_ohm_m(:)-rho(:)))<1e-12);
    err=max(abs(T-saved.transfer_matrix_ohm),[],'all');
    errj=max(abs(J(:,:,[1 2 4 5])-saved.jacobian_logrho),[],'all');
    fprintf('CONTROL %s q%d: Z=%.9g max(T)=%.3g max(J)=%.3g %.1fs\n',a.subject,d.rules(q),T(2,1),err,errj,toc(tick));
    assert(max(err,errj)<1e-7);
    r=struct('manifest',trkg4_file_sha256(plan),'T',T,'J',J,'qc',qc,'err',err,'errj',errj);
    fid=fopen(out,'w');assert(fid>0);fprintf(fid,'%s\n',jsonencode(r));assert(fclose(fid)==0);
    clear K parts;
 end
 clear d cc sc s;
end
end
