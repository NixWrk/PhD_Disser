function solve_pairs(plan)
% Full CEM for each real pair. Both ports are driven separately, all four RHS share a factor.
p=jsondecode(fileread(plan));maxNumCompThreads(4);
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
for i=1:numel(p.cases)
 a=p.cases(i);job=a.job;
 assert(strcmp(trkg4_file_sha256(a.path),a.mesh_sha));
 assert(strcmp(trkg4_file_sha256(a.pads),a.pads_sha));
 fprintf('READ %s L%d %s\n',a.subject,a.level,p.mode);
 pd=load(a.pads);m=load(a.path,'nodes_mm');n=size(m.nodes_mm,1);
 if a.level==0
    assert(strcmp(trkg4_file_sha256(job.parts),job.parts_sha));
    assert(strcmp(trkg4_file_sha256(job.zones),job.zones_sha));
    s=load(job.zones);d=load(job.parts,'identity','parts','rules');
    assert(d.rules(2)==4096 && strcmp(d.identity.mesh_sha256,a.mesh_sha));
    v=d.parts(2,:);clear d;
    rem=v{1}-s.section1-s.section2-s.section3-s.section4;
    parts={s.section1,s.section2,s.section3,s.section4,rem,v{2:5}};
    clear v s rem;
 else
    assert(strcmp(trkg4_file_sha256(a.operators),a.op_sha));
    d=load(a.operators);parts=cell(1,9);
    for k=1:9,parts{k}=d.(sprintf('k%d',k));end
    clear d;
 end
 r=p.rho(:)';rho=[r(1)*ones(1,5),r(2:5)];
 if strcmp(p.mode,'mix'),rho(1:3)=1/(.9/r(1)+.1/r(5));end
 narm=4;if strcmp(p.mode,'floating'),narm=double(pd.narm);end
 if strcmp(p.mode,'chest'),narm=0;end
 if narm>0,C0=arm_faces(pd,m,narm);else,C0=sparse(n,n);end
 C0=blkdiag(C0,sparse(4,4));ports=[1 0;0 1;0 -1;-1 0];
 P=zeros(narm+4,4);if narm>0,P(1:4,1:2)=ports;end
 P(narm+(1:4),3:4)=ports;
 K=parts{1}/rho(1);for k=2:9,K=K+parts{k}/rho(k);end
 for g=double(pd.schemes(:))'
    dst=fullfile(a.out,sprintf('TEPC%d_%s.json',g,p.mode));
    if isfile(dst)
        res=jsondecode(fileread(dst));assert(strcmp(res.manifest,trkg4_file_sha256(plan)));continue;
    end
    tick=tic;C=C0;
    for k=1:4
        ids=double(pd.(sprintf('nodes%d_%d',g,k)));
        G=pd.(sprintf('mass%d_%d',g,k));w=sum(G,2);
        assert(min(eig((G+G')/2))>=-1e-14 && abs(sum(w)*pd.zc*1e6-pi*2.5^2)<1e-4);
        idx=[ids(:);n+narm+k];
        H=[G,-w;-w',sum(w)];[ii,jj,ss]=find(H);
        C=C+sparse(idx(ii),idx(jj),ss,size(C,1),size(C,1));
    end
    assert(norm(C*ones(size(C,1),1))<1e-10);
    [T,J,qc]=trkg4_lateral_cem_response(K,C,parts,rho,P,1:9,1);
    jtt=reshape(J(2,1,:),1,9);jt=reshape(J(4,3,:),1,9);
    res=struct('manifest',trkg4_file_sha256(plan),'tepc',g,'T',T,'Jarm',jtt,'Jtepc',jt,'qc',qc,'rho',rho,'subject',a.subject,'mode',p.mode,'level',a.level);
    fid=fopen([dst '.pending'],'w');assert(fid>0);fprintf(fid,'%s\n',jsonencode(res));assert(fclose(fid)==0);movefile([dst '.pending'],dst);
    fprintf('PAIR %s L%d %d %s %.8f %.8f Jarm_on_back=%.8g JH=%.6g %.1fs\n',a.subject,a.level,g,p.mode,T(2,1),T(4,3),sum(jt(1:3)),jt(8),toc(tick));
    clear C;
 end
 clear K C0 parts m pd;
end
end
