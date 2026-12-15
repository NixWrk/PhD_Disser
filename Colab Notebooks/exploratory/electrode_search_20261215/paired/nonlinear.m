function nonlinear(plan)
% Independent assembly after eliminating floating electrode potentials in each disk.
p=jsondecode(fileread(plan));maxNumCompThreads(4);
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
a=p.cases;assert(numel(a)==1 && a.level==2 && strcmp(a.subject,'U2'));
assert(strcmp(trkg4_file_sha256(a.path),a.mesh_sha));
assert(strcmp(trkg4_file_sha256(a.pads),a.pads_sha));
assert(strcmp(trkg4_file_sha256(a.operators),a.op_sha));
pd=load(a.pads);m=load(a.path,'nodes_mm');n=size(m.nodes_mm,1);
d=load(a.operators);parts=cell(1,9);
for k=1:9,parts{k}=d.(sprintf('k%d',k));end
clear d
A=arm_faces(pd,m,4); arms=[1 0;0 1;0 -1;-1 0];
% The Schur complement here eliminates the four chest terminals only. Keep the arm ports.
R=sparse(n,4);D=zeros(4,1);S=sparse(n,n);
for k=1:4
 ids=double(pd.(sprintf('nodes4_%d',k)));G=pd.(sprintf('mass4_%d',k));w=sum(G,2);
 R(ids,k)=w/sum(w);D(k)=sum(w);S(ids,ids)=S(ids,ids)+G;
end
S=S-R*diag(sparse(D))*R';
B=[zeros(n,2),R*arms;arms,zeros(4,2)];B=full(B);
rho0=p.rho(:)';r0=[rho0(1)*ones(1,5),rho0(2:5)];
for i=1:numel(p.tests)
 test=p.tests(i);dest=fullfile(a.out,[test.label '_check.json']);
 if isfile(dest),q=jsondecode(fileread(dest));assert(strcmp(q.manifest,trkg4_file_sha256(plan)));continue;end
 rho=test.rho(:)';tick=tic;
 K=parts{1}/rho(1);for k=2:9,K=K+parts{k}/rho(k);end
 H=A+blkdiag(K+S,sparse(4,4));M=H(2:end,2:end);
 U=zeros(n+4,4);U(2:end,:)=decomposition((M+M')/2,'chol')\B(2:end,:);
 T=B'*U;T(3:4,3:4)=T(3:4,3:4)+arms'*diag(1./D)*arms;
 residual=norm(H(2:end,:)*U-B(2:end,:),'fro')/norm(B,'fro');
 rec=norm(T-T','fro');assert(max(residual,rec)<1e-7);
 if i==1
  assert(max(abs(rho-r0))<1e-12 && max(abs(T-p.T0),[],'all')<1e-7,'Schur reference');
 end
 delta=1000*[T(2,1)-p.T0(2,1),T(4,3)-p.T0(4,3)];
 res=struct('manifest',trkg4_file_sha256(plan),'test',test,'T',T,'dZ_mohm',delta,'qc',[residual rec]);
 fprintf('%s arm and TEPC4 %.9f %.9f mOhm %.1fs\n',test.label,delta(1),delta(2),toc(tick));
 fid=fopen([dest '.pending'],'w');assert(fid>0);fprintf(fid,'%s\n',jsonencode(res));assert(fclose(fid)==0);movefile([dest '.pending'],dest);
 clear M K H U;
end
end
