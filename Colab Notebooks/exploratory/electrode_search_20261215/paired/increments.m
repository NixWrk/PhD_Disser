function increments(plan)
% Central changes in log resistivity. Solve the auxiliary fields independently
% of the saved adjoints. Only the four chest terminals are eliminated.
p=jsondecode(fileread(plan));maxNumCompThreads(4);
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
assert(strcmp(p.inc,trkg4_file_sha256(which('increments'))));
assert(strcmp(p.arm_faces_m,trkg4_file_sha256(which('arm_faces'))));
for i=1:numel(p.cases)
 a=p.cases(i);assert(a.level==2);
 assert(strcmp(trkg4_file_sha256(a.path),a.mesh_sha));
 assert(strcmp(trkg4_file_sha256(a.pads),a.pads_sha));
 assert(strcmp(trkg4_file_sha256(a.operators),a.op_sha));
 pd=load(a.pads);m=load(a.path,'nodes_mm');n=size(m.nodes_mm,1);
 d=load(a.operators);r=p.rho(:)';
 parts={(d.k1+d.k2+d.k3)/r(1),(d.k4+d.k5)/r(1),d.k6/r(2),d.k7/r(3),d.k8/r(4),d.k9/r(5)};
 clear d
 K=parts{1};for v=2:6,K=K+parts{v};end
 C=arm_faces(pd,m,4);P=[1 0;0 1;0 -1;-1 0];H0=C+blkdiag(K,sparse(4,4));clear C K
 for g=double(pd.schemes(:))'
  dest=fullfile(a.out,sprintf('TEPC%d_increments.json',g));
  if isfile(dest),q=jsondecode(fileread(dest));assert(strcmp(q.manifest,trkg4_file_sha256(plan)));continue;end
  tic;R=sparse(n,4);D=zeros(4,1);S=sparse(n,n);
  for k=1:4
   ids=double(pd.(sprintf('nodes%d_%d',g,k)));G=pd.(sprintf('mass%d_%d',g,k));w=sum(G,2);
   R(ids,k)=w/sum(w);D(k)=sum(w);S(ids,ids)=S(ids,ids)+G;
  end
  H=H0+blkdiag(S-R*diag(sparse(D))*R',sparse(4,4));
  H=H(2:end,2:end);H=(H+H')/2;
  B=full([zeros(n,2),R*P;P,zeros(4,2)]);B=B(2:end,:);
  L=decomposition(H,'chol');U=L\B;T=B'*U;
  T(3:4,3:4)=T(3:4,3:4)+P'*diag(1./D)*P;
  ref=jsondecode(fileread(fullfile(a.out,sprintf('TEPC%d_active.json',g))));
  assert(max(abs(T-ref.T),[],'all')<1.e-7);
  resid=norm(H*U-B,'fro')/norm(B,'fro');
  coeffs=zeros(6,2,3);
  for v=1:6
   if v==2,E=parts{1}+parts{2};else,E=parts{v};end
   E=blkdiag(E(2:end,2:end),sparse(4,4));
   F=E*U;W=L\F;
   resid=max(resid,norm(H*W-F,'fro')/norm(F,'fro'));
   % B'W is a new terminal response. Do not import the saved derivative.
   M=cat(3,B'*W,W'*F,W'*(E*W));
   coeffs(v,1,:)=M(2,1,:);coeffs(v,2,:)=M(4,3,:);
   clear W E F
  end
  assert(resid<1.e-7);
  result=struct('manifest',trkg4_file_sha256(plan),'tepc',g,'subject',a.subject,'T',T,'series',coeffs,'residual',resid);
  fid=fopen([dest '.pending'],'w');assert(fid>0);fprintf(fid,'%s\n',jsonencode(result));assert(fclose(fid)==0);movefile([dest '.pending'],dest);
  fprintf('%s %d increments %.2fs %.2e\n',a.subject,g,toc,resid);clear L H B U
 end
 clear H0 parts
end
end
