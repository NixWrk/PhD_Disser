function trkg4_layer_phantom(jobfile)
% Canonical EIDORS bulk assembly; controlled finite uniform-flux contacts.
j=jsondecode(fileread(jobfile));addpath(fullfile(j.root,'MATLAB_TRKG4_real_subjects','src'));
cfg=trkg4_config('nik');trkg4_prepare_runtime(cfg);maxNumCompThreads(3);
meshfile=fullfile(j.work,'mesh.mat');M=load(meshfile);source_mesh_sha256=trkg4_file_sha256(meshfile);
used=unique(M.elems(:));map=zeros(size(M.nodes_mm,1),1);map(used)=1:numel(used);
isolated_control_points_removed=size(M.nodes_mm,1)-numel(used);
f=eidors_obj('fwd_model','controlled layer phantom');f.nodes=M.nodes_mm(used,:)/1000;
f.elems=map(M.elems);f.boundary=map(M.boundary);assert(all(f.boundary>0,'all'));
f.gnd_node=1;f.electrode=struct([]);f.stimulation=struct([]);f.normalize_measurements=0;
f.solve=@fwd_solve_1st_order;f.system_mat=@system_mat_1st_order;f.jacobian=@jacobian_adjoint;
F=system_mat_fields(f);n=size(f.nodes,1);Q=sparse(n,6);sizes=[60,100,140];
for c=1:3
 centers=[-sizes(c)/2,-sizes(c)/4,sizes(c)/4,sizes(c)/2];W=sparse(n,4);
 for e=1:4
  ix=find(abs(M.contact_x_mm-centers(e))<1e-9);assert(numel(ix)==1);faces=map(M.contact_faces{ix});
  a=f.nodes(faces(:,1),:);b=f.nodes(faces(:,2),:);cc=f.nodes(faces(:,3),:);
  area=vecnorm(cross(b-a,cc-a,2),2,2)/2;
  weights=accumarray(faces(:),repmat(area/3,3,1),[n,1]);W(:,e)=weights/sum(area);
 end
 Q(:,2*c-1:2*c)=W*[1 0;0 1;0 -1;-1 0];
end
clear M f W weights;
for k=1:numel(j.jobs)
 p=jsondecode(fileread(j.jobs{k}));assert(strcmp(p.mesh_sha256,source_mesh_sha256));
 parts=cell(2,3);
 for q=1:2
  d=load(fullfile(p.work,sprintf('fractions_q%d.mat',p.quadrature(q))),'fractions');assert(all(sum(d.fractions,2)==1));
  for m=1:3,w=repelem(d.fractions(:,m),3);B=spdiags(sqrt(w),0,numel(w),numel(w))*F;parts{q,m}=B'*B;end
 end
 clear d w B;
 for contrast=0:1
  for phase=-1:1
   output=fullfile(p.work,sprintf('fat%d_phase%d.local.json',contrast,phase));if isfile(output),continue;end
   rho=p.rho_soft_lung_fat(:)'.*exp(phase*p.direction_logrho(:)');if ~contrast,rho(3)=rho(1);end
   [z,J,qc]=solve(parts(2,:),rho,Q);coarse=[];if phase==0,coarse=solve(parts(1,:),rho,Q);end
   writejson(output,struct('rho_ohm_m',rho,'Z_ohm',z,'J_logrho_ohm',J,'coarse_Z_ohm',coarse,'qc',qc,...
    'fat_contrast',contrast,'phase',phase,'plan_sha256',trkg4_file_sha256(j.jobs{k}),...
    'source_mesh_sha256',source_mesh_sha256,'field_kernel_sha256',trkg4_file_sha256(which('system_mat_fields')),...
    'producer_sha256',trkg4_file_sha256([mfilename('fullpath') '.m']),...
    'isolated_control_points_removed',isolated_control_points_removed));
   fprintf('PHANTOM %s %s %s fat%d phase%d\n',p.subject,p.side,p.structure,contrast,phase);
  end
 end
 clear parts;
end
writejson(fullfile(j.work,'complete.local.json'),struct('completed',true,'structures',numel(j.jobs),'source_mesh_sha256',source_mesh_sha256));
end

function [z,J,qc]=solve(parts,rho,Q)
n=size(Q,1);K=parts{1}/rho(1);for m=2:3,K=K+parts{m}/rho(m);end
free=2:n;A=K(free,free);U=zeros(n,6);U(free,:)=decomposition((A+A')/2,'chol')\Q(free,:);
T=full(Q'*U);z=diag(T(2:2:end,1:2:end));J=zeros(3,3);
for m=1:3,J(:,m)=sum(U(:,2:2:end).*(parts{m}*U(:,1:2:end)),1)'/rho(m);end
res=norm(K(free,:)*U-Q(free,:),'fro')/norm(Q(free,:),'fro');rec=max(abs(T-T'),[],'all');hom=max(abs(sum(J,2)-z));
assert(res<1e-7&&rec<1e-7&&hom<1e-7);qc=struct('system_relative_residual',res,'reciprocity_ohm',rec,'homogeneous_identity_error_ohm',hom);
end
function writejson(path,d)
t=[path '.writing'];f=fopen(t,'w','n','UTF-8');assert(f>=0);fprintf(f,'%s\n',jsonencode(d));fclose(f);movefile(t,path,'f');
end
