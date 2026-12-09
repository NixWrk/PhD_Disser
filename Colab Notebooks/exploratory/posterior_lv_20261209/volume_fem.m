function volume_fem(planfile)
% P1 linear-tetrahedron material updates on the original U1 posterior mesh.
% Independent four-electrode CEMs. Contact matrices are never combined.
m=jsondecode(fileread(planfile));
addpath(fullfile(m.root,'MATLAB_TRKG4_real_subjects','src'));
threads=str2double(getenv('VOLUME_FEM_THREADS'));
if ~ismember(threads,[1 2 3 4]), threads=2; end
maxNumCompThreads(threads);
assert(strcmp(trkg4_file_sha256(which('trkg4_lateral_cem_response')),m.kernel_sha256));
assert(strcmp(trkg4_file_sha256(m.geometry_file),m.geometry_sha256));
assert(isequal(m.material_order(:),{'soft_background';'lung';'bone';'heart';'fat'}));
cache=load(m.paths.shared,'parts','identity');
assert(strcmp(cache.identity.mesh_sha256,m.hashes.mesh));
assert(strcmp(cache.identity.plan_sha256,m.original_plan_sha256));
base=cache.parts;clear cache
leads={'arm','posterior'}; ids={'arm_arm_top_1x1_step100','right_L100'};
C=cell(1,2);
for li=1:2
 field=leads{li}; p=jsondecode(fileread(m.paths.([field '_plan'])));
 d=load(m.paths.([field '_contacts']),'C','plan_sha256');
 assert(strcmp(d.plan_sha256,m.hashes.([field '_plan'])));
 idx=find(strcmp({p.contacts.id},ids{li}));assert(isscalar(idx));
 assert(isequal(p.contacts(idx).roles(:),{'I+';'U+';'U-';'I-'}));
 assert(strcmp(p.shared_sha256,m.hashes.shared));C{li}=d.C{idx};clear d
end
g=load(m.geometry_file);n=size(base{2,1},1);
[u,~,indices]=unique(g.elem); e=reshape(double(indices),size(g.elem));
[a,b]=ndgrid(1:4,1:4); row=e(:,a(:)); col=e(:,b(:));
values=reshape(g.local,[],16); assert(size(values,1)==size(e,1));
assert(max(abs(sum(g.local,3)),[],'all')<1e-12);
mesh=load(m.paths.mesh,'nodes_mm');
% A P1 stiffness matrix is uniquely determined by its null constant and
% energies on the three affine coordinate functions. Verify each local block.
xyz=reshape(mesh.nodes_mm(g.elem(:),:),size(g.elem,1),4,3)*1e-3;
xyz=xyz-xyz(:,1,:); edges=permute(xyz(:,2:4,:),[2 3 1]);
v=dot(cross(edges(1,:,:),edges(2,:,:),2),edges(3,:,:),2)/6;
X=permute(xyz,[2 3 1]);
energy=pagemtimes(pagemtimes(X,'transpose',permute(g.local,[2 3 1]),'none'),X);
assert(max(abs(energy./v-eye(3)),[],'all')<1e-8);
clear mesh xyz X edges energy v
geometry=cell(2,5,5);
for qi=1:2
 qs=[1024 4096];d=g.(sprintf('d%d',qs(qi)));
 assert(all(sum(d,2)==0,'all'));
 for fi=1:5
  for k=1:5
   weights=values.*d(:,k,fi);
   geometry{qi,fi,k}=sparse(row(:),col(:),weights(:),numel(u),numel(u));
  end
 end
end
clear g row col weights values d
ports=[1 0;0 1;0 -1;-1 0];
version_hash=trkg4_file_sha256([mfilename('fullpath') '.m']);
% A cold replay checks the original five matrices and each lead's polarity.
for li=1:2
 ref=jsondecode(fileread(m.paths.([leads{li} '_baseline'])));
 r=ref.rho_ohm_m(:)'; parts=base(2,:);
 [T,J,~]=trkg4_lateral_cem_response(combine(parts,r),C{li},parts,r,ports,1:5,1);
 assert(abs(T(2,1)-ref.Z_ohm)<1e-8 && max(abs(squeeze(J(2,1,:))-ref.J_logrho_ohm(:)))<1e-8);
 fprintf('Historical %s replay Z %.12g max dJ %.3g\n',leads{li},T(2,1),max(abs(squeeze(J(2,1,:))-ref.J_logrho_ohm(:))));
end
first=find(endsWith({m.sets.set_id},'_ref'));
for si=[first setdiff(1:numel(m.sets),first,'stable')]
 set=m.sets(si); r=set.rho(:)'; label=set.set_id;
 assert(all(isfinite(r))&&all(r>0));
 for qi=[2 1]
  parts=base(qi,:);K0=combine(parts,r);
  if qi==2
   for li=1:2
    vf=fullfile(m.work,sprintf('%s_%s_voxel.local.json',label,leads{li}));
    if isfile(vf)
     old=jsondecode(fileread(vf));assert(isequal(old.rho_ohm_m(:),r(:)) && strcmp(old.code_sha256,version_hash));
    else
     [T,J,qc]=trkg4_lateral_cem_response(K0,C{li},parts,r,ports,1:5,1);
     writejson(vf,struct('set_id',label,'lead',leads{li},'rho_ohm_m',r,...
       'Z_ohm',T(2,1),'J_logrho_ohm',reshape(J(2,1,:),1,[]),'qc',qc,'code_sha256',version_hash));
    end
   end
  end
  if qi==2, factors=[3 2 4 1 5]; else, factors=[2 4]; end
  for fi=factors
   adjusted=parts;
   % Each tissue has its own update at baseline for analytical log-rho J.
   if fi==3
    for k=1:5, adjusted{k}=parts{k}+scatter(geometry{qi,fi,k},u,n); end
    K=combine(adjusted,r);
   else
    correction=combine(reshape(geometry(qi,fi,:),1,5),r);
    K=K0+scatter(correction,u,n);
   end
   for li=1:2
    path=fullfile(m.work,sprintf('%s_%s_q%d_f%d.local.json',label,leads{li},qs(qi),fi));
    if isfile(path)
     old=jsondecode(fileread(path));
     assert(isequal(old.rho_ohm_m(:),r(:)) && strcmp(old.geometry_sha256,m.geometry_sha256) && strcmp(old.code_sha256,version_hash));
     continue
    end
    timer=tic;
    active=[];if fi==3,active=1:5;end
    [T,J,qc]=trkg4_lateral_cem_response(K,C{li},adjusted,r,ports,active,1);
    z=T(2,1); jj=reshape(J(2,1,:),1,[]);
    rec=struct('set_id',label,'posture',set.posture,'lead',leads{li},'contact_id',ids{li},...
       'q',qs(qi),'volume_factor',m.factors(fi),'rho_ohm_m',r,'Z_ohm',z,'J_logrho_ohm',jj,...
       'qc',qc,'geometry_sha256',m.geometry_sha256,'code_sha256',version_hash,'plan_sha256',trkg4_file_sha256(planfile));
    if strcmp(label,'seated_ref') && fi==3 && qi==2
     epsilon=.001;zp=zeros(1,2);
     for h=1:2
      t=trkg4_lateral_cem_response(K,C{li}*exp(-(2*h-3)*epsilon),adjusted,r,ports,[],1);
      zp(h)=t(2,1);
     end
     rec.contact_ln_zc_fd_ohm=diff(zp)/(2*epsilon);
     rec.contact_fd_step=epsilon;rec.contact_fd_Z_minus_plus_ohm=zp;
     rec.contact_balance_ohm=z-sum(jj);
     assert(abs(rec.contact_balance_ohm-rec.contact_ln_zc_fd_ohm)<1e-7);
    end
    rec.seconds=toc(timer);writejson(path,rec);
    fprintf('%s %s q%d f%.3f %.12g ohm %.1fs\n',label,leads{li},qs(qi),m.factors(fi),z,rec.seconds);
   end
   clear K adjusted
  end
 end
end
end

function K=combine(parts,r)
K=parts{1}/r(1);
for k=2:5,K=K+parts{k}/r(k);end
end

function A=scatter(local,u,n)
[i,j,v]=find(local);A=sparse(double(u(i)),double(u(j)),v,n,n);
end

function writejson(path,data)
tmp=[path '.writing'];f=fopen(tmp,'w','n','UTF-8');assert(f>=0);
fprintf(f,'%s\n',jsonencode(data));fclose(f);movefile(tmp,path,'f');
end
