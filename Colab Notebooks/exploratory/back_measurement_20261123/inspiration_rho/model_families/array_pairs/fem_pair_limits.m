function fem_pair_limits(manifestfile)
% Only canonical full CEM; numerical interpolation proposes points, never fields.
m=jsondecode(fileread(manifestfile));addpath(fullfile(m.root,'MATLAB_TRKG4_real_subjects','src'));maxNumCompThreads(4);
m.manifest_sha256=trkg4_file_sha256(manifestfile);
assert(strcmp(trkg4_file_sha256(which('fem_pair_limits')),m.matlab_sha256));
assert(strcmp(trkg4_file_sha256(which('trkg4_lateral_cem_response')),m.kernel_sha256));
for ji=1:numel(m.jobs)
 job=m.jobs(ji);folder=fullfile(m.work,job.participant);if ~isfolder(folder),mkdir(folder);end;started=tic;
 cachefile=fullfile(folder,'cache.local.json');
 if isfile(cachefile),cache=jsondecode(fileread(cachefile));assert(strcmp(cache.manifest_sha256,m.manifest_sha256));
 else,cache=struct('manifest_sha256',m.manifest_sha256,'rows',job.imports(:),'requests',struct([]),'new_full_solves',0);end
 % Recover a completed field if a prior run stopped before saving the cache.
 while true
  orphan=fullfile(folder,sprintf('solve_%04d.local.json',cache.new_full_solves+1));
  if ~isfile(orphan),break;end
  r=jsondecode(fileread(orphan));assert(strcmp(r.source,orphan));
  assert(strcmp(r.provenance,'array_pair_limits_full_CEM') && strcmp(r.manifest_sha256,m.manifest_sha256));
  r=rmfield(r,'manifest_sha256');r.source_sha256=trkg4_file_sha256(orphan);
  assert(isempty(find_cached(cache,r.family,r.rho_ohm_m,r.size_mm)));
  cache.rows=[cache.rows(:);r];cache.new_full_solves=cache.new_full_solves+1;
 end
 for ri=1:numel(cache.rows)
  r=cache.rows(ri);
  assert(strcmp(trkg4_file_sha256(r.source),r.source_sha256));
  saved=jsondecode(fileread(r.source));
  assert(isequal(saved.rho_ohm_m(:),r.rho_ohm_m(:)) && isequal(saved.J_logrho_ohm(:),r.J_logrho_ohm(:)));
  assert(isequal(saved.Z_ohm,r.Z_ohm) && isequal(saved.qc,r.qc) && strcmp(saved.id,r.id) && saved.size_mm==r.size_mm);
  cache.rows(ri).rho_ohm_m=r.rho_ohm_m(:)';cache.rows(ri).J_logrho_ohm=r.J_logrho_ohm(:)';
 end
 cache.rows=cache.rows(:);contexts=struct();contexts.small=context(job.sources.small);contexts.extended=context(job.sources.extended);
 [user,system]=memory;writejson(fullfile(folder,'memory_loaded.local.json'),struct('matlab_bytes',user.MemUsedMATLAB,'available_physical_bytes',system.PhysicalMemory.Available));
 for si=1:numel(job.states)
  st=job.states(si);ctx=struct('m',m,'folder',folder,'participant',job.participant,'contexts',contexts);
  for name={'small','extended'}
   family=name{1};parts=ctx.contexts.(family).parts;
   A=parts{1}/st.rho_fixed(1);for k=[3 4 5],A=A+parts{k}/st.rho_fixed(k);end
   ctx.contexts.(family).fixed=A;
  end
  clear A parts;
  for pi=1:size(m.fit_pairs,1)
   spec=m.fit_pairs(pi,:);a=spec(1);b=spec(2);held=spec(3);file=fullfile(folder,sprintf('%s__%d_%d.local.json',st.id,a,b));
   if isfile(file),data=jsondecode(fileread(file));assert(strcmp(data.manifest_sha256,m.manifest_sha256));if data.complete,continue;end
   else,data=struct('manifest_sha256',m.manifest_sha256,'profile',struct([]),'result',struct([]),'complete',false,'stationary_iterations',0);end
   grid=st.grid_ohm_m(:)';
   % Add all existing exact nodes shared by the two training sizes.
   % No availability, impedance or residual of the third size enters this grid.
   famB='small';if b==200,famB='extended';end
   for ri=1:numel(cache.rows)
    r=cache.rows(ri);q=r.rho_ohm_m(2);rho=st.rho_fixed(:)';rho(2)=q;
    if r.size_mm==a && q>=st.lower && q<=st.upper && isequal(r.rho_ohm_m,rho) && ~isempty(find_cached(cache,famB,rho,b))
     grid(end+1)=q;
    end
   end
   for q=unique(grid),[~,data,cache]=pair(ctx,cache,data,st,a,b,held,q,file);end
   [~,ord]=sort([data.profile.rho_lung_ohm_m]);nodes=data.profile(ord);
   for ni=1:numel(nodes)-1
    if nodes(ni).gradient_logrho_ohm2 < -m.gradient_tolerance_ohm2 && nodes(ni+1).gradient_logrho_ohm2 > m.gradient_tolerance_ohm2
     [data,cache]=refine(ctx,cache,data,st,a,b,held,nodes(ni),nodes(ni+1),file);
    end
   end
   [~,ix]=min([data.profile.objective_ohm2]);p=data.profile(ix);q=p.rho_lung_ohm_m;
   if q==st.lower,solution='lower';status='lower_boundary_given_condition';assert(p.gradient_logrho_ohm2>=-m.gradient_tolerance_ohm2);
   elseif q==st.upper,solution='upper';status='upper_boundary_given_condition';assert(p.gradient_logrho_ohm2<=m.gradient_tolerance_ohm2);
   else,solution='interior';assert(abs(p.gradient_logrho_ohm2)<=m.gradient_tolerance_ohm2,'Interior stationarity unresolved; keep all points');status='conditional_interior_stationary_minimum';end
   [holdout,cache]=field(ctx,cache,st,q,held,a,b,'heldout_after_selection');predictions=[p.fields(:);holdout];[~,ix]=sort([predictions.size_mm]);predictions=predictions(ix);
   data.result=struct('train_a_mm',a,'train_b_mm',b,'heldout_mm',held,'rho_lung_ohm_m',q,'objective_ohm2',p.objective_ohm2,...
    'gradient_logrho_ohm2',p.gradient_logrho_ohm2,'lung_solution',solution,'fit_status',status,'predictions',predictions,'complete',true,...
    'profile_nodes',numel(data.profile),'minimum_sampled_gradient_ohm2',min([data.profile.gradient_logrho_ohm2]),...
    'maximum_sampled_gradient_ohm2',max([data.profile.gradient_logrho_ohm2]),'stationary_iterations',data.stationary_iterations);
   data.complete=true;writejson(file,data);
   fprintf('FIT %s %s %d/%d -> %d r %.12g %s SSE %.10g g %.4g\n',job.participant,st.id,a,b,held,q,solution,p.objective_ohm2,p.gradient_logrho_ohm2);
  end
  clear ctx;
 end
 writejson(fullfile(folder,'complete.local.json'),struct('completed',true,'new_full_solves',cache.new_full_solves,'requests',numel(cache.requests),'seconds',toc(started)));
 fprintf('COMPLETE %s new solves %d seconds %.1f\n',job.participant,cache.new_full_solves,toc(started));clear contexts cache;
end
end

function ctx=context(src)
assert(strcmp(trkg4_file_sha256(src.plan),src.plan_sha256));p=jsondecode(fileread(src.plan));
assert(strcmp(trkg4_file_sha256(p.mesh_path),src.mesh_sha256));assert(strcmp(trkg4_file_sha256(src.shared_file),src.shared_sha256));assert(strcmp(trkg4_file_sha256(src.contacts_file),src.contacts_sha256));
d=load(src.shared_file,'parts','identity');assert(strcmp(d.identity.mesh_sha256,src.mesh_sha256)&&strcmp(d.identity.plan_sha256,src.plan_sha256));parts=d.parts(2,:);clear d;
d=load(src.contacts_file,'C','plan_sha256');assert(strcmp(d.plan_sha256,src.plan_sha256));ctx=struct('parts',{parts},'C',{d.C},'plan',p);
end

function row=find_cached(cache,family,rho,spacing)
row=[];
for i=numel(cache.rows):-1:1
 r=cache.rows(i);if strcmp(r.family,family)&&r.size_mm==spacing&&isequal(r.rho_ohm_m(:)',rho(:)'),row=r;return;end
end
end

function [row,cache]=field(ctx,cache,st,q,spacing,a,b,role)
assert(isscalar(q)&&isfinite(q)&&q>=st.lower&&q<=st.upper&&st.lower==st.rho_fixed(1),'REQUEST OUTSIDE FIXED LOWER..CAP');
rho=st.rho_fixed(:)';rho(2)=q;family='small';if spacing==200,family='extended';end
row=find_cached(cache,family,rho,spacing);hit=~isempty(row);
if ~hit
 c=ctx.contexts.(family);K=c.fixed+c.parts{2}/q;id=sprintf('right_L%d',spacing);ci=find(strcmp({c.plan.contacts.id},id));assert(isscalar(ci));timer=tic;
 [T,J,qc]=trkg4_lateral_cem_response(K,c.C{ci},c.parts,rho,[1 0;0 1;0 -1;-1 0],1:5,1);
 row=cache.rows(1);row.family=family;row.id=id;row.size_mm=spacing;row.rho_ohm_m=rho;row.Z_ohm=T(2,1);row.J_logrho_ohm=reshape(J(2,1,:),1,[]);
 row.qc=qc;row.seconds=toc(timer);row.provenance='array_pair_limits_full_CEM';row.purpose=sprintf('%s_%d_%d_%s',st.id,a,b,role);row.source_sha256='';
 cache.new_full_solves=cache.new_full_solves+1;row.source=fullfile(ctx.folder,sprintf('solve_%04d.local.json',cache.new_full_solves));saved=row;saved.manifest_sha256=ctx.m.manifest_sha256;writejson(row.source,saved);
 row.source_sha256=trkg4_file_sha256(row.source);cache.rows=[cache.rows;row];
 fprintf('SOLVE %s %s L%d r %.12g Z %.12g seconds %.1f total %d\n',ctx.participant,st.id,spacing,q,row.Z_ohm,row.seconds,cache.new_full_solves);
end
assert(isequal(row.rho_ohm_m,rho)&&row.qc.system_relative_residual<1e-7&&row.qc.reciprocity_ohm<1e-7);
cache.requests=[cache.requests;struct('state',st.id,'lower',st.lower,'r',q,'size_mm',spacing,'train_a_mm',a,'train_b_mm',b,'role',role,'cache_hit',hit,'source_sha256',row.source_sha256)];
writejson(fullfile(ctx.folder,'cache.local.json'),cache);
end

function [p,data,cache]=pair(ctx,cache,data,st,a,b,held,q,file)
if ~isempty(data.profile),ix=find([data.profile.rho_lung_ohm_m]==q,1);if ~isempty(ix),p=data.profile(ix);return;end;end
[x,cache]=field(ctx,cache,st,q,a,a,b,'train');[y,cache]=field(ctx,cache,st,q,b,a,b,'train');
ia=find(st.target_sizes_mm==a);ib=find(st.target_sizes_mm==b);assert(isscalar(ia)&&isscalar(ib));
e=[x.Z_ohm-st.target_Z_ohm(ia),y.Z_ohm-st.target_Z_ohm(ib)];
p=struct('rho_lung_ohm_m',q,'objective_ohm2',sum(e.^2),'gradient_logrho_ohm2',2*sum(e.*[x.J_logrho_ohm(2),y.J_logrho_ohm(2)]),'fields',[x;y]);
data.profile=[data.profile;p];writejson(file,data);
fprintf('PROFILE %s %s %d/%d r %.12g SSE %.10g g %.6g\n',ctx.participant,st.id,a,b,q,p.objective_ohm2,p.gradient_logrho_ohm2);
end

function [data,cache]=refine(ctx,cache,data,st,ta,tb,held,a,b,file)
for it=1:ctx.m.maximum_stationary_iterations
 xa=log(a.rho_lung_ohm_m);xb=log(b.rho_lung_ohm_m);dx=xb-xa;
 fun=@(t)(2*t.^3-3*t.^2+1)*a.objective_ohm2+(t.^3-2*t.^2+t)*dx*a.gradient_logrho_ohm2+(-2*t.^3+3*t.^2)*b.objective_ohm2+(t.^3-t.^2)*dx*b.gradient_logrho_ohm2;
 t=fminbnd(fun,0,1,optimset('TolX',1e-10,'Display','off'));if t<=1e-6||t>=1-1e-6,t=.5;end
 q=exp(xa+t*dx);[p,data,cache]=pair(ctx,cache,data,st,ta,tb,held,q,file);data.stationary_iterations=data.stationary_iterations+1;writejson(file,data);
 if abs(p.gradient_logrho_ohm2)<=ctx.m.gradient_tolerance_ohm2,return;end
 if p.gradient_logrho_ohm2<0,a=p;else,b=p;end
end
error('Stationarity not converged within iteration budget; exact points retained');
end

function writejson(path,value)
tmp=[path '.writing'];f=fopen(tmp,'w','n','UTF-8');assert(f>=0);fprintf(f,'%s\n',jsonencode(value));fclose(f);movefile(tmp,path,'f');
end
