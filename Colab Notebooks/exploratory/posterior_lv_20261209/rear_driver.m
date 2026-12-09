function rear_driver(inputfile,only_state)
% Posterior U1, direct finite-contact fields, J in ohms per natural log(rho).
if nargin<2, only_state=""; end
m=jsondecode(fileread(inputfile)); addpath(fullfile(m.root,'MATLAB_TRKG4_real_subjects','src'));
maxNumCompThreads(4);
assert(strcmp(trkg4_file_sha256(which('trkg4_lateral_cem_response')),m.kernel_sha256));
ctx.small=load_context(m.sources.small); ctx.extended=load_context(m.sources.extended);
for k=1:numel(m.states)
    st=m.states(k); rho=st.rho(:)'; id=[st.pose '_ref'];
    [~,p]=direct(m,ctx,rho,60);
    files={p};
    for s=[140 200 100]
        old=st.imported([st.imported.size]==s);
        assert(isscalar(old) && strcmp(trkg4_file_sha256(old.path),old.sha256));
        files{end+1}=old.path; %#ok<AGROW>
    end
    data=make_set(m,id,st.pose,rho,files,0,0);
    target(k,:)=data.F(1:3); %#ok<AGROW>
end
for scenario=["h1p5","q6","h3"]
    for k=1:numel(m.states)
        if strlength(only_state)>0 && only_state~=string(m.states(k).pose)+"_"+scenario, continue; end
        ok=fit(m,ctx,m.states(k),scenario,target(k,:));
        if ~ok && scenario=="q6", fit(m,ctx,m.states(k),"q7",target(k,:)); end
    end
end
if strlength(only_state)>0, return; end
for k=1:numel(m.states)
    st=m.states(k); rho=st.rho(:)'; rho(2)=12;
    [~,path]=direct(m,ctx,rho,60);
    write_json(fullfile(m.work,['extra_' st.pose '_alt.local.json']), ...
        struct('pose',st.pose,'id',[st.pose '_alt'],'file',path,'sha256',trkg4_file_sha256(path)));
end
end

function ctx=load_context(src)
verify(src.plan,src.plan_sha256); plan=jsondecode(fileread(src.plan));
verify(plan.mesh_path,src.mesh_sha256); verify(src.shared_file,src.shared_sha256);
verify(src.contacts_file,src.contacts_sha256);
assert(isequal(string(plan.material_order(:))',["soft_background","lung","bone","heart","fat"]));
d=load(src.shared_file,'parts','identity'); assert(strcmp(d.identity.mesh_sha256,src.mesh_sha256));
assert(strcmp(d.identity.plan_sha256,src.plan_sha256)); parts=d.parts(2,:); clear d
d=load(src.contacts_file,'C','plan_sha256'); assert(strcmp(d.plan_sha256,src.plan_sha256));
ctx=struct('parts',{parts},'C',{d.C},'ids',{{plan.contacts.id}},'source',src);
end

function verify(path,expected)
assert(strcmp(trkg4_file_sha256(path),expected),'Source SHA mismatch: %s',path);
end

function [r,path]=direct(m,ctx,rho,s)
family='small'; if s==200, family='extended'; end
c=ctx.(family); key=reshape(num2hex(rho(:))',1,[]);
path=fullfile(m.work,sprintf('field_%d_%s.local.json',s,key)); id=sprintf('right_L%d',s);
if isfile(path)
    r=jsondecode(fileread(path));
    assert(isequal(r.rho_ohm_m(:)',rho) && r.size_mm==s && strcmp(r.id,id));
    verify_identity(r,m,c); return
end
write_json(fullfile(m.work,'current.local.json'),struct('family',family,'size_mm',s));
started=tic; ix=find(strcmp(c.ids,id)); assert(isscalar(ix));
K=c.parts{1}/rho(1);
for t=2:5, K=K+c.parts{t}/rho(t); end
[T,J,qc]=trkg4_lateral_cem_response(K,c.C{ix},c.parts,rho,[1 0;0 1;0 -1;-1 0],1:5,1);
r=struct('family',family,'id',id,'size_mm',s,'rho_ohm_m',rho,'Z_ohm',T(2,1), ...
    'J_logrho_ohm',reshape(J(2,1,:),1,5),'qc',qc,'seconds',toc(started), ...
    'mesh_sha256',c.source.mesh_sha256,'contacts_sha256',c.source.contacts_sha256, ...
    'shared_sha256',c.source.shared_sha256,'plan_sha256',c.source.plan_sha256,'kernel_sha256',m.kernel_sha256);
write_json(path,r);
fprintf('DIRECT %s %d mm F %.12f elapsed %.2f s\n',family,s,r.Z_ohm,r.seconds);
end

function verify_identity(r,m,c)
for key={'mesh_sha256','contacts_sha256','shared_sha256','plan_sha256'}
    assert(strcmp(r.(key{1}),c.source.(key{1})));
end
assert(strcmp(r.kernel_sha256,m.kernel_sha256) && r.qc.reciprocity_ohm<1e-7 && r.qc.system_relative_residual<1e-7);
end

function out=make_set(m,id,pose,rho,files,nfix,nfree)
sizes=m.sizes(1:numel(files))'; F=zeros(size(sizes)); J=zeros(numel(files),5);
hashes=cell(size(files));
for i=1:numel(files)
    r=jsondecode(fileread(files{i})); hashes{i}=trkg4_file_sha256(files{i});
    assert(isequal(r.rho_ohm_m(:)',rho) && r.size_mm==sizes(i));
    F(i)=r.Z_ohm; J(i,:)=r.J_logrho_ohm(:)';
end
out=struct('id',id,'pose',pose,'rho',rho,'sizes',sizes,'F',F,'cond2',cond(J(1:3,[1 5 2])), ...
    'files',{files},'hashes',{hashes},'iterations',nfix+nfree,'fixed_steps',nfix,'free_steps',nfree);
write_json(fullfile(m.work,['set_' id '.local.json']),out);
fprintf('SET %s rho %.15g %.15g %.15g %.15g %.15g sizes %d\n',id,rho,numel(files));
end

function [v,n]=trial(m,ctx,id,rho,target,phase,n)
n=n+1; sizes=[60 140 200]; F=zeros(1,3); J=zeros(3,5); files=cell(1,3);
for i=1:3
    [r,files{i}]=direct(m,ctx,rho,sizes(i));
    F(i)=r.Z_ohm; J(i,:)=r.J_logrho_ohm(:)';
end
v=struct('id',id,'trial',n,'phase',phase,'rho',rho,'F',F,'delta',F-target, ...
    'J',J,'cond2',cond(J(:,[1 5 2])),'files',{files});
write_json(fullfile(m.work,sprintf('trial_%s_%03d.local.json',id,n)),v);
fprintf('TRIAL %s %d %s delta %.7g %.7g %.7g cond %.6g\n',id,n,phase,v.delta,v.cond2);
end

function success=fit(m,ctx,st,scenario,target)
id=[st.pose '_' char(scenario)]; rho=st.rho(:)'; q=rho(5)/rho(1);
nfix=0; nfree=0; tol=0.03; active=[1 5 2]; test_q=startsWith(scenario,"q");
if test_q
    requested=str2double(extractAfter(scenario,1));
    ref=jsondecode(fileread(fullfile(m.work,['set_' st.pose '_ref.local.json'])));
    baseJ=zeros(3,5);
    for i=1:3
        r=jsondecode(fileread(ref.files{i})); baseJ(i,:)=r.J_logrho_ohm(:)';
    end
    % Predict the first constrained state from the reference fields alone.
    A=[baseJ(:,1)+baseJ(:,5),baseJ(:,2)];
    dx=A\(-baseJ(:,5)*log(requested/q));
    q=requested; cand=rho; cand([1 2])=rho([1 2]).*exp(dx');
    cand(5)=q*cand(1);
    if feasible(cand), rho=cand; nfix=1; else, rho(5)=q*rho(1); end
    phase='prespecified_q_predictor';
else
    if scenario=="h1p5", rho(4)=1.5; else, rho(4)=3; end
    phase='unchanged_wall_lung';
end
[v,n]=trial(m,ctx,id,rho,target,phase,0);
best=v; bestcounts=[nfix nfree]; reason='iteration_limit';
for it=1:8
    if norm(best.delta,inf)<=tol, break; end
    A=[v.J(:,1)+v.J(:,5),v.J(:,2)];
    if cond(A)>1e8, reason='ill_conditioned_fixed_q'; break; end
    dx=A\(-v.delta');
    % Constrained LS step when the lung upper bound is active.
    dx(2)=min(dx(2),log(17/v.rho(2)));
    dx(1)=A(:,1)\(-v.delta'-A(:,2)*dx(2));
    if norm(dx,inf)<1e-5, reason='fixed_q_stationary'; break; end
    improved=false; alpha=min(1,1/norm(dx,inf));
    for backtrack=1:6
        cand=v.rho;
        cand([1 2])=cand([1 2]).*exp(alpha*dx'); cand(2)=min(17,cand(2)); cand(5)=q*cand(1);
        if feasible(cand)
            [w,n]=trial(m,ctx,id,cand,target,'fixed_q_least_squares',n);
            if norm(w.delta,inf)<=tol || norm(w.delta)<norm(v.delta)
                v=w; nfix=nfix+1; improved=true;
                if norm(v.delta,inf)<norm(best.delta,inf), best=v; bestcounts=[nfix nfree]; end
                break
            end
        end
        alpha=alpha/2;
    end
    if ~improved, reason='fixed_q_no_improvement'; break; end
end
% At the active lung bound, LS minimizes the sum of squares. A common
% soft/fat step can instead minimize the largest of the three mismatches.
if norm(best.delta,inf)>tol && best.rho(2)==17
    slope=best.J(:,1)+best.J(:,5);
    loss=@(x) norm(best.delta'+slope*x,inf);
    xmax=min(1,log(best.rho(2)/best.rho(1)));
    x=fminbnd(loss,-1,xmax,optimset('TolX',1e-12,'Display','off'));
    if loss(x)<norm(best.delta,inf)-1e-8
        cand=best.rho; cand(1)=cand(1)*exp(x); cand(5)=q*cand(1);
        if feasible(cand)
            [w,n]=trial(m,ctx,id,cand,target,'fixed_q_lung_bound_minimax',n);
            if norm(w.delta,inf)<norm(best.delta,inf)
                nfix=bestcounts(1)+1; v=w; best=w; bestcounts=[nfix nfree];
            end
        end
    end
end
% The weak third mode is available only in the heart scenarios and only
% after a two-parameter direct fit has missed the per-channel tolerance.
for it=1:8
    if test_q || norm(best.delta,inf)<=tol, break; end
    A=v.J(:,active);
    if ~isfinite(v.cond2) || v.cond2>1e10, reason='ill_conditioned'; break; end
    step=(A\(-v.delta'))'; alpha=min(1,1/max(abs(step)));
    if step(3)>0, alpha=min(alpha,log(17/v.rho(2))/step(3)); end
    improved=false;
    for backtrack=1:10
        if alpha*norm(step,inf)<1e-9, break; end
        cand=v.rho; cand(active)=cand(active).*exp(alpha*step);
        cand(2)=min(cand(2),17);
        if feasible(cand)
            [w,n]=trial(m,ctx,id,cand,target,'free_newton',n);
            if norm(w.delta)<norm(v.delta)
                v=w; nfree=nfree+1; improved=true;
                if norm(v.delta,inf)<norm(best.delta,inf), best=v; bestcounts=[nfix nfree]; end
                break
            end
        end
        alpha=alpha/2;
    end
    if ~improved, reason='bounded_step_no_improvement'; break; end
end
success=norm(best.delta,inf)<=tol;
if success, reason='per_channel_tolerance'; end
write_json(fullfile(m.work,['status_' id '.local.json']),struct('id',id,'matched',success, ...
    'reason',reason,'best_delta',best.delta,'best_rho',best.rho,'best_trial',best.trial, ...
    'trial_count',n,'fixed_steps',nfix,'free_steps',nfree));
if success
    files=best.files;
    make_set(m,id,st.pose,best.rho,files,bestcounts(1),bestcounts(2));
    [~,files{4}]=direct(m,ctx,best.rho,100);
    make_set(m,id,st.pose,best.rho,files,bestcounts(1),bestcounts(2));
end
end

function ok=feasible(rho)
ok=all(isfinite(rho)) && all(rho>0) && rho(1)<rho(2) && rho(2)<=17 && rho(1)<rho(5);
end

function write_json(path,val)
temp=[path '.writing']; f=fopen(temp,'w','n','UTF-8'); assert(f>=0);
fprintf(f,'%s\n',jsonencode(val)); fclose(f); movefile(temp,path,'f');
end
