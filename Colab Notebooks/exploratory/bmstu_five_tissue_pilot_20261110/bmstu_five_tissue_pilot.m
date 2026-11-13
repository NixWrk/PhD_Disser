function bmstu_five_tissue_pilot(mode, work, output, ids, threads, gpuIndex)
% Three BMSTU mounts on the frozen refined mesh. Reuse the canonical FEM kernels.
project=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
addpath(fullfile(project,'MATLAB_TRKG4_real_subjects','src'));
addpath(fullfile(project,'MATLAB_TRKG4_real_subjects','tools'));
maxNumCompThreads(threads);
plan=jsondecode(fileread(fullfile(work,'plan.local.json')));
ports=[1,0;0,1;0,-1;-1,0];
if strcmp(mode,'prepare')
    g=jsondecode(fileread(plan.geometry_path));
    old=jsondecode(fileread(plan.reference_path));
    assert(strcmp(trkg4_file_sha256(plan.geometry_path),plan.geometry_sha256));
    assert(strcmp(trkg4_file_sha256(plan.reference_path),plan.reference_sha256));
    assert(strcmp(trkg4_file_sha256(g.mesh_path),g.mesh_sha256));
    assert(strcmp(old.identity.mesh_sha256,g.mesh_sha256));
    cfg=trkg4_config(g.subject_alias);trkg4_prepare_runtime(cfg);
    M=load(g.mesh_path);
    mm=eidors_obj('fwd_model','BMSTU five-tissue pilot');
    mm.nodes=M.nodes_mm;mm.elems=double(M.elems);mm.boundary=double(M.boundary);
    mm.gnd_node=1;mm.electrode=struct([]);mm.stimulation=struct([]);
    mm.solve=@fwd_solve_1st_order;mm.system_mat=@system_mat_1st_order;
    mm.jacobian=@jacobian_adjoint;mm.normalize_measurements=0;
    clear M;
    prepClock=tic;
    F=system_mat_fields(trkg4_scale_fmdl_to_si(mm,cfg));
    parts=cell(2,5); rules=[1024 4096];
    for q=1:2
        fractionFile=fullfile(work,sprintf('fractions_q%d.mat',rules(q)));
        % MATLAB mangles numeric JSON object keys into x1024/x4096.
        assert(strcmp(trkg4_file_sha256(fractionFile),plan.fractions_sha256.(sprintf('x%d',rules(q)))));
        s=load(fractionFile,'fractions');
        assert(all(s.fractions>=0,'all')&&all(sum(s.fractions,2)==1));
        for k=1:5
            w=repelem(s.fractions(:,k),3);
            B=spdiags(sqrt(w),0,numel(w),numel(w))*F;
            parts{q,k}=B'*B;
        end
        fprintf('Built five material matrices q%d\n',rules(q));
    end
    K0=F'*F; clear F B w s;
    for q=1:2
        assert(norm(sum_parts(parts(q,:),ones(1,5))-K0,'fro')/norm(K0,'fro')<1e-12);
    end
    ctx=trkg4_local_patch_context(mm); C=cell(3,1);
    controls=struct([]);
    for m=1:3
        L=plan.sizes_mm(m);
        c=g.contacts([g.contacts.size_mm]==L);
        [el,faces]=trkg4_local_exact_patches(ctx,c.centres_lps_mm,g.nominal_area_mm2,g.z_contact_ohm_m2);
        cert=jsondecode(fileread(fullfile(fileparts(plan.reference_path),sprintf('contacts_L%d.local.json',L))));
        for e=1:4
            el(e).faces=mm.boundary(faces{e},:);
            area=ctx.canonical.face_area(faces{e});
            centroid=sum(ctx.face_centroid(faces{e},:).*area,1)/sum(area);
            assert(numel(area)==cert.contacts(e).boundary_faces);
            assert(abs(sum(area)-cert.contacts(e).actual_area_mm2)<1e-10);
            assert(norm(centroid-cert.contacts(e).actual_centroid_lps_mm(:)')<1e-10);
        end
        model=mm;model.electrode=el;
        C{m}=trkg4_cem_contact_matrix(trkg4_scale_fmdl_to_si(model,cfg));
        b=old.answers([old.answers.size_mm]==L);
        rho=b.rho_apparent_ohm_m;
        [T,J]=trkg4_lateral_cem_response(K0/rho,C{m},{K0},rho,ports,1,1);
        errorZ=T(2,1)-b.predicted_Z_ohm;
        errorJ=J(2,1,1)-b.dZ_dlogrho_ohm;
        assert(abs(errorZ)<1e-7&&abs(errorJ)<1e-7);
        record=struct('L_mm',L,'delta_Z_ohm',errorZ,'delta_J_ohm',errorJ,...
            'observed_Z_ohm',b.observed_Z_ohm);
        controls=[controls;record]; %#ok<AGROW>
        fprintf('Reproduced the November homogeneous model at L=%d\n',L);
    end
    clear K0 ctx model mm;
    identity=struct('mesh_sha256',g.mesh_sha256,'plan_sha256',trkg4_file_sha256(fullfile(work,'plan.local.json')),...
        'kernel_sha256',trkg4_file_sha256(which('trkg4_lateral_cem_response')));
    assert(~isfile(fullfile(work,'shared.mat')));
    save(fullfile(work,'shared.mat'),'parts','C','identity','-v7.3');
    write_result(output,struct('seconds',toc(prepClock),'controls',controls,'identity',identity));
    return
end

loadClock=tic;
S=load(fullfile(work,'shared.mat'),'parts','C','identity');
assert(strcmp(S.identity.plan_sha256,trkg4_file_sha256(fullfile(work,'plan.local.json'))));
assert(strcmp(S.identity.kernel_sha256,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
loadSeconds=toc(loadClock);
parts=S.parts(2,:); C=S.C;
if strcmp(mode,'gpu')
    d=gpuDevice(gpuIndex);
    gpuName=d.Name;
else
    gpuName='';
end
rows=struct([]);
clock=tic;
for id=ids
    m=mod(id-1,3)+1; s=floor((id-1)/3)+1;
    scenario=plan.scenarios(s);rho=scenario.rho(:)';
    L=plan.sizes_mm(m);
    fprintf('Start %s L=%d f=%d %s\n',mode,L,scenario.frequency_hz,scenario.heart_scenario);
    rowClock=tic;
    if strcmp(mode,'gpu')
        [z,j,qc]=gpu_response(sum_parts(parts,rho),C{m},parts,rho,ports);
    else
        [z,j,qc]=cpu_response(parts,C{m},rho,ports,1:5);
    end
    qc.baseline_solve_seconds=toc(rowClock);
    heart=struct([]);
    fd=[];
    if strcmp(mode,'qc')
        [coarse,coarseJ]=cpu_response(S.parts(1,:),C{m},rho,ports,1:5);
        fd=zeros(1,5);
        h=1e-3;
        for k=1:5
            plus=rho;minus=rho;plus(k)=plus(k)*exp(h);minus(k)=minus(k)*exp(-h);
            a=cpu_response(parts,C{m},plus,ports,[]);
            b=cpu_response(parts,C{m},minus,ports,[]);
            fd(k)=(a-b)/(2*h);
        end
        assert(all(abs(fd-j)<=2e-6+1e-3*abs(j)),'Derivative cross-check failed');
        qc.coarse_Z_ohm=coarse;qc.coarse_J_logrho_ohm=coarseJ;
    elseif strcmp(mode,'cpu')
        for k=1:numel(plan.heart_fractional_steps)
            step=plan.heart_fractional_steps(k);
            changed=rho;changed(4)=rho(4)*(1+step);
            changedZ=cpu_response(parts,C{m},changed,ports,[]);
            record=struct('fractional_change',step,'delta_rho_ohm_m',changed(4)-rho(4),...
                'delta_Z_ohm',changedZ-z,'linear_delta_Z_ohm',j(4)*log1p(step));
            heart=[heart;record]; %#ok<AGROW>
        end
    end
    record=struct('task',id,'L_mm',L,'frequency_hz',scenario.frequency_hz,...
        'heart_scenario',scenario.heart_scenario,'rho_ohm_m',rho,'Z_ohm',z,...
        'J_logrho_ohm',j,'absolute_ohm_per_ohm_m',j./rho,'relative_elasticity',j/z,...
        'linear_milliohm_per_plus_one_pct_rho',1000*log1p(.01)*j,...
        'heart',heart,'finite_difference_logrho_ohm',fd,'qc',qc,'seconds',toc(rowClock));
    rows=[rows;record]; %#ok<AGROW>
    fprintf('Done task %d in %.3f s\n',id,rows(end).seconds);
end
write_result(output,struct('mode',mode,'threads',threads,'gpu',gpuName,'load_seconds',loadSeconds,...
    'solve_seconds',toc(clock),'rows',rows,'identity',S.identity));
end

function K=sum_parts(parts,rho)
K=parts{1}/rho(1);
for k=2:5
    K=K+parts{k}/rho(k);
end
end

function [z,j,qc]=cpu_response(parts,C,rho,ports,active)
[T,J,qc]=trkg4_lateral_cem_response(sum_parts(parts,rho),C,parts,rho,ports,active,1);
z=T(2,1);j=reshape(J(2,1,:),1,[]);
end

function [z,j,qc]=gpu_response(K,C,parts,rho,ports)
% R2025b GPU backslash supports sparse input; sparse GPU Cholesky does not.
n=size(K,1);H=C+blkdiag(K,sparse(4,4));
B=H(2:end,2:end);
b=zeros(n+3,2);b(end-3:end,:)=ports;
% Symmetric ordering on the host before transfer reduces sparse fill.
order=symamd(B);
gA=gpuArray(B(order,order));gb=gpuArray(b(order,:));
timer=tic;
gx=[gA\gb(:,1),gA\gb(:,2)];
wait(gpuDevice);
seconds=toc(timer);
residual=gather(norm(gA*gx-gb,'fro')/norm(gb,'fro'));
assert(residual<1e-7);
u=zeros(n+4,2,'gpuArray');
u(order+1,:)=gx;
T=gather(gpuArray(ports)'*u(n+(1:4),:));z=T(2,1);
j=zeros(1,5);
for k=1:5
    j(k)=gather(u(1:n,2)'*(gpuArray(parts{k})*u(1:n,1)))/rho(k);
end
rec=abs(T(1,2)-T(2,1));
assert(rec<1e-7&&all(isfinite(j)));
qc=struct('system_relative_residual',residual,'reciprocity_ohm',rec,'gpu_backslash_seconds',seconds);
end

function write_result(path,value)
assert(~isfile(path));
fid=fopen(path,'w','n','UTF-8');assert(fid>=0);
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fwrite(fid,jsonencode(value,'PrettyPrint',true),'char');
end
