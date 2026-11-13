function bmstu_all_sizes(pilot,output,sizes,controlFile)
% Fill in the six missing mounts on the identical pilot mesh and material cache.
root=fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
pipe=fullfile(root,'MATLAB_TRKG4_real_subjects');
addpath(fullfile(pipe,'src'),fullfile(pipe,'tools'));
maxNumCompThreads(6);
p=jsondecode(fileread(fullfile(pilot,'plan.local.json')));
g=jsondecode(fileread(p.geometry_path));
old=jsondecode(fileread(p.reference_path));
S=load(fullfile(pilot,'shared.mat'),'parts','identity');
assert(strcmp(trkg4_file_sha256(fullfile(pilot,'plan.local.json')),S.identity.plan_sha256));
assert(strcmp(trkg4_file_sha256(p.geometry_path),p.geometry_sha256));
assert(strcmp(trkg4_file_sha256(p.reference_path),p.reference_sha256));
assert(strcmp(trkg4_file_sha256(g.mesh_path),S.identity.mesh_sha256));
assert(strcmp(trkg4_file_sha256(which('trkg4_lateral_cem_response')),S.identity.kernel_sha256));
% The mesh and material matrices are already assembled; the CEM solver and
% patch construction below do not require starting EIDORS or Gmsh.
cfg=trkg4_config(g.subject_alias);
M=load(g.mesh_path);
mm=struct('name','BMSTU nine-size comparison','nodes',M.nodes_mm,...
    'elems',double(M.elems),'boundary',double(M.boundary));
clear M;
ctx=trkg4_local_patch_context(mm);
parts=S.parts(2,:); clear S;
ports=[1,0;0,1;0,-1;-1,0];
direct=false;
control_sha256='';
scenarios=p.scenarios;
if nargin>=4
    control=jsondecode(fileread(controlFile));
    control_sha256=trkg4_file_sha256(controlFile);
    direct=isfield(control,'targets');
    if ~direct
        scenarios=control.scenarios;
    end
end
K0=parts{1};
for k=2:5
    K0=K0+parts{k};
end
K=cell(1,numel(scenarios));
for j=1:numel(K)
    rho=scenarios(j).rho;
    K{j}=parts{1}/rho(1);
    for k=2:5
        K{j}=K{j}+parts{k}/rho(k);
    end
end
rows=struct([]); clock=tic;
for L=sizes
    c=g.contacts([g.contacts.size_mm]==L);
    assert(isscalar(c));
    [el,faces]=trkg4_local_exact_patches(ctx,c.centres_lps_mm,g.nominal_area_mm2,g.z_contact_ohm_m2);
    cert=jsondecode(fileread(fullfile(fileparts(p.reference_path),sprintf('contacts_L%d.local.json',L))));
    for e=1:4
        el(e).faces=mm.boundary(faces{e},:);
        area=ctx.canonical.face_area(faces{e});
        centroid=sum(ctx.face_centroid(faces{e},:).*area,1)/sum(area);
        assert(numel(area)==cert.contacts(e).boundary_faces);
        assert(abs(sum(area)-cert.contacts(e).actual_area_mm2)<1e-10);
        assert(norm(centroid-cert.contacts(e).actual_centroid_lps_mm(:)')<1e-10);
    end
    model=mm;model.electrode=el;
    C=trkg4_cem_contact_matrix(trkg4_scale_fmdl_to_si(model,cfg));
    if direct
        targets=control.targets([control.targets.L_mm]==L);
        assert(numel(targets)==4);
        for i=1:numel(targets)
            row=targets(i);rho=row.rho_ohm_m;
            bulk=parts{1}/rho(1);
            for k=2:5
                bulk=bulk+parts{k}/rho(k);
            end
            [T,~,qc]=trkg4_lateral_cem_response(bulk,C,parts,rho,ports,[],1);
            row.direct_delta_Z_ohm=T(2,1)-row.base_Z_ohm;
            row.system_relative_residual=qc.system_relative_residual;
            rows=[rows;row]; %#ok<AGROW>
            fprintf('Direct check L=%d %s %s\n',L,row.model,row.endpoint);
        end
        continue
    end
    b=old.answers([old.answers.size_mm]==L);
    rho=b.rho_apparent_ohm_m;
    [T,J]=trkg4_lateral_cem_response(K0/rho,C,{K0},rho,ports,1,1);
    check=[T(2,1)-b.predicted_Z_ohm,J(2,1,1)-b.dZ_dlogrho_ohm];
    assert(max(abs(check))<1e-7);
    for j=1:numel(K)
        scenario=scenarios(j);
        rho=scenario.rho(:)';
        started=tic;
        [T,J,qc]=trkg4_lateral_cem_response(K{j},C,parts,rho,ports,1:5,1);
        z=T(2,1); jlog=reshape(J(2,1,:),1,[]);
        row=struct('L_mm',L,'frequency_hz',scenario.frequency_hz,'heart_scenario',scenario.heart_scenario,...
            'rho_ohm_m',rho,'Z_ohm',z,'J_logrho_ohm',jlog,'absolute_ohm_per_ohm_m',jlog./rho,...
            'relative_elasticity',jlog/z,'qc',qc,'uniform_check_ohm',check,'seconds',toc(started));
        rows=[rows;row]; %#ok<AGROW>
        fprintf('L=%d, %d Hz, %s: %.3f s\n',L,scenario.frequency_hz,scenario.heart_scenario,row.seconds);
    end
end
assert(~isfile(output));
fid=fopen(output,'w','n','UTF-8');assert(fid>=0);
guard=onCleanup(@()fclose(fid)); %#ok<NASGU>
fwrite(fid,jsonencode(struct('rows',rows,'wall_s',toc(clock),'threads',6,...
    'mesh_sha256',g.mesh_sha256,'pilot_plan_sha256',trkg4_file_sha256(fullfile(pilot,'plan.local.json')),...
    'control_sha256',control_sha256),...
    'PrettyPrint',true),'char');
end
