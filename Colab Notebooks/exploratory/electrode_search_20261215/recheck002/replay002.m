function replay002()
% Entry point for the private request written by replay002.py.
here = fileparts(mfilename('fullpath'));
nb = fileparts(fileparts(fileparts(here)));
home = fullfile(nb,'.notebook-runs','electrode_search_20261215','replay002');
runDir = pwd;
assert(strcmpi(fileparts(runDir),home),'Expected a private replay002 directory');
r = jsondecode(fileread('request.local.json'));
addpath(fullfile(r.matlab_root,'src'),fullfile(r.matlab_root,'vendor_stl_eidors'));
assert(strcmp(trkg4_file_sha256(fullfile(here,'replay002.m')),r.script_sha256));
if strcmp(r.mode,'matrices')
    check_matrices(r);
    return
end
assert(strcmp(r.mode,'replay') && strcmp(r.record,'SCV2-G-002') && r.frequency_hz==100000);
assert(isequal([r.levels.h],[6 4 3]) && isequal(size(r.centres_mm),[16 3]));
cfg = struct('length_unit','mm','scale_nodes_to_si',true,'frequency_hz',100000);
trkg4_prepare_runtime(cfg);
assert(strcmpi(pwd,runDir));
for k=1:3
    one_level(r,r.levels(k),cfg,runDir);
end
end

function check_matrices(r)
% Test the complete inherited P1 operator, without new current drives.
a = load(fullfile(r.dirs{1},'mesh.mat'),'nodes_mm','elems');
b = load(fullfile(r.dirs{3},'mesh.mat'),'nodes_mm');
f = load(fullfile(r.dirs{3},'parent_maps.mat'),'midpoint_edges','center_parent_ids',...
    'center_barycentric_weights','parent_nodes');
n = size(a.nodes_mm,1);
ne = size(f.midpoint_edges,1);
nc = numel(f.center_parent_ids);
assert(n==f.parent_nodes && size(b.nodes_mm,1)==n+ne+nc);
ids = double(a.elems(f.center_parent_ids(:),:));
P = [speye(n); ...
    sparse(repmat((1:ne)',2,1),double(f.midpoint_edges(:)),.5*ones(2*ne,1),ne,n); ...
    sparse(repmat((1:nc)',4,1),ids(:),f.center_barycentric_weights(:),nc,n)];
s = struct('mode',r.mode,'matlab',version,'new_electrical_solutions',0,...
    'system_solved',false,'node_counts',[n n+ne+nc],'midpoints',ne,'interior_nodes',nc,...
    'max_coord_error_mm',max(abs(P*a.nodes_mm-b.nodes_mm),[],'all'),...
    'max_row_sum_error',max(abs(sum(P,2)-1)), 'rules',[1024 4096]);
assert(s.max_coord_error_mm<1e-9 && s.max_row_sum_error<1e-12);
clear a b f ids
parts = cell(1,3);
for k=1:3
    file = fullfile(r.dirs{k},r.caches(k).cache);
    assert(strcmp(trkg4_file_sha256(file),r.caches(k).sha256));
    block = load(file,'parts');
    assert(isequal(size(block.parts),[2 5]));
    parts{k} = block.parts;
    clear block
end
for rule=1:2
    for j=1:5
        A = parts{1}{rule,j};
        B = parts{2}{rule,j};
        D = parts{3}{rule,j} - B;
        s.galerkin_relative(rule,j) = norm(P'*(B*P)-A,'fro')/norm(A,'fro');
        s.remapped_relative(rule,j) = norm(D,'fro')/norm(B,'fro');
        if j==1
            soft = D;
        elseif j==5
            s.cancellation_relative(rule) = norm(soft+D,'fro')/norm(soft,'fro');
        end
        fprintf('q%d region %d inherited %.6g remapped %.6g\n',s.rules(rule),j,...
            s.galerkin_relative(rule,j),s.remapped_relative(rule,j));
    end
end
s.passed = max(s.galerkin_relative,[],'all')<1e-10 && max(s.cancellation_relative)<1e-10 ...
    && max(s.remapped_relative(:,2:4),[],'all')<1e-10;
write_private('matrices.local.json',s);
assert(s.passed,'Check operator differences in matrices.local.json');
end

function one_level(r,level,cfg,runDir)
% One physical contact per group for 002_1x1, including eight floating pads.
base = fullfile(runDir,sprintf('fem_h%d',level.h));
assert(strcmp(trkg4_file_sha256(fullfile(base,'plan.local.json')),level.staged_plan_sha256));
[cache,identity] = trkg4_georg_lateral_materials(cfg,base);
assert(isequal(identity.quadrature_points,[256 1024]) && identity.material_rules.node_scale_to_si==.001);
S = load(cache,'mm','parts');
n = size(S.mm.nodes,1);
assert(n==level.nodes && size(S.mm.elems,1)==level.tets);
xyz = r.centres_mm;
[el,faces] = electrode_faces_by_area(S.mm,xyz,r.area_mm2,r.z_contact,electrode_patch_context(S.mm));
v = S.mm.nodes;
for e=1:16
    f = S.mm.boundary(faces{e},:);
    area = vecnorm(cross(v(f(:,2),:)-v(f(:,1),:),v(f(:,3),:)-v(f(:,1),:),2),2,2)/2;
    centre = sum((v(f(:,1),:)+v(f(:,2),:)+v(f(:,3),:))/3.*area,1)/sum(area);
    qc(e) = struct('group',e,'area_mm2',sum(area),'relative_area_error',abs(sum(area)/r.area_mm2-1),...
        'centroid_offset_mm',norm(centre-xyz(e,:)),...
        'radial_extent_mm',max(vecnorm(v(el(e).nodes,:)-xyz(e,:),2,2)),'face_ids',faces{e}); %#ok<AGROW>
    grouped(e) = struct('nodes',unique(el(e).nodes),'faces',f,'z_contact',r.z_contact); %#ok<AGROW>
end
ok = max([qc.relative_area_error])<.12 && max([qc.centroid_offset_mm])<1 && ...
    max([qc.radial_extent_mm])<3.7 && numel(unique(vertcat(el.nodes)))==numel(vertcat(el.nodes));
row = struct('record',r.record,'h',level.h,'frequency_hz',r.frequency_hz,'floating',8,...
    'normalization_A',1,'contact_qc_passed',ok,'quantitative_inversion_allowed',false,...
    'contact_qc',qc,'prepared',identity,'pair_sha256',r.pair_sha256,'rho_ohm_m',r.rho);
file = fullfile(runDir,sprintf('h%d.local.json',level.h));
if ~ok
    write_private(file,row);
    error('Contact QC failed for h%d',level.h);
end
mm = S.mm;
mm.electrode = grouped;
C = trkg4_cem_contact_matrix(trkg4_scale_fmdl_to_si(mm,cfg));
ports = zeros(16,4);
ids = [1 4; 2 3; 5 8; 6 7];
for j=1:4
    ports(ids(j,:),j) = [1;-1];
end
for k=1:2
    K = sparse(n,n);
    for j=1:5
        K = K + S.parts{k,j}/r.rho(j);
    end
    [T,J,checks] = trkg4_lateral_cem_response(K,C,S.parts(k,:),r.rho(:),ports,1:5,1);
    q = sprintf('%d',identity.quadrature_points(k));
    row.(['T' q]) = T;
    row.(['J_logrho_' q]) = J;
    row.(['system_checks_' q]) = checks;
end
write_private(file,row);
end

function write_private(file,data)
assert(~isfile(file),'Existing output');
fid = fopen(file,'w','n','UTF-8');
assert(fid>=0);
finish = onCleanup(@()fclose(fid)); %#ok<NASGU>
fprintf(fid,'%s\n',jsonencode(data,'ConvertInfAndNaN',false));
end
