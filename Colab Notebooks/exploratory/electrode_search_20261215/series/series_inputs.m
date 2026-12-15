function [pd,extra,m]=series_inputs(p)
% Check hashes immediately before reading, even after a long queue.
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
addpath(fullfile(fileparts(mfilename('fullpath')),'..','paired'));
assert(strcmp(p.device,'Scorpion') && p.frequency==100000 && p.level==0);
assert(strcmp(p.arm_code,trkg4_file_sha256(which('arm_faces'))));
assert(strcmp(p.contact_code,trkg4_file_sha256(which('contact_set'))));
assert(strcmp(p.boundary_code,trkg4_file_sha256(which('trkg4_cem_contact_matrix'))));
for key={'mesh','pads','support'}
    f=p.files.(key{1});
    assert(strcmp(trkg4_file_sha256(f.path),f.sha));
end
m=load(p.files.mesh.path,'nodes_mm');
pd=load(p.files.pads.path);
extra=load(p.files.support.path);
assert(pd.zc==.01);
end
