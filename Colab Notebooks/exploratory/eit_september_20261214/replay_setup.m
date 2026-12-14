function replay_setup()
% Keep the upstream GN iteration intact. Replace only the repeated local
% assembly of C, S and V. Never modify the pipeline checkout.
src=fileread(fullfile('CompartmentReconstruction','cr_compartment_solve.m'));
assert(contains(src,'cm = cr_compartments_from_mat_idx(fmdl);'));
src=strrep(src,'cr_compartment_solve(','replay_gn(');
src=strrep(src,'cm = cr_compartments_from_mat_idx(fmdl);','cm = fmdl.cm;');
src=strrep(src,'cr_compartment_sensitivity(','replay_sensitivity(');
fid=fopen('replay_gn.m','w','n','UTF-8');
assert(fid>0); fprintf(fid,'%s',src); fclose(fid); rehash;
end
