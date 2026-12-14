function extract_july
% Only 208-channel EIT derivatives. Do not write to the source directory.
base = fileparts(mfilename('fullpath'));
work = fullfile(base,'..','..','..','.notebook-runs','heart_eit_20261214','H3');
settings = jsondecode(fileread(fullfile(work,'paths.local.json')));
src = fullfile(settings.cached,'patient_inspiration_candidate_04','conditional_fit.mat');
d = load(src,'r','Vref');
Vref = d.Vref;
Vpred = d.r.V_pred;
S = d.r.S;
sigma = d.r.sigma;
fixed = d.r.fixed;
assert(isequal(size(S),[208 5]) && all(isfinite(S(:))));
save(fullfile(work,'J04_model.mat'),'Vref','Vpred','S','sigma','fixed','-v7');
end
