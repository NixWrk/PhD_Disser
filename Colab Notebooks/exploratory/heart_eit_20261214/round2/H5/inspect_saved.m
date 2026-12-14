function inspect_saved
% Read, never refit, the original 04 conditional solution. Compare contact nodes.
maxNumCompThreads(2)
h=fileparts(mfilename('fullpath')); nb=fileparts(fileparts(fileparts(fileparts(h))));
dst=fullfile(nb,'.notebook-runs','heart_eit_20261214','round2','H5','private');
root=fullfile(nb,'Отчёт_ГПХ_РНЦХ','pulmovista_check_20261028','local');
a=load(fullfile(root,'patient_inspiration_candidate_04','conditional_fit.mat'),'r','Vref');
r=a.r; Vref=a.Vref; Vpred=r.V_pred; S=r.S; sigma=r.sigma; fixed=r.fixed; converged=r.converged;
disp([size(S),converged]); save(fullfile(dst,'arch04.mat'),'Vref','Vpred','S','sigma','fixed','converged')
path=fullfile(nb,'.notebook-runs','eit_september_20261214','arc');
files={fullfile(path,'model06.mat'),fullfile(path,'model08.mat'),...
       fullfile(root,'patient_v3','eit_model.mat'),fullfile(root,'patient_inspiration_candidate_04','eit_model.mat'),...
       fullfile(root,'patient_belt_minus20_v1','eit_model.mat'),fullfile(root,'patient_v1','eit_model.mat'),...
       fullfile(root,'patient_v2','eit_model.mat')};
proto=load(fullfile(nb,'.notebook-runs','heart_eit_20261214','H5','signals.mat'),'I','M');
d=load(fullfile(root,'patient_v2','conditional_fit.mat'),'r','Vref');
r=d.r; Vref=d.Vref; Vpred=r.V_pred; S=r.S; sigma=r.sigma; fixed=r.fixed; converged=r.converged;
save(fullfile(dst,'arch_v2.mat'),'Vref','Vpred','S','sigma','fixed','converged')
for j=1:length(files)
    d=load(files{j},'fmdl'); fm=d.fmdl;
    sizes(j,:)=[size(fm.nodes,1) size(fm.elems,1)]; z(j,:)=[fm.electrode.z_contact];
    if j<=2, ref='A2_02_A01_FRC.mat'; elseif j~=5, ref='B_01_B02_upper.mat'; else, ref='B_04_B02_upper.mat'; end
    v=full([fm.stimulation.stim_pattern]);
    for k=1:16
        ix=(k-1)*13+(1:13);
        current(j,k)=max(abs(proto.I(ix,:)-v(:,k).'),[],'all');
        measure(j,k)=isequal(full(fm.stimulation(k).meas_pattern),proto.M(ix,:));
    end
    b=load(fullfile(dst,ref),'en');
    for k=1:16, mismatch(j,k)=numel(setxor(b.en{k},fm.electrode(k).nodes)); end
    if j==1 || j==3, nodes=fm.nodes; elems=fm.elems; end
    sameMesh(j)=isequal(nodes,fm.nodes) && isequal(elems,fm.elems);
    fprintf('j=%d sameMesh=%d changedNodes=%d z=%.7g\n',j,sameMesh(j),sum(mismatch(j,:)),z(j,1))
    clear d fm
end
disp([max(current,[],2),sum(measure,2)])
save(fullfile(dst,'archive_electrodes.mat'),'sizes','z','mismatch','sameMesh','current','measure')
end
