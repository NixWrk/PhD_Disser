function replay_mesh()
% Rebuild the September base mesh without loading an old fitted conductivity.
pyenv('Version',getenv('EIT_PYTHON'));
tic
if isfile('clean.mat')
    load('clean.mat','stl');
else
    regions=struct('torso',getenv('EIT_TORSO'),'lungs',getenv('EIT_LUNGS'),...
        'blood',getenv('EIT_BLOOD'),'bones',getenv('EIT_BONES'));
    stl=pstl_clean_stl(pstl_load(regions));
    save('clean.mat','stl');
end
t=stl.torso;
fprintf('Torso range, metres\n'); disp([min(t.vertices);max(t.vertices)]); toc
if isfile('tet.mat')
    load('tet.mat','fm');
else
    el=pstl_electrodes_auto(t,struct('n_electrodes',16,'Oy',[0,-1,0]));
    fm=pstl_tetrahedralize(t,el);
    save('tet.mat','fm');
end
fprintf('Mesh %d nodes, %d elements\n',size(fm.nodes,1),size(fm.elems,1)); toc
fm=pstl_classify_tissues(fm,stl,struct('tissues',{{'lungs','blood','bones'}}));
fm=pstl_split_shell_compartment(fm,0.010);
z=t.vertices(:,3);
origin=(min(t.vertices(:,1:2))+max(t.vertices(:,1:2)))/2;
belt=pstl_belt_contour(t,struct('height',(min(z)+max(z))/2,'origin_xy',origin,'Oz',[0,0,1],'Oy',[0,-1,0]));
len=sum(vecnorm(diff([belt;belt(1,:)]),2,2));
ap=pstl_point_at_arclength(belt,0)-pstl_point_at_arclength(belt,len/2);
ap=ap/norm(ap);
cm=cr_compartments_from_mat_idx(fm);
centre=cm.centroid_m(strcmp(fm.mat_idx_labels,'lungs'),:);
fm=pstl_split_plane_compartment(fm,ap,centre,struct('source_label','lungs','label_pos','lungs_ventral','label_neg','lungs_dorsal'));
s=find(strcmp(fm.mat_idx_labels,'skin_fat')); g=find(strcmp(fm.mat_idx_labels,'background'));
fm.mat_idx{g}=[fm.mat_idx{g}(:);fm.mat_idx{s}(:)];
fm.mat_idx(s)=[]; fm.mat_idx_labels(s)=[];
cm=cr_compartments_from_mat_idx(fm);
disp(cm);toc
save('regions.mat','fm','ap','centre');
stim=cr_default_stim(16,struct('current_ma',7.234));
for r=[6 8]
    el=readmatrix(sprintf('belt%02d.csv',r)); assert(isequal(size(el),[16 3]));
    fmdl=pstl_attach_electrodes(fm,el,struct('shape','rect','width',.03,'height',.04,'Oz',[0,0,1]));
    fmdl.stimulation=stim.stimulation; fmdl.meas_select=stim.meas_select;
    disp(arrayfun(@(x)numel(x.nodes),fmdl.electrode))
    save(sprintf('model%02d.mat',r),'fmdl','cm');
end
toc
end
