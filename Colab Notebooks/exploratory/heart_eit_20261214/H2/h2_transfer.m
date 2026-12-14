function h2_transfer()
% Eight crossed predictions and one same-layout numerical control. No refit.
here=fileparts(mfilename('fullpath'));
colab=fileparts(fileparts(fileparts(here)));
root=fullfile(colab,'.notebook-runs','eit_september_20261214');
out=fullfile(colab,'.notebook-runs','heart_eit_20261214','H2','transfer.mat');
assert(~isfile(out));
arc=fullfile(root,'arc'); code=fullfile(colab,'exploratory','eit_september_20261214');
addpath(code,fullfile(code,'e04'),fullfile(arc,'PrepareSTLModel'));
maxNumCompThreads(1); set(0,'DefaultFigureVisible','off');
pstl_setup_eidors(getenv('EIT_EIDORS')); eidors_msg('log_level',1);
v06=zeros(208,8); v08=v06; sigma=zeros(5,8);
labels=["frc","step"+string(1:7)];
for p=1:8
    a=load(fullfile(root,'e04','fat_box',labels(p)+".mat"),'f'); f=a.f;
    assert(f.converged && isequal(string(f.names(:)),["background";"blood";"bones";"lungs";"fat"]));
    sigma(:,p)=f.sigma(:);
    if p==1, v06(:,p)=f.V_pred; else, v08(:,p)=f.V_pred; end
end
for rec=[6,8]
    d=load(fullfile(arc,sprintf('bench%02d.mat',rec)),'op');
    op=d.op; vol=op.cm.volume_m3(:);
    op.K{4}=op.K{4}+op.K{5}; op.K(5)=[];
    op.cm.names={'background';'blood';'bones';'lungs'};
    op.cm.volume_m3=[vol(1:3);sum(vol(4:5))];
    op.cm.C=[op.cm.C(:,1:3) sum(op.cm.C(:,4:5),2)]; op.cm.n_comp=4;
    op=e04_fat(op,arc,rec,root);
    md=load(fullfile(arc,sprintf('model%02d.mat',rec)),'fmdl');
    if rec==6
        nodes=md.fmdl.nodes; elems=md.fmdl.elems; C=op.cm.C; I=op.I; M=op.M;
        z=[md.fmdl.electrode.z_contact];
        [~,check]=replay_sensitivity(op,[],sigma(:,1));
        error06=norm(check-v06(:,1))/norm(check);
        assert(error06<1e-8);
        for p=2:8
            [~,v06(:,p)]=replay_sensitivity(op,[],sigma(:,p));
            fprintf('06 calibration, step %d done\n',p-1);
        end
    else
        assert(isequal(nodes,md.fmdl.nodes) && isequal(elems,md.fmdl.elems));
        assert(isequal(C,op.cm.C) && isequal(I,op.I) && isequal(M,op.M));
        assert(isequal(z,[md.fmdl.electrode.z_contact]));
        [~,v08(:,1)]=replay_sensitivity(op,[],sigma(:,1));
    end
end
save(out,'v06','v08','error06','sigma','-v7');
end
