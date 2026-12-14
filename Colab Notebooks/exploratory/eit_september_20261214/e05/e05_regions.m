function op=e05_regions(prior,rec,root)
    d=load(fullfile(prior,sprintf('bench%02d.mat',rec)),'op');
    op=d.op;
    assert(isequal(string(op.cm.names(:)),["background";"blood";"bones";"lungs_ventral";"lungs_dorsal"]));
    vol=op.cm.volume_m3(:);
    op.K{4}=op.K{4}+op.K{5}; op.K(5)=[];
    op.cm.names={'background';'blood';'bones';'lungs'};
    op.cm.volume_m3=[vol(1:3);sum(vol(4:5))];
    op.cm.C=[op.cm.C(:,1:3) sum(op.cm.C(:,4:5),2)];
    op.cm.n_comp=4;
    op=e04_fat(op,prior,rec,root);
    assert(abs(op.cm.volume_m3(5)*1e6-1319.484666075)<1e-5);
end
