function op=e04_fat(op,prior,rec,root)
% Reassemble only the split soft region. Keep the ordering, CEM, lungs and heart.
d=load(fullfile(prior,sprintf('model%02d.mat',rec)),'fmdl');
fm=d.fmdl;
z=load(fullfile(root,'e04fat','fat.mat'),'fat'); fat=z.fat(:);
assert(islogical(fat) && length(fat)==size(fm.elems,1) && any(fat));
assert(all(op.cm.C(fat,1)==1) && all(sum(op.cm.C,2)==1));
assert(size(fm.nodes,1)==95366 && numel(fat)==442470);
a=fm.nodes(fm.elems(:,1),:);
b=fm.nodes(fm.elems(:,2),:)-a;
c=fm.nodes(fm.elems(:,3),:)-a;
d=fm.nodes(fm.elems(:,4),:)-a;
vol=abs(sum(cross(b,c,2).*d,2))/6;
assert(norm(op.cm.C.'*vol-op.cm.volume_m3(:),inf)<1e-11);
op.cm.C(fat,1)=0; op.cm.C(:,5)=sparse(double(fat));
op.cm.names{5}='fat'; op.cm.volume_m3=op.cm.C.'*vol; op.cm.n_comp=5;
assert(all(sum(op.cm.C,2)==1) && all(op.cm.volume_m3>0));
F=system_mat_fields(fm);
K=op.K{1};
for k=[1 5]
    rows=reshape(3*find(op.cm.C(:,k)).'+(-2:0).',[],1);
    part=F(rows,op.index); op.K{k}=part.'*part;
end
err=norm(K-op.K{1}-op.K{5},'fro')/norm(K,'fro');
fprintf('Fat %d, elements %d, vol %.9f mL, partition error %.5g\n',rec,nnz(fat),1e6*op.cm.volume_m3(5),err);
assert(err<1e-12);
end
