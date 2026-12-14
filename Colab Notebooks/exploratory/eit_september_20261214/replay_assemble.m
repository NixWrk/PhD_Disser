function op=replay_assemble(fm,cm)
% FC from EIDORS, one sparse stiffness matrix per region and one for the contacts.
pp=fwd_model_parameters(fm,'skip_VOLUME');
F=system_mat_fields(fm);
ind=1:size(F,2); ind(fm.gnd_node)=[];
F=F(:,ind);
n=size(fm.elems,1);
assert(size(fm.elems,2)==4 && size(cm.C,1)==n && all(sum(cm.C,2)==1));
K=cell(1,cm.n_comp);
for k=1:cm.n_comp
    rows=reshape(3*find(cm.C(:,k)).'+(-2:0).',[],1);
    part=F(rows,:); K{k}=part.'*part;
end
part=F(3*n+1:end,:); K0=part.'*part;
G=K0;
for k=1:numel(K), G=G+K{k}; end
p=dissect(G);
op.K0=K0(p,p);
for k=1:numel(K), op.K{k}=K{k}(p,p); end
op.B=pp.N2E(:,ind(p)).';
op.I=full([fm.stimulation.stim_pattern]);
assert(norm(op.B*op.I-pp.QQ(ind(p),:),'fro')<1e-13);
op.M=pp.v2meas;
op.index=ind(p);
op.cm=cm;
end
