function [C,P]=contact_set(c,original,extra,m)
% Geometric boundary integrals only. One independent drive and reciprocal port per lead.
leads=string(c.leads);
n=size(m.nodes_mm,1);
count=numel(leads);
assert(count>=1 && count<=3 && numel(unique(leads))==count);
hasArm=leads(1)=="A";
assert(~any(leads(2:end)=="A"));
assert(~(string(c.subject)=="U1" && any(leads=="T3")));
assert(~(any(leads=="R100") && any(leads=="R200")));
if hasArm
    C=arm_faces(original,m,4);
else
    C=sparse(n,n);
end
C=blkdiag(C,sparse(4*(count-hasArm),4*(count-hasArm)));
P=kron(eye(count),[1 0;0 1;0 -1;-1 0]);
for i=(1+hasArm):count
    for k=1:4
        id=sprintf('%s_%d',char(leads(i)),k);
        nodes=double(extra.(['nodes',id]));
        G=extra.(['mass',id]);
        w=sum(G,2);
        assert(min(eig((G+G')/2))>=-1e-14 && abs(sum(w)*original.zc*1e6-pi*2.5^2)<1e-4);
        ix=[nodes(:);n+4*(i-1)+k];
        [a,b,v]=find([G,-w;-w',sum(w)]);
        C=C+sparse(ix(a),ix(b),v,n+4*count,n+4*count);
    end
end
assert(isequal(size(C),[n+4*count,n+4*count]));
assert(norm(C*ones(size(C,1),1))<1e-10 && nnz(sum(P,1))==0);
B=C(1:n,n+1:end);
assert(all(sum(spones(B),2)<=1) && all(sum(abs(B),1)>0));
end
