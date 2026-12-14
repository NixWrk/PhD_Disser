function [S,V,fields]=replay_sensitivity(op,~,sigma)
% Exact grounded full-size CEM. Solve for 16 electrode sources once, then
% combine linearly for the stimulation patterns and the adjoint derivative.
if isfield(op,'short') && ~op.short
    [S,V]=cr_compartment_sensitivity(op.fm,op.cm.C,sigma);
    return
end
A=op.K0;
for k=1:numel(sigma), A=A+op.K{k}*sigma(k); end
if issparse(A)
    L=chol(A,'lower');
    fields=L.'\(L\full(op.B));
else
    fields=((A+A.')*.5)\op.B;
end
V=full(op.M*reshape((op.B.'*fields)*op.I,[],1));
S=zeros(numel(V),numel(sigma));
for k=1:numel(sigma)
    S(:,k)=-op.M*reshape((fields.'*(op.K{k}*fields))*op.I,[],1);
end
end
