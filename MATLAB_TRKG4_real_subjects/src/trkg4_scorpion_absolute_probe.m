function trkg4_scorpion_absolute_probe(filename)
% Replay the four-contact CEM and integrate signed sensitivities in physical space.
% No source plans, meshes, material fractions, kernels or contacts are edited.
p=jsondecode(fileread(filename));hash=trkg4_file_sha256(filename);
assert(strcmp(p.kernel_sha,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
assert(strcmp(p.code_sha,trkg4_file_sha256([mfilename('fullpath') '.m'])));
maxNumCompThreads(4);
ports=[1 0;0 1;0 -1;-1 0];
for j=1:numel(p.jobs)
    a=p.jobs(j);
    assert(strcmp(trkg4_file_sha256(a.shared),a.shared_sha));
    assert(strcmp(trkg4_file_sha256(a.mesh),a.mesh_sha));
    assert(strcmp(trkg4_file_sha256(a.frac),a.frac_sha));
    d=load(a.shared,'parts','identity');assert(strcmp(a.mesh_sha,d.identity.mesh_sha256));
    parts=d.parts(2,:);clear d;
    m=load(a.mesh,'nodes_mm','elems');fr=load(a.frac,'fractions');
    assert(size(fr.fractions,1)==size(m.elems,1) && size(fr.fractions,2)==5);
    assert(all(fr.fractions>=0,'all')&&all(sum(fr.fractions,2)==1));
    for ci=1:numel(a.contacts)
        c=a.contacts(ci);
        assert(strcmp(trkg4_file_sha256(c.path),c.sha));
        d=load(c.path,'C','plan_sha256');assert(strcmp(d.plan_sha256,c.plan_sha));
        C=d.C{c.index};clear d;
        names={'reference','seated','lying'};
        for s=1:numel(names)
            name=names{s};
            if s==3 && startsWith(c.lead,'L'),continue;end % no matching recumbent window
            file=fullfile(p.work,[a.participant '_' c.lead '_' name '.local.json']);
            if isfile(file)
                old=jsondecode(fileread(file));assert(strcmp(old.plan_sha,hash));continue;
            end
            if s==1,rho=p.reference(:)';else,rho=a.(name)(:)';end
            tick=tic;K=parts{1}/rho(1);
            for k=2:5,K=K+parts{k}/rho(k);end
            record=struct('plan_sha',hash,'participant',a.participant,'lead',c.lead,'scenario',name,'rho',rho);
            if s==1
                % Independent nodal replay for spatial integration. Compare all
                % five signed regional integrals with the canonical saved kernel.
                [z,U,qc]=solve_fields(K,C,ports);
                [jj,rings,proj]=integrate(m,fr.fractions,U,rho,c.centres);
                record.rings=rings;record.projection=proj;
                record.replay_error=max(abs([jj-c.expected_j(:)' z-c.expected_z]));
                fprintf('Replay %s %s maximum discrepancy %.3g ohm\n',a.participant,c.lead,record.replay_error);
                assert(record.replay_error<1e-7,'Check material partition and port order');
                clear U;
            else
                [T,J,qc]=trkg4_lateral_cem_response(K,C,parts,rho,ports,1:5,1);
                z=T(2,1);jj=reshape(J(2,1,:),1,[]);
            end
            assert(all(isfinite([z jj]))&&qc.system_relative_residual<1e-7&&qc.reciprocity_ohm<1e-7);
            record.Z=z;record.J=jj;record.qc=qc;
            fid=fopen([file '.pending'],'w','n','UTF-8');assert(fid>0);
            fprintf(fid,'%s\n',jsonencode(record));assert(fclose(fid)==0);movefile([file '.pending'],file);
            fprintf('SOLVED %s %s %s %.8f ohm %.1fs\n',a.participant,c.lead,name,z,toc(tick));
            clear K record;
        end
    end
    clear m fr parts C;
end
end

function [z,U,qc]=solve_fields(K,C,P)
n=size(K,1);assert(size(C,1)==n+4);
H=C+blkdiag(K,sparse(4,4));rhs=zeros(n+4,2);rhs(n+1:end,:)=P;
B=H(2:end,2:end);U=zeros(n+4,2);
U(2:end,:)=decomposition((B+B')/2,'chol')\rhs(2:end,:);
T=P'*U(n+1:end,:);z=T(2,1);
qc=struct('system_relative_residual',norm(H(2:end,:)*U-rhs(2:end,:),'fro')/norm(rhs,'fro'),...
          'reciprocity_ohm',abs(T(1,2)-T(2,1)),'factorizations',1,'right_hand_sides',2);
U=U(1:n,:);
end

function [jj,rings,projection]=integrate(m,frac,U,rho,centres)
% Tetrahedral P1 gradients. Each signed element weight is V*grad(u)*grad(v)*f/rho.
% Ring edges refer to centroid distance to nearest electrode centre, in mm.
edges=[0 5 10 20 30 40 60 80 120 160 240 Inf];rings=zeros(11,10);
% Axial projection in 10 mm bins relative to midpoint of voltage contacts.
% Keep the sparse signed and absolute sums only. No raw fields or CT pixels.
grid=zeros(160*160,10);cc=mean(centres(2:3,:),1);jj=zeros(1,5);
for start=1:100000:size(m.elems,1)
    ids=start:min(start+99999,size(m.elems,1));e=double(m.elems(ids,:));
    a=double(m.nodes_mm(e(:,1),:));b=double(m.nodes_mm(e(:,2),:));
    c=double(m.nodes_mm(e(:,3),:));d=double(m.nodes_mm(e(:,4),:));
    centre=(a+b+c+d)/4;
    b=(b-a)*.001;c=(c-a)*.001;d=(d-a)*.001;
    x=cross(c,d,2);y=cross(d,b,2);z=cross(b,c,2);
    det6=abs(sum(b.*x,2));assert(all(det6>0));
    u=U(e(:,1),:);v=U(e(:,2),:)-u;w=U(e(:,3),:)-u;s=U(e(:,4),:)-u;
    g1=x.*v(:,1)+y.*w(:,1)+z.*s(:,1);
    g2=x.*v(:,2)+y.*w(:,2)+z.*s(:,2);
    h=double(frac(ids,:))./rho.*(sum(g1.*g2,2)./(6*det6));
    jj=jj+sum(h,1);dsq=Inf(size(e,1),1);
    for k=1:4,dsq=min(dsq,sum((centre-centres(k,:)).^2,2));end
    ri=discretize(sqrt(dsq),edges);
    xy=floor((centre(:,1:2)-cc(1:2))/10)+81;
    idx=sub2ind([160 160],xy(:,1),xy(:,2));
    values=[h abs(h)];
    for k=1:10
        rings(:,k)=rings(:,k)+accumarray(ri,values(:,k),[11 1]);
        grid(:,k)=grid(:,k)+accumarray(idx,values(:,k),[160*160 1]);
    end
end
assert(max(abs(sum(grid,1)-sum(rings,1)))<1e-7);
used=find(any(grid~=0,2));[xx,yy]=ind2sub([160 160],used);
projection=[(xx-81)*10+5 (yy-81)*10+5 grid(used,:)];
end
