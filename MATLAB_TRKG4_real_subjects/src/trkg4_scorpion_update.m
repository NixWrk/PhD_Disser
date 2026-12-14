function trkg4_scorpion_update(filename)
% Only the new states, same four-port CEM as the initial comparison.
p=jsondecode(fileread(filename));hash=trkg4_file_sha256(filename);
assert(strcmp(p.kernel_sha,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
assert(strcmp(p.update_sha,trkg4_file_sha256([mfilename('fullpath') '.m'])));
maxNumCompThreads(4);
ports=[1 0;0 1;0 -1;-1 0];
for j=1:numel(p.jobs)
    a=p.jobs(j);
    assert(strcmp(trkg4_file_sha256(a.shared),a.shared_sha));
    assert(strcmp(trkg4_file_sha256(a.mesh),a.mesh_sha));
    d=load(a.shared,'parts','identity');assert(strcmp(a.mesh_sha,d.identity.mesh_sha256));
    parts=d.parts(2,:);clear d;
    for ci=1:numel(a.contacts)
        c=a.contacts(ci);
        if startsWith(c.lead,'L'),continue;end
        assert(strcmp(trkg4_file_sha256(c.path),c.sha));
        d=load(c.path,'C','plan_sha256');assert(strcmp(d.plan_sha256,c.plan_sha));
        C=d.C{c.index};clear d;
        for i=1:numel(a.states)
            r=a.states(i);rho=r.rho(:)';
            file=fullfile(p.work,[a.participant '_' c.lead '_' r.key '.local.json']);
            if isfile(file)
                old=jsondecode(fileread(file));assert(strcmp(old.plan_sha,hash));continue;
            end
            K=parts{1}/rho(1);
            for k=2:5,K=K+parts{k}/rho(k);end
            [T,J,qc]=trkg4_lateral_cem_response(K,C,parts,rho,ports,1:5,1);
            z=T(2,1);jj=reshape(J(2,1,:),1,[]);
            assert(all(isfinite([z jj]))&&qc.system_relative_residual<1e-7&&qc.reciprocity_ohm<1e-7);
            record=struct('plan_sha',hash,'participant',a.participant,'lead',c.lead,'state',r.key,...
                'rho',rho,'Z',z,'J',jj,'qc',qc);
            fid=fopen([file '.pending'],'w','n','UTF-8');assert(fid>0);
            fprintf(fid,'%s\n',jsonencode(record));assert(fclose(fid)==0);movefile([file '.pending'],file);
            fprintf('SOLVED %s %s %s %.8f ohm\n',a.participant,c.lead,r.key,z);
            clear K record;
        end
    end
    clear parts C;
end
end
