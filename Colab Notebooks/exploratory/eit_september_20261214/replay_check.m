function replay_check()
replay_setup();
for rec=[6 8 0]
    [fm,cm]=replay_layout(rec);
    fprintf('Layout %d. Nodes %d, elements %d, volumes mL\n',rec,size(fm.nodes,1),size(fm.elems,1));
    disp(1e6*cm.volume_m3);
    t=tic; op=replay_assemble(fm,cm); fprintf('Preparation %.2f sec\n',toc(t));
    sigma=1./[5;1.35;50;10;10];
    t=tic; [S,V]=replay_sensitivity(op,[],sigma); time=toc(t);
    fprintf('One solve %.2f sec, V(1) %.9g\n',time,V(1));
    t=tic; [S0,V0]=cr_compartment_sensitivity(fm,cm.C,sigma);
    relS=norm(S-S0,'fro')/norm(S0,'fro'); relV=norm(V-V0)/norm(V0);
    fprintf('Original %.2f sec, V rel %.4g, S rel %.4g\n',toc(t),relV,relS);
    assert(max(relV,relS)<1e-8);
    save(sprintf('bench%02d.mat',rec),'relV','relS','time','op','-v7');
    if rec==6
        f=load('frames06.mat');
        r=replay_gn(op,f.vv(:,204),sigma,struct('method','linear','fixed',{{'bones'}}));
        disp(1./r.sigma');
    end
end
end
