function replay_export()
% Independent call to the original unmodified sensitivity function at each
% fitted state. Do not initialize any fit from reference tables.
for rec=[6 8]
    [fm,cm]=replay_layout(rec); data=load(sprintf('frames%02d.mat',rec));
    for p=1:numel(data.frames)
        if rec==6, label='frc'; else, label=sprintf('step%d',p); end
        a=load(['state_' label '.mat']);
        [S,V]=cr_compartment_sensitivity(fm,cm.C,a.f.sigma);
        assert(isequal(a.y,data.vv(:,data.frames(p))));
        rv=norm(V-a.f.V_pred)/norm(V);
        rs=norm(S-a.f.S,'fro')/norm(S,'fro');
        assert(max(rv,rs)<1e-8);
        f=a.f; f.S=S; f.V_pred=V;
        pulse=replay_pulse(f,data,p);
        src=load(['pulse_' label '.mat']);
        rd=max(abs(pulse.delta(pulse.free)-src.pulse.delta(pulse.free)));
        assert(rd<1e-7);
        fprintf('%s: relative V %.3g S %.3g, max abs delta rho %.3g\n',label,rv,rs,rd);
        save(['verified_' label '.mat'],'rv','rs','rd','pulse','-v7');
        if rec==8 && isfile('solo08.mat')
            alt=load('solo08.mat');
            assert(isequal(alt.frames,data.frames) && isequal(alt.vv,data.vv));
            pulse=replay_pulse(f,alt,p);
            save(['standalone_' label '.mat'],'rv','rs','rd','pulse','-v7');
        end
    end
end
end
