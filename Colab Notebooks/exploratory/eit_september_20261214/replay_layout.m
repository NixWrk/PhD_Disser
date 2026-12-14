function [fm,cm]=replay_layout(rec)
if rec==0
    a=load('regions.mat','fm'); st=load('clean.mat','stl'); t=st.stl.torso;
    origin=(min(t.vertices(:,1:2))+max(t.vertices(:,1:2)))/2;
    % down1cm from belt-comparison.csv. Recover the unrounded start using
    % the original sweep at z_heart - 15 mm (winner -5 L/256).
    belt=pstl_belt_contour(t,struct('height',-.196171655597515,...
        'origin_xy',origin,'Oz',[0,0,1],'Oy',[0,-1,0]));
    len=sum(vecnorm(diff([belt;belt(1,:)]),2,2));
    b0=pstl_belt_contour(t,struct('height',-.211829064527565,...
        'origin_xy',origin,'Oz',[0,0,1],'Oy',[0,-1,0]));
    rot=-5*sum(vecnorm(diff([b0;b0(1,:)]),2,2))/256;
    rr=rot+(-.08:.0005:.08);
    for j=1:numel(rr)
        p1=pstl_point_at_arclength(belt,len/32+rr(j));
        p16=pstl_point_at_arclength(belt,31*len/32+rr(j));
        cost(j)=(p16(1)+.0278)^2+(p1(1)-.0316)^2;
    end
    [~,i]=min(cost); start=rr(i);
    fprintf('Rotation sweep, photo start in mm: %.10f %.10f\n',rot*1e3,start*1e3);
    coords=readmatrix('belt06.csv'); err=zeros(16,1);
    el=zeros(16,3);
    for j=1:16
        x=len*(j-.5)/16+start;
        el(j,:)=pstl_point_at_arclength(belt,x);
        candidates=zeros(7,3);
        for k=-3:3
            candidates(k+4,:)=pstl_point_at_arclength(belt,x-.013+k*.005);
        end
        err(j)=min(vecnorm(candidates-coords(j,:),2,2));
    end
    fprintf('Maximum displacement from published 06 grid %.8g mm\n',max(err)*1e3);
    if strcmp(getenv('EIT_ROUNDED_START'),'1')
        for j=1:16, el(j,:)=pstl_point_at_arclength(belt,len*(j-.5)/16+.002); end
    end
    fprintf('photo start x16 and x1 in mm: %.4f, %.4f\n',el(16,1)*1e3,el(1,1)*1e3);
    fm=pstl_attach_electrodes(a.fm,el,struct('shape','rect','width',.03,'height',.04,'Oz',[0 0 1]));
    stim=cr_default_stim(16,struct('current_ma',7.234));
    fm.stimulation=stim.stimulation; fm.meas_select=stim.meas_select;
    cm=cr_compartments_from_mat_idx(fm);
else
    a=load(sprintf('model%02d.mat',rec)); fm=a.fmdl; cm=a.cm;
end
assert(isequal(cm.names(:),{'background';'blood';'bones';'lungs_ventral';'lungs_dorsal'}));
assert(numel(fm.electrode)==16 && all(arrayfun(@(x)numel(x.nodes)>2,fm.electrode)));
groups=arrayfun(@(x)x.nodes(:),fm.electrode,'UniformOutput',false);
nodes=vertcat(groups{:}); assert(numel(nodes)==numel(unique(nodes)));
end
