function C=arm_faces(a,m,count)
% Reference four terminals in I+,V+,V-,I- order, optionally other floating arm pads.
mesh=struct('nodes',m.nodes_mm*.001);
for k=1:count
    mesh.electrode(k).faces=double(a.(sprintf('face%d',k)));
    mesh.electrode(k).z_contact=.01;
end
C=trkg4_cem_contact_matrix(mesh);
end
