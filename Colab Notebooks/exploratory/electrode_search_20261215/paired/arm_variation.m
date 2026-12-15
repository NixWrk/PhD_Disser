function arm_variation(plan)
% Differentiate by material and region; independent nonlinear solves at both FD steps.
p=jsondecode(fileread(plan));maxNumCompThreads(4);
addpath(fullfile(p.root,'MATLAB_TRKG4_real_subjects','src'));
assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
hash=trkg4_file_sha256(plan);
for i=1:numel(p.jobs)
 a=p.jobs(i);
 for k={'mesh','parts','zones'}
   key=k{1};assert(strcmp(trkg4_file_sha256(a.(key)),a.([key '_sha'])));
 end
 s=load(a.zones);m=load(a.mesh,'nodes_mm');d=load(a.parts,'identity','parts','rules');
 assert(d.rules(2)==4096 && strcmp(d.identity.mesh_sha256,a.mesh_sha));
 v=d.parts(2,:);clear d;
 rem=v{1}-s.section1-s.section2-s.section3-s.section4;
 parts={s.section1,s.section2,s.section3,s.section4,rem,v{2:5}};
 assert(norm((parts{1}+parts{2}+parts{3}+parts{4}+parts{5})-v{1},'fro')/norm(v{1},'fro') < 1e-12);
 clear v rem;
 r=p.rho(:)';F=[0 0 0 0 0 0 0 .1 .1];steps=[0 .02 -.02 .01 -.01 0 0 0 0];
 tags={'base','p02','m02','p01','m01','float','soft3','mix_all','mix_far'};
 for ci=1:numel(tags)
   out=fullfile(p.work,sprintf('%s_arms_%s.json',a.subject,tags{ci}));
   if isfile(out),res=jsondecode(fileread(out));assert(strcmp(res.manifest,hash));continue;end
   tick=tic;
   if ci==6,nc=double(s.narm);else,nc=4;end
   C=arm_faces(s,m,nc);
   P=zeros(nc,2);P(1:4,:)=[1 0;0 1;0 -1;-1 0];
   rho=[r(1)*ones(1,5),r(2:5)];rho(1:3)=r(1)*exp(steps(ci));
   if ci==7,rho(1:3)=3;end
   if F(ci)>0
      if ci==8,idx=1:3;else,idx=3;end
      rho(idx)=1/((1-F(ci))/r(1)+F(ci)/r(5));
   end
   K=parts{1}/rho(1);for k=2:9,K=K+parts{k}/rho(k);end
   [T,J,qc]=trkg4_lateral_cem_response(K,C,parts,rho,P,1:9,1);
   res=struct('manifest',hash,'tag',tags{ci},'rho',rho,'step',steps(ci),'fat',F(ci),...
      'ncontacts',nc,'T',T,'J',reshape(J(2,1,:),1,9),'qc',qc,'counts',s.counts);
   fid=fopen([out '.pending'],'w');assert(fid>0);fprintf(fid,'%s\n',jsonencode(res));assert(fclose(fid)==0);movefile([out '.pending'],out);
   fprintf('ARM %s %s %.9f ohm Jdist %.8f %.1fs\n',a.subject,tags{ci},T(2,1),sum(res.J(1:3)),toc(tick));
   clear K C;
 end
 clear m parts s;
end
end
