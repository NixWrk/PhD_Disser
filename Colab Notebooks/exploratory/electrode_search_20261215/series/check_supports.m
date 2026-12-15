function check_supports(plan)
% No material matrices, electric fields, impedance or tissue estimation.
maxNumCompThreads(4);
groups=jsondecode(fileread(plan));
messages=checkcode(which('solve_one'),'-id');
fprintf('MATLAB_CHECKCODE %d\n',numel(messages));
for k=1:numel(messages)
    fprintf('%d %s %s\n',messages(k).line,messages(k).id,messages(k).message);
end
counts=zeros(numel(groups),1);
for i=1:numel(groups)
    p=groups(i);
    [pd,extra,m]=series_inputs(p);
    symbols=whos('-file',p.files.parts.path);
    assert(all(ismember({'identity','parts','rules'},{symbols.name})));
    symbols=whos('-file',p.files.zones.path);
    assert(all(ismember({'section1','section2','section3','section4'},{symbols.name})));
    assert(strcmp(p.kernel,trkg4_file_sha256(which('trkg4_lateral_cem_response'))));
    for j=1:numel(p.cases)
        [C,P]=contact_set(p.cases(j),pd,extra,m);
        assert(size(P,1)==size(C,1)-size(m.nodes_mm,1));
        counts(i)=counts(i)+1;
    end
    clear m pd extra C P;
end
fprintf('CONTACT_CHECK %d %d\n',counts);
end
