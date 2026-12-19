"""Расчёт локального отклика VII. Базовый протокол и фактическое ядро имеют разные SHA."""
from probe import FIELD, DRIVER, digest

def kernel():
    p = FIELD/"batch7.m"
    if digest(p) != DRIVER:
        raise ValueError("base")
    s = p.read_text(encoding="utf8")
    s = s.replace("function batch7(file)", "function local7(file)")
    s = s.replace("cache=containers", "assert(strcmp(trkg4_file_sha256(which('local7')),state.kernel_sha));\ncache=containers")
    s = s.replace("U0(perm,:)=L'\\(L\\rhs(perm,:));", "forward=L\\rhs(perm,:); U0(perm,:)=L'\\forward;")
    s = s.replace("old={}; solutions={};", """
tail=forward(inside,:);clear forward
r0=H*U0-rhs; ri=r0(id,:); ro=norm(r0(outer,:),'fro')^2; clear r0
nrhs=norm(rhs,'fro');
keys=containers.Map('KeyType','char','ValueType','double');
solutions={}; prior={}; total_full=0; total_local=0; total_verify=0; checks=0; worst=0;
md=java.security.MessageDigest.getInstance('SHA-256');
""")
    start=s.index("        change=")
    end=s.index("        row=solutions")
    assembly=s[start:s.index("        found=0;")]
    solve=s[s.index("            [yg,it]"):s.index("            du=zeros")]
    full=s[s.index("            du=zeros"):s.index("            counter=counter")]
    record=s[s.index("            solutions{slot}"):s.index("            found=slot;")]
    s=s[:start]+r"""
        packed=uint16(4096*fractions);
        assert(isequal(double(packed),4096*fractions));
        token=reshape(dec2hex(typecast(md.digest(typecast(packed(:),'int8')),'uint8'),2)',1,[]);
        if isKey(keys,token)
            found=keys(token);
            prev=prior{found};
            assert(isequal(packed,prev));
        else
"""+assembly+solve+r"""
            ts=tic;
            B=B0+Rt\y;
            T=T0+tail'*y;
            te=norm(ri+R*y+D*B,'fro');
            res=sqrt(ro+te^2)/nrhs;
            rec=max(abs(T-T'),[],'all');
            identity=max(abs(T-T0+B0'*(D*B)),[],'all');
            assert(res<1e-7 && rec<1e-7 && identity<1e-7 && all(isfinite(T),'all') && all(diag(T)>0));
            test=struct('residual',res,'reciprocity',rec);
            total_local=total_local+toc(ts);
            audit=j<=2 || j==numel(p.steps) || mod(counter,40)==0 || max([res rec identity])>1e-9;
            if state.paired || audit
                tempT=T; tempTest=test; tempI=identity; ts=tic;
"""+full+r"""
                sec=toc(ts); total_full=total_full+sec;
                if audit, total_verify=total_verify+sec; end
                err=max(abs(T-tempT),[],'all'); assert(err<1e-7);
                worst=max(worst,err);checks=checks+1;
                T=tempT;test=tempTest;identity=tempI;clear U du
            end
            counter=counter+1; slot=counter; found=slot; keys(token)=slot; prior{slot}=packed;
"""+record+r"""
        end
"""+s[end:]
    s=s.replace("'group_sha',state.code", "'kernel_sha',state.kernel_sha,'group_sha',state.code")
    s=s.replace("    fprintf('VII ", """    fprintf('PROFILE %d %.8g %.8g %.8g %.12g\\n',checks,total_full,total_local,total_verify,worst);
    fprintf('VII """)
    return s.encode("utf8")
