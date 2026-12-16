// Elementwise tally. All arrays in C order. A voxel index is floor(x+.5).
#include <cmath>
#include <cstdint>
#include <algorithm>
using byte = uint8_t;
constexpr int N=4096;
inline int ix(double x) { return static_cast<int>(std::floor(x+.5)); }
inline byte voxel(const byte *p,const int *d,double x,double y,double z,byte outside) {
    int a=ix(x), b=ix(y), c=ix(z);
    if(a<0||b<0||c<0||a>=d[0]||b>=d[1]||c>=d[2]) return outside;
    return p[(a*d[1]+b)*d[2]+c];
}
inline void point(const double *v,const double *w,double &x,double &y,double &z){
    x=v[0]*w[0]+v[3]*w[1]+v[6]*w[2]+v[9]*w[3];
    y=v[1]*w[0]+v[4]*w[1]+v[7]*w[2]+v[10]*w[3];
    z=v[2]*w[0]+v[5]*w[1]+v[8]*w[2]+v[11]*w[3];
}
// Low nibble = original tissue, high = nearest. Preserve domain conflicts.
extern "C" __declspec(dllexport) void atlas(int n,const double *v,const double *w,
    const byte *old,const byte *near,const int *d,byte *atlas,int *counts) {
    #pragma omp parallel for num_threads(3) schedule(static)
    for(int i=0;i<n;++i) {
        for(int j=0;j<N;++j){
            double x,y,z;
            point(v+12*i,w+4*j,x,y,z);
            byte a=voxel(old,d,x,y,z,5), b=voxel(near,d,x,y,z,5);
            atlas[N*i+j]=a+16*b;
            int *r=counts+24*i+12*(j>=1024);
            ++r[a];
            ++r[6+b];
        }
    }
}
// Output per tetrahedron, per nested rule block: occupied counts in each
// replaceable tissue (3 per policy), bone, outside, and first moments.
extern "C" __declspec(dllexport) void sample(int n,const double *v,const double *w,
    const byte *mask,const int *d,const byte *atlas,const double *xyz,double *out) {
    #pragma omp parallel for num_threads(3) schedule(static)
    for(int i=0;i<n;++i){
        const double *t=v+12*i;
        // AABB test is conservative in cropped voxel or unit ball coordinates.
        bool skip=false;
        for(int k=0;k<3;++k) {
            double a=std::min({t[k],t[3+k],t[6+k],t[9+k]});
            double b=std::max({t[k],t[3+k],t[6+k],t[9+k]});
            if(d[0] ? (a>=d[k]-.5||b<-.5) : (a>1.||b< -1.)) skip=true;
        }
        if(skip) continue;
        for(int j=0;j<N;++j){
            double x,y,z;
            point(t,w+4*j,x,y,z);
            if(d[0] ? !voxel(mask,d,x,y,z,0) : x*x+y*y+z*z>1.) continue;
            const byte tag=atlas[i*N+j],a=tag%16,b=tag/16;
            double *r=out+22*i+11*(j>=1024);
            if(a==2||a==5) { ++r[a==2 ? 6:7]; continue; }
            ++r[a==4 ? 2 : (a==1)];
            ++r[b==4 ? 5 : 3+(b==1)];
            point(xyz+12*i,w+4*j,x,y,z);
            r[8]+=x; r[9]+=y; r[10]+=z;
        }
    }
}
