// Exact odd/even ray crossings of the closed STL. A cell free of triangle
// bounding boxes has constant parity. Boundary cells always use triangles.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdint>

namespace {
constexpr double cell = 1.;
struct Triangle { double x,y,z, ux,uy,uz, vx,vy,vz, det; };
std::vector<Triangle> triangles;
std::vector<std::vector<int>> columns;
std::vector<int8_t> voxels; // -2 intersects a triangle box, -1 unclassified
int nx,ny,nz;
double origin[3];

bool parity(double x,double y,double z,const std::vector<int>& ids) {
    bool inside=false;
    for (int i:ids) {
        const auto& t=triangles[i];
        if (t.det==0.) continue;
        const double a=((y-t.y)*t.vz-(z-t.z)*t.vy)/t.det;
        const double b=(t.uy*(z-t.z)-t.uz*(y-t.y))/t.det;
        if(a>=0. && b>=0. && a+b<=1. && x<t.x+a*t.ux+b*t.vx) inside=!inside;
    }
    return inside;
}
int bin(double x,int d) {return int(std::floor((x-origin[d])/cell));}
}
extern "C" __declspec(dllexport) void build(const double* tri,int n) {
    int dims[3];
    for(int d=0;d<3;++d) {
        double lo=tri[d],hi=lo;
        for(int j=0;j<3*n;++j) {lo=std::min(lo,tri[3*j+d]);hi=std::max(hi,tri[3*j+d]);}
        origin[d]=std::floor(lo)-1.31415927;
        dims[d]=bin(hi,d)+3;
    }
    nx=dims[0];ny=dims[1];nz=dims[2];
    triangles.clear(); columns.assign(ny*nz,{});voxels.assign(nx*ny*nz,-1);
    for(int i=0;i<n;++i) {
        const double* p=tri+9*i;
        Triangle t={p[0],p[1],p[2],p[3]-p[0],p[4]-p[1],p[5]-p[2],
                    p[6]-p[0],p[7]-p[1],p[8]-p[2],0.};
        t.det=t.uy*t.vz-t.uz*t.vy;triangles.push_back(t);
        int low[3], high[3];
        for(int d=0;d<3;++d) {
            low[d]=bin(std::min({p[d],p[d+3],p[d+6]})-1.e-9,d);
            high[d]=bin(std::max({p[d],p[d+3],p[d+6]})+1.e-9,d);
        }
        for(int k=low[2];k<=high[2];++k) for(int j=low[1];j<=high[1];++j) {
            int col=k*ny+j;columns[col].push_back(i);
            for(int h=low[0];h<=high[0];++h) voxels[col*nx+h]=-2;
        }
    }
}
extern "C" __declspec(dllexport) void classify(const double* p,int n,const double* centre,
                                                double inverse_scale,uint8_t* result) {
    for(int i=0;i<n;++i,p+=3) {
        double x=centre[0]+(p[0]-centre[0])*inverse_scale;
        double y=centre[1]+(p[1]-centre[1])*inverse_scale;
        double z=centre[2]+(p[2]-centre[2])*inverse_scale;
        int h=bin(x,0),j=bin(y,1),k=bin(z,2);
        if(h<0||j<0||k<0||h>=nx||j>=ny||k>=nz) {result[i]=0;continue;}
        int col=k*ny+j;auto& state=voxels[col*nx+h];
        if(state==-1) state=parity(origin[0]+(h+.5)*cell,origin[1]+(j+.5)*cell,
                                  origin[2]+(k+.5)*cell,columns[col]);
        result[i]=state==-2 ? parity(x,y,z,columns[col]) : bool(state);
    }
}
