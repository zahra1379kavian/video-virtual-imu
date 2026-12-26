// Rasterize a labelled orthographic mesh with a z buffer at source pixel spacing.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
extern "C" void raster(int nf,int nv,const int *face,const float *point,const int *label,int w,int h,unsigned char *map){
  vector<float> depth(w*h,1e20f);
  for(int i=0;i<nf;++i) {
    int a=face[3*i],b=face[3*i+1],c=face[3*i+2];
    if(min({a,b,c})<0||max({a,b,c})>=nv) continue;
    auto A=point+3*a,B=point+3*b,C=point+3*c;
    float dx=B[0]-A[0],dy=B[1]-A[1],ex=C[0]-A[0],ey=C[1]-A[1],den=dx*ey-dy*ex;
    if(abs(den)<1e-6) continue;
    int x0=max(0,int(ceil(min({A[0],B[0],C[0]})))),x1=min(w-1,int(floor(max({A[0],B[0],C[0]}))));
    int y0=max(0,int(ceil(min({A[1],B[1],C[1]})))),y1=min(h-1,int(floor(max({A[1],B[1],C[1]}))));
    for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
      float u=((x-A[0])*ey-(y-A[1])*ex)/den,v=((y-A[1])*dx-(x-A[0])*dy)/den,t=1-u-v;
      if(min({t,u,v})<0) continue;
      int id=y*w+x;
      float z=A[2]*t+B[2]*u+C[2]*v;
      if(z<depth[id]){
        depth[id]=z;
        map[id]=label[t>=u&&t>=v?a:(u>=v?b:c)]+1;
      }
    }
  }
}
