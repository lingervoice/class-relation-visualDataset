// Small positive quadratic programs. A free slack enforces sum(x)<=1.
// Each iteration solves one active face and adds a violated KKT constraint.
#include <cmath>
#include <algorithm>
#include <numeric>
static thread_local int D,p;
using namespace std;
static double objective(const double* H,const double* b,const double* x){
    double f=0;
    for(int i=0;i<D;i++) if(x[i]){
        double v=0;
        for(int j=0;j<D;j++) v+=H[i*D+j]*x[j];
        f+=x[i]*(.5*v-b[i]);
    }
    return f;
}
static bool solve(const double* H,const double* b,const double* allow,double ridge,double* x){
    bool active[401]; int ix[401];
    for(int i=0;i<D;i++)active[i]=x[i]>0;
    bool cap=false;
    for(int it=0;it<1500;it++){
        int n=0;
        for(int i=0;i<D;i++)if(active[i])ix[n++]=i;
        if(!n)cap=false;
        const int m=n+cap;
        double A[D+1][D+2];
        for(int i=0;i<n;i++){
            for(int j=0;j<n;j++)A[i][j]=H[ix[i]*D+ix[j]];
            A[i][i]+=ridge;
            if(cap)A[n][i]=A[i][n]=(ix[i]<p);
            A[i][m]=b[ix[i]];
        }
        if(cap){A[n][n]=0;A[n][m]=1;}
        for(int i=0;i<m;i++){
            if(fabs(A[i][i])<1e-17)return false;
            for(int j=i+1;j<m;j++){
                double c=A[j][i]/A[i][i];
                for(int k=i+1;k<=m;k++) A[j][k]-=c*A[i][k];
            }
        }
        double v[D+1],total=0,alpha=1,old=0;
        int block=-1;
        for(int i=m-1;i>=0;i--){
            double z=A[i][m];
            for(int j=i+1;j<m;j++)z-=A[i][j]*v[j];
            v[i]=z/A[i][i];
            if(i<n){
                if(ix[i]<p){total+=v[i];old+=x[ix[i]];}
                if(v[i]<-1e-12){
                    double r=x[ix[i]]/(x[ix[i]]-v[i]);
                    if(r<alpha){alpha=r;block=i;}
                }
            }
        }
        if(!cap && total>1+1e-12){
            double r=max(0.,(1-old)/(total-old));
            if(r<alpha){alpha=r;block=n;}
        }
        for(int i=0;i<n;i++) x[ix[i]]=max(0.,x[ix[i]]*(1-alpha)+alpha*v[i]);
        if(block==n){cap=true;continue;}
        if(block>=0){active[ix[block]]=false;x[ix[block]]=0;continue;}
        if(cap && v[n]<-1e-12){cap=false;continue;}
        double best=1e-12;int add=-1;
        for(int i=0;i<D;i++) if(!active[i] && allow[i]){
            double r=b[i]-(cap && i<p?v[n]:0.);
            for(int j=0;j<n;j++)r-=H[i*D+ix[j]]*x[ix[j]];
            if(r>best){best=r;add=i;}
        }
        if(add<0)return true;
        active[add]=true;
    }
    return false;
}

extern "C" void batch(int count,int d,const double *matrix,double *out){
 D=d;p=d-2;
 for(int k=0;k<count;k++){
  const double *M=matrix+k*(d+1)*(d+1);
  double *z=out+k*(d+6);
  double H[24*24],g[24],m[24],x[24],w[24];
  for(int i=0;i<d;i++) w[i]=i<p?1:(M[i*(d+2)]>1e-20?1/sqrt(M[i*(d+2)]):0);
  for(int i=0;i<d;i++){
    g[i]=w[i]*M[i*(d+1)+d];
    for(int j=0;j<d;j++) H[i*d+j]=w[i]*w[j]*M[i*(d+1)+j];
  }
  for(int mode=0;mode<3;mode++){
    for(int i=0;i<d;i++)m[i]=w[i]>0 && (mode==0 || (mode==1?i<p:i>=p));
    bool ok=false;
    for(double ridge:{1e-14,1e-12,1e-10}){
      fill(x,x+d,0.);
      if(solve(H,g,m,ridge,x)){ok=true;if(ridge>1e-14)z[d+5]+=1;break;}
    }
    if(!ok){z[d+5]=-100;break;}
    z[d+mode]=M[d*(d+2)]+2*objective(H,g,x);
    if(mode==0) for(int i=0;i<d;i++)z[i]=x[i]*w[i];
    if(mode==1) z[d+3]=accumulate(x,x+p,0.);
  }
  z[d+4]=M[d*(d+2)];
 }
}
