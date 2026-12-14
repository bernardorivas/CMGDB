// Coverage tests on the same RK4 corner evaluator used by the pruning graph.
#include "lorenz_margin.hpp"
#include "../flow.hpp"
#include <random>
#include <array>
#include <iomanip>
#include <iostream>
#include <limits>
#include <cmath>
#include <sys/resource.h>

using Vec=std::array<double,3>;
static void run(int steps,int blocks) {
    std::mt19937_64 rng(42);
    lorenz_interval::MarginGrid bound(steps,blocks);
    double largest_ratio=0.,smallest_slack=1.e99;
    std::uint64_t ncell=0,nchild=0,ninterior=0;
    for(int n:{256,512,1024}) {
        double side=64./n;
        for(int a=0;a<blocks;++a)for(int b=0;b<blocks;++b)for(int c=0;c<blocks;++c) {
            auto source=[&](int block) {
                int span=n/blocks;
                auto pick=rng()%8;
                return block*span+(pick==0 ? 0 : pick==1 ? span-1 : int(rng()%span));
            };
            int x=source(a),y=source(b),z=source(c);
            auto pad=bound.margin(x,y,z,n);
            auto finer=bound.margin(2*x,2*y,2*z,2*n);
            auto evaluate=[&](double u,double v,double w) {
                Point q=flow({-32+side*(x+u),-32+side*(y+v),-8+side*(z+w)},steps);
                return Vec{q.x,q.y,q.z};
            };
            std::array<Vec,8> vertices;
            Vec lo={1.e100,1.e100,1.e100},hi={-1.e100,-1.e100,-1.e100};
            for(int i=0;i<8;++i) {
                vertices[i]=evaluate(i&1,(i>>1)&1,(i>>2)&1);
                if(bound.margin(2*x+(i&1),2*y+((i>>1)&1),2*z+((i>>2)&1),2*n)!=finer)
                    throw std::runtime_error("block misalignment");
                for(int j=0;j<3;++j) {
                    lo[j]=std::min(lo[j],vertices[i][j]);
                    hi[j]=std::max(hi[j],vertices[i][j]);
                }
            }
            auto check=[&](double u,double v,double w,bool is_child) {
                const auto sample=evaluate(u,v,w);
                Vec interp{};
                for(int i=0;i<8;++i) {
                    double fac=((i&1)?u:1.-u)*((i&2)?v:1.-v)*((i&4)?w:1.-w);
                    for(int j=0;j<3;++j)interp[j]+=fac*vertices[i][j];
                }
                for(int j=0;j<3;++j) {
                    largest_ratio=std::max(largest_ratio,std::abs(sample[j]-interp[j])/pad[j]);
                    double extra=is_child?finer[j]:0.;
                    smallest_slack=std::min({smallest_slack,sample[j]-extra-(lo[j]-pad[j]),
                                                           hi[j]+pad[j]-(sample[j]+extra)});
                }
                (is_child?nchild:ninterior)++;
            };
            for(int i=0;i<3;++i)for(int j=0;j<3;++j)for(int k=0;k<3;++k)
                check(.5*i,.5*j,.5*k,true);
            auto fraction=[&](){return double(rng()%65537)/65536.;};
            for(int k=0;k<5;++k) {
                double u=fraction(),v=fraction(),w=fraction();
                check(u,v,w,false);
            }
            ++ncell;
        }
    }
    rusage ru{};getrusage(RUSAGE_SELF,&ru);
    std::cout<<steps<<" "<<blocks<<" "<<ncell<<" "<<nchild<<" "<<ninterior<<" "
             <<std::setprecision(8)<<largest_ratio<<" "<<smallest_slack<<" "<<ru.ru_maxrss<<std::endl;
    if(largest_ratio>1 || smallest_slack<0)throw std::runtime_error("inclusion test failed");
}
int main(){
    for(int s:{8,16,40,4,80})for(int b:{16,32})run(s,b);
}
