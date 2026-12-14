#include "lorenz_margin.hpp"
#include <chrono>
#include <iostream>
#include <iomanip>
#include <sys/resource.h>
int main() {
    for(int steps:{8,16,40,4,80})for(int b:{16,32}) {
        auto t=std::chrono::steady_clock::now();
        lorenz_interval::MarginGrid grid(steps,b);
        auto dt=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
        std::array<double,3> peak{},mean{};
        for(int i=0;i<b;++i)for(int j=0;j<b;++j)for(int k=0;k<b;++k) {
            auto a=grid.margin(i*256/b,j*256/b,k*256/b,256);
            for(int c=0;c<3;++c) {peak[c]=std::max(peak[c],a[c]);mean[c]+=a[c]/(b*b*b);}
        }
        rusage ru{}; getrusage(RUSAGE_SELF,&ru);
        std::cout<<std::setprecision(6)<<steps<<" "<<b<<" "<<dt<<" "<<ru.ru_maxrss;
        for(auto a:{mean,peak})for(auto x:a)std::cout<<" "<<x;
        std::cout<<std::endl;
    }
}
