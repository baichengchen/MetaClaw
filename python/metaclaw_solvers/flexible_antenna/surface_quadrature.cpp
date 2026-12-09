// Exact static triangle primitives and bounded Helmholtz remainder quadrature.
// This is an optional acceleration of quadrature.py, not another physical model.
#include <cmath>
#include <complex>
#include <algorithm>
#include <cstddef>
#include <vector>

#ifdef _WIN32
#define FLEX_EXPORT extern "C" __declspec(dllexport)
#else
#define FLEX_EXPORT extern "C"
#endif

struct V { double x,y,z; };
inline V add(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V mul(V a,double b){return {a.x*b,a.y*b,a.z*b};}
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline double norm(V a){return std::sqrt(dot(a,a));}
inline V readv(const double* a){return {a[0],a[1],a[2]};}

FLEX_EXPORT int flexible_quadrature_abi(){return 2;}

FLEX_EXPORT int flexible_triangle_integrals(
    int np,int nt,int nq,const double* points,const double* triangles,
    const double* areas,const double* normals,const double* samples,
    const double* weights,double kr,double ki,int threads,
    double* scalar_out,double* moment_out,double* gradient_out){
    using C=std::complex<double>;
    const C k(kr,ki), minus_i(0,-1);
    const double inv4pi=1/(4*std::acos(-1.));
    int invalid=0;
    const std::ptrdiff_t count=static_cast<std::ptrdiff_t>(np)*nt;
    #pragma omp parallel for num_threads(threads) reduction(|:invalid) schedule(static) if(count>512)
    for(std::ptrdiff_t index=0;index<count;index++){
        const int p=static_cast<int>(index/nt),t=static_cast<int>(index%nt);
        const V point=readv(points+3*p),n=readv(normals+3*t);
        const double* triangle=triangles+9*t;
        V vertices[3]={readv(triangle),readv(triangle+3),readv(triangle+6)};
        const double diameter=std::max({norm(sub(vertices[0],vertices[1])),norm(sub(vertices[1],vertices[2])),norm(sub(vertices[2],vertices[0]))});
        const bool far=norm(sub(point,vertices[0]))>64*diameter;
        C scalar(0,0),mx(0,0),my(0,0),mz(0,0),gx(0,0),gy(0,0),gz(0,0);
        if(!far){
        double d=dot(sub(point,vertices[0]),n);
        if(std::abs(d)<=2e-12*std::sqrt(2*areas[t]))d=0;
        const V projection=sub(point,mul(n,d));
        V a=sub(vertices[0],point),b=sub(vertices[1],point),c=sub(vertices[2],point);
        const double ra=norm(a),rb=norm(b),rc=norm(c);
        const double denominator=ra*rb*rc+dot(a,b)*rc+dot(b,c)*ra+dot(c,a)*rb;
        const double omega=d==0?0:-2*std::atan2(dot(a,cross(b,c)),denominator);
        double ss=-d*omega;
        V gg=mul(n,-omega),relative{0,0,0};
        for(int edge=0;edge<3;edge++){
            const V start=vertices[edge],stop=vertices[(edge+1)%3];
            const V difference=sub(stop,start);
            const double length=norm(difference);
            const V tangent=mul(difference,1/length),outward=cross(tangent,n);
            const V rs=sub(start,projection);
            const double offset=dot(rs,outward),s0=dot(rs,tangent),s1=s0+length;
            const double a2=offset*offset+d*d,aabs=std::sqrt(a2);
            if(aabs==0 && s0<=0 && s1>=0){invalid=1;continue;}
            const double line=aabs>0?std::asinh(s1/aabs)-std::asinh(s0/aabs):std::abs(std::log(std::abs(s1/s0)));
            const double r0=std::sqrt(s0*s0+a2),r1=std::sqrt(s1*s1+a2);
            const double radius_integral=.5*(s1*r1-s0*r0+a2*line);
            ss+=offset*line;
            gg=sub(gg,mul(outward,line));
            relative=add(relative,mul(outward,radius_integral));
        }
        const V mm=add(mul(projection,ss),relative);
        scalar=C(ss,0);mx=C(mm.x,0);my=C(mm.y,0);mz=C(mm.z,0);
        gx=C(gg.x,0);gy=C(gg.y,0);gz=C(gg.z,0);
        }
        for(int q=0;q<nq;q++){
            const V source=readv(samples+3*(static_cast<std::ptrdiff_t>(t)*nq+q));
            const double weight=weights[static_cast<std::ptrdiff_t>(t)*nq+q];
            const V delta=sub(point,source);
            const double radius=norm(delta);
            const C z=minus_i*k*radius;
            const C exponential=std::exp(z);
            C expminusone;
            if(std::abs(z)<1e-4)
                expminusone=z*(1.+z*(.5+z*(1./6+z*(1./24+z*(1./120+z/720.)))));
            else expminusone=exponential-1.;
            const C remainder=far?exponential/radius:(radius>0?expminusone/radius:minus_i*k);
            const C weighted=weight*remainder;
            scalar+=weighted;mx+=weighted*source.x;my+=weighted*source.y;mz+=weighted*source.z;
            C numerator;
            if(std::abs(z)<1e-3)
                numerator=-z*z*(.5+z*(1./3+z*(1./8+z*(1./30+z/144.))));
            else numerator=expminusone-z*exponential;
            const C radial=far?-weight*exponential*(1.-z)/(radius*radius*radius):(radius>0?-weight*numerator/(radius*radius*radius):C(0,0));
            gx+=radial*delta.x;gy+=radial*delta.y;gz+=radial*delta.z;
        }
        const C values[7]={scalar*inv4pi,mx*inv4pi,my*inv4pi,mz*inv4pi,gx*inv4pi,gy*inv4pi,gz*inv4pi};
        scalar_out[2*index]=values[0].real();scalar_out[2*index+1]=values[0].imag();
        for(int axis=0;axis<3;axis++){
            moment_out[6*index+2*axis]=values[1+axis].real();moment_out[6*index+2*axis+1]=values[1+axis].imag();
            gradient_out[6*index+2*axis]=values[4+axis].real();gradient_out[6*index+2*axis+1]=values[4+axis].imag();
        }
    }
    return invalid;
}

// Optional fused contraction of the same seven Green integrals. The caller's
// physical affine basis and test quadrature remain unchanged, including when
// the test domain is subdivided by the adaptive integrator.
FLEX_EXPORT int flexible_local_reaction(
    int np,int nt,int nq,const double* points,const double* point_weights,
    const double* test_triangle,const double* test_signs,const double* triangles,
    const double* areas,const double* normals,const double* samples,const double* weights,
    const double* source_signs,double test_area,double kr,double ki,double omega,
    double eps_real,double eps_imag,double mu,int threads,double* output){
    using C=std::complex<double>;
    const std::size_t count=static_cast<std::size_t>(np)*nt;
    std::vector<double> scalar(2*count),moment(6*count),gradient(6*count);
    const int error=flexible_triangle_integrals(np,nt,nq,points,triangles,areas,normals,
        samples,weights,kr,ki,threads,scalar.data(),moment.data(),gradient.data());
    if(error)return error;
    const C jw(0,omega),epsilon(eps_real,eps_imag);
    #pragma omp parallel for num_threads(threads) schedule(static) if(nt>16)
    for(int t=0;t<nt;t++){
        C vv[3][3]={},dd[3][3]={},kk[3][3]={};
        for(int p=0;p<np;p++){
            const std::size_t at=static_cast<std::size_t>(p)*nt+t;
            const C ss(scalar[2*at],scalar[2*at+1]);
            C mm[3],gg[3];
            for(int c=0;c<3;c++){
                mm[c]=C(moment[6*at+2*c],moment[6*at+2*c+1]);
                gg[c]=C(gradient[6*at+2*c],gradient[6*at+2*c+1]);
            }
            const V point=readv(points+3*p);
            for(int a=0;a<3;a++){
                const V bb=mul(sub(point,readv(test_triangle+3*a)),test_signs[a]/(2*test_area));
                const double bc[3]={bb.x,bb.y,bb.z};
                for(int b=0;b<3;b++){
                    const double factor=source_signs[3*t+b]/(2*areas[t]);
                    const V vertex=readv(triangles+9*t+3*b),delta=sub(point,vertex);
                    const double vc[3]={vertex.x,vertex.y,vertex.z};
                    const C curl[3]={gg[1]*delta.z-gg[2]*delta.y,
                                    gg[2]*delta.x-gg[0]*delta.z,
                                    gg[0]*delta.y-gg[1]*delta.x};
                    for(int c=0;c<3;c++){
                        vv[a][b]+=point_weights[p]*bc[c]*(mm[c]-ss*vc[c])*factor;
                        kk[a][b]+=point_weights[p]*bc[c]*curl[c]*factor;
                    }
                    dd[a][b]+=point_weights[p]*ss*test_signs[a]*source_signs[3*t+b]/(test_area*areas[t]);
                }
            }
        }
        for(int a=0;a<3;a++)for(int b=0;b<3;b++){
            const C values[3]={jw*mu*vv[a][b]+dd[a][b]/(jw*epsilon),
                               jw*epsilon*vv[a][b]+dd[a][b]/(jw*mu),kk[a][b]};
            for(int op=0;op<3;op++){
                const std::size_t at=((op*3+a)*static_cast<std::size_t>(nt)+t)*3+b;
                output[2*at]=values[op].real();output[2*at+1]=values[op].imag();
            }
        }
    }
    return 0;
}
