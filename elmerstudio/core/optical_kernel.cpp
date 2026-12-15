// Steady unpolarised power-packet transport. SI throughout; no fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>

struct Config {
    int64_t cells, faces, packets, batches, max_events, histories, threads;
    int64_t gx, gy, gz;
    double outside_index, tolerance;
    const double *planes, *properties, *surfaces, *launch, *evaluation, *phase_tables;
    const int64_t *neighbours, *face_ids, *initial_cells;
    const uint64_t *seeds;
};

namespace {
constexpr double pi = 3.14159265358979323846;
double dot(const double *a, const double *b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
double uniform(std::mt19937_64 &rng) {
    return ((rng() >> 11) + 0.5) * 0x1.0p-53;
}
void turn(double *d, double mu, double phi) {
    double a[3] = {0, 0, 1};
    if (std::abs(d[2]) > 0.9) { a[0] = 1; a[2] = 0; }
    double u[3] = {a[1]*d[2]-a[2]*d[1], a[2]*d[0]-a[0]*d[2], a[0]*d[1]-a[1]*d[0]};
    double norm = std::sqrt(dot(u, u));
    for (int k=0;k<3;k++) u[k] /= norm;
    double v[3] = {d[1]*u[2]-d[2]*u[1], d[2]*u[0]-d[0]*u[2], d[0]*u[1]-d[1]*u[0]};
    double s = std::sqrt(std::max(0.0, 1-mu*mu));
    for (int k=0;k<3;k++) d[k] = mu*d[k] + s*(std::cos(phi)*u[k]+std::sin(phi)*v[k]);
}
double fresnel(double ci, double n1, double n2, double &ct) {
    double s2 = (n1/n2)*(n1/n2)*std::max(0.0, 1-ci*ci);
    if (s2 >= 1) { ct=0; return 1; }
    ct = std::sqrt(1-s2);
    double rs = (n1*ci-n2*ct)/(n1*ci+n2*ct);
    double rp = (n2*ci-n1*ct)/(n2*ci+n1*ct);
    return 0.5*(rs*rs+rp*rp);
}
double scatter_mu(const double *prop, const double *table, std::mt19937_64 &rng) {
    double mu=2*uniform(rng)-1, g=prop[3];
    if (int(prop[4])==1 && std::abs(g)>1e-10) {
        double t=(1-g*g)/(1-g+2*g*uniform(rng));
        mu=std::clamp((1+g*g-t*t)/(2*g), -1.0, 1.0);
    } else if (int(prop[4])==2) {
        do { mu=2*uniform(rng)-1; } while(2*uniform(rng)>1+mu*mu);
    } else if (int(prop[4])==3) {
        double target=uniform(rng);
        int lo=int(prop[5]), hi=int(prop[6])-1;
        while(hi-lo>1) {
            int mid=(lo+hi)/2;
            if(table[mid*3+2]<=target) lo=mid; else hi=mid;
        }
        double x=table[lo*3], density=table[lo*3+1], area=target-table[lo*3+2];
        double slope=(table[hi*3+1]-density)/(table[hi*3]-x);
        double denominator=density+std::sqrt(std::max(0.0,density*density+2*slope*area));
        mu=x+(denominator>0 ? 2*area/denominator : 0);
        mu=std::clamp(mu,-1.0,1.0);
    }
    return mu;
}
void grid_segment(const Config &c, double *out, const double *p, const double *d,
                  double length, double power, double mua) {
    if(c.gx==0 || length==0) return;
    int64_t shape[3]={c.gx,c.gy,c.gz};
    double lo=0, hi=length;
    for(int k=0;k<3;k++) {
        double lower=c.evaluation[k], upper=lower+c.evaluation[k+3]*shape[k];
        if(std::abs(d[k])<1e-15) {
            if(p[k]<lower || p[k]>upper) return;
        } else {
            double a=(lower-p[k])/d[k], b=(upper-p[k])/d[k];
            if(a>b) std::swap(a,b);
            lo=std::max(lo,a); hi=std::min(hi,b);
        }
    }
    if(hi<=lo) return;
    int64_t ijk[3];
    for(int k=0;k<3;k++) {
        double q=(p[k]+lo*d[k]-c.evaluation[k])/c.evaluation[k+3];
        // Choose the cell just ahead of an exact grid face, without shifting the ray.
        q=std::nextafter(q, d[k]>=0 ? INFINITY : -INFINITY);
        ijk[k]=std::clamp<int64_t>(int64_t(std::floor(q)),0,shape[k]-1);
    }
    double at=lo;
    while(at<hi) {
        double next=hi;
        int axis=-1;
        for(int k=0;k<3;k++) {
            if(std::abs(d[k])<1e-15) continue;
            double face=c.evaluation[k]+(ijk[k]+(d[k]>0 ? 1 : 0))*c.evaluation[k+3];
            double t=(face-p[k])/d[k];
            if(t<next) { next=std::max(at,t); axis=k; }
        }
        double step=next-at, weight=power*std::exp(-mua*at);
        double integral=mua>0 ? weight*(-std::expm1(-mua*step))/mua : weight*step;
        int64_t cell=(ijk[0]*c.gy+ijk[1])*c.gz+ijk[2];
        out[cell*5]+=integral;
        out[cell*5+1]+=weight*(-std::expm1(-mua*step));
        for(int k=0;k<3;k++) out[cell*5+2+k]+=integral*d[k];
        at=next;
        if(axis<0) break;
        ijk[axis]+=d[axis]>0 ? 1 : -1;
        if(ijk[axis]<0 || ijk[axis]>=shape[axis]) break;
    }
}
}

// score: batch, cell, [integral P ds, absorbed W, vector integral P direction ds].
// surface: batch, face, [incident W, absorbed W, escaped W, transmitted lower->higher cell W,
//          transmitted higher->lower cell W].
// balance: batch, [emitted, escaped, volume absorption, surface absorption, limited, lost].
extern "C" void optical_run(const Config *cfg, double *score, double *surface,
                            double *balance, int64_t *events, double *history, double *grid_score) {
    const Config &c = *cfg;
    #pragma omp parallel for num_threads(c.threads) schedule(static)
    for (int64_t batch=0; batch<c.batches; batch++) {
        std::mt19937_64 rng(c.seeds[batch]);
        double *sc = score + batch*c.cells*5;
        double *sf = surface + batch*c.faces*5;
        double *eb = balance + batch*6;
        int64_t *ev = events + batch*3;
        double *gs=grid_score+batch*c.gx*c.gy*c.gz*5;
        for (int64_t j=0; j<c.packets; j++) {
            int64_t packet = batch*c.packets+j;
            const double *src = c.launch + packet*7;
            double p[3] = {src[0],src[1],src[2]}, d[3] = {src[3],src[4],src[5]}, power=src[6];
            int64_t cell = c.initial_cells[packet];
            double tau = -std::log(uniform(rng));
            eb[0] += power;
            for (int64_t step=0; step<c.max_events; step++) {
                if (packet < c.histories) {
                    double *h = history + (packet*(c.max_events+1)+step)*4;
                    for(int k=0;k<3;k++) h[k]=p[k];
                    h[3]=power;
                }
                ev[0]++;
                const double *prop = c.properties + cell*7;
                const double *plane = c.planes + cell*16;
                double distance = INFINITY;
                int f=-1;
                for(int k=0;k<4;k++) {
                    double den = dot(plane+k*4, d);
                    if (den <= 1e-14) continue;
                    double gap = plane[k*4+3] - dot(plane+k*4, p);
                    // Test perpendicular error before dividing by a grazing direction cosine.
                    if(gap < -c.tolerance) continue;
                    double s = std::max(0.0,gap)/den;
                    if(s < distance) { distance=s; f=k; }
                }
                if (f<0 || !std::isfinite(distance)) { eb[5]+=power; power=0; break; }
                double scatter = prop[2]>0 ? tau/prop[2] : INFINITY;
                bool scattering = scatter < distance;
                double length = std::min(scatter,distance);
                grid_segment(c, gs, p, d, length, power, prop[1]);
                double attenuation = std::exp(-prop[1]*length);
                double integral = prop[1]>0 ? power*(-std::expm1(-prop[1]*length))/prop[1] : power*length;
                sc[cell*5] += integral;
                double absorbed = power*(-std::expm1(-prop[1]*length));
                sc[cell*5+1] += absorbed;
                eb[2] += absorbed;
                for(int k=0;k<3;k++) { sc[cell*5+2+k]+=integral*d[k]; p[k]+=length*d[k]; }
                power *= attenuation;
                if (packet<c.histories) {
                    double *h=history+(packet*(c.max_events+1)+step+1)*4;
                    for(int k=0;k<3;k++) h[k]=p[k];
                    h[3]=power;
                }
                if (power==0) break;
                if (scattering) {
                    ev[1]++;
                    double mu=scatter_mu(prop,c.phase_tables,rng);
                    turn(d, mu, 2*pi*uniform(rng));
                    tau=-std::log(uniform(rng));
                } else {
                    tau=std::max(0.0,tau-prop[2]*length);
                    int64_t face=c.face_ids[cell*4+f], next=c.neighbours[cell*4+f];
                    const double *normal=plane+f*4, *coating=c.surfaces+face*3;
                    double ci=std::clamp(dot(normal,d),0.0,1.0);
                    sf[face*5]+=power;
                    double a=power*coating[2];
                    eb[3]+=a; sf[face*5+1]+=a; power-=a;
                    if(power==0) break;
                    double pick=uniform(rng)*(1-coating[2]), ct=0;
                    double n2=next<0 ? c.outside_index : c.properties[next*7];
                    double reflection=fresnel(ci,prop[0],n2,ct);
                    bool diffuse=pick<coating[1];
                    bool reflect=diffuse || pick<coating[0]+coating[1] ||
                        uniform(rng)<reflection;
                    if(reflect) {
                        ev[2]++;
                        if(diffuse) {
                            for(int k=0;k<3;k++) d[k]=-normal[k];
                            turn(d,std::sqrt(uniform(rng)),2*pi*uniform(rng));
                        } else for(int k=0;k<3;k++) d[k]-=2*ci*normal[k];
                    } else {
                        double ratio=prop[0]/n2;
                        for(int k=0;k<3;k++) d[k]=ratio*d[k]+(ct-ratio*ci)*normal[k];
                        if(next<0) { eb[1]+=power; sf[face*5+2]+=power; power=0; break; }
                        sf[face*5+(cell<next ? 3 : 4)]+=power;
                        cell=next;
                    }

                }
                if (packet<c.histories) {
                    double *h=history+(packet*(c.max_events+1)+step+1)*4;
                    for(int k=0;k<3;k++) h[k]=p[k];
                    h[3]=power;
                }
            }
            if(power>0) eb[4]+=power;
        }
    }
}

extern "C" void optical_phase_samples(const double *properties, const double *table,
                                      int64_t count, uint64_t seed, double *output) {
    std::mt19937_64 rng(seed);
    for(int64_t i=0;i<count;i++) output[i]=scatter_mu(properties,table,rng);
}
