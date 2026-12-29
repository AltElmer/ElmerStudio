// Steady unpolarised power-packet transport. SI throughout; no fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <limits>

#ifdef _WIN32
#define OPTICAL_API extern "C" __declspec(dllexport)
#else
#define OPTICAL_API extern "C"
#endif

// Per-face surface record (SF doubles): specular, Lambertian and absorbed fractions; thin-film table offsets
// for incidence from the front / back side (-1: none); front cell (-1: ambient); ABg BRDF / BTDF table offsets.
constexpr int SF = 8;
// Surface tallies per face: incident, absorbed, left the model, transmitted lower->higher cell,
// higher->lower cell, entered from the ambient.
constexpr int SC = 6;

struct Config {
    int64_t cells, faces, packets, batches, max_events, histories, threads;
    int64_t gx, gy, gz;
    int64_t path_depth, ambient, ax, ay, az;
    double outside_index, tolerance;
    const double *planes, *properties, *surfaces, *launch, *evaluation, *phase_tables;
    const double *surface_tables, *accel, *points;
    const int64_t *neighbours, *face_ids, *initial_cells;
    const uint64_t *seeds;
    const int64_t *face_nodes, *exterior, *accel_start, *accel_items, *face_labels, *cell_domains;
};

namespace {
constexpr double pi = 3.14159265358979323846;
// Path event codes: (id + 1) * 16 + type; id is a boundary label or, for volume scattering, a domain.
enum Event { TRANSMIT=0, SPECULAR=1, LAMBERT=2, ABG_R=3, ABG_T=4, VOLUME=5, ESCAPE=6, ENTER=7, ABSORBED=8 };

double dot(const double *a, const double *b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
double uniform(std::mt19937_64 &rng) {
    return ((rng() >> 11) + 0.5) * 0x1.0p-53;
}
void basis(const double *d, double *u, double *v) {
    double a[3] = {0, 0, 1};
    if (std::abs(d[2]) > 0.9) { a[0] = 1; a[2] = 0; }
    u[0]=a[1]*d[2]-a[2]*d[1]; u[1]=a[2]*d[0]-a[0]*d[2]; u[2]=a[0]*d[1]-a[1]*d[0];
    double norm = std::sqrt(dot(u, u));
    for (int k=0;k<3;k++) u[k] /= norm;
    v[0]=d[1]*u[2]-d[2]*u[1]; v[1]=d[2]*u[0]-d[0]*u[2]; v[2]=d[0]*u[1]-d[1]*u[0];
}
void turn(double *d, double mu, double phi) {
    double u[3], v[3];
    basis(d, u, v);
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
// Linear interpolation of samples y[0..n-1] on a uniform grid over [0, 1].
double lookup(const double *y, int64_t n, double x) {
    double q=std::clamp(x,0.0,1.0)*(n-1);
    int64_t i=std::min<int64_t>(int64_t(q), n-2);
    return y[i]+(q-i)*(y[i+1]-y[i]);
}
// ABg table: [M, K, TIS(|beta0|) on uniform [0,1] (M), radii (K), normalised radial CDF (K)].
double abg_tis(const double *t, double beta) {
    return lookup(t+2, int64_t(t[0]), beta);
}
// Scattered direction with density proportional to the ABg BSDF in direction-cosine space about the specular
// direction `spec`, on the side of the unit normal `axis`. Returns false (keep specular) if sampling failed.
bool abg_sample(const double *t, const double *axis, const double *spec, double *d, std::mt19937_64 &rng) {
    int64_t m=int64_t(t[0]), k=int64_t(t[1]);
    const double *radius=t+2+m, *cdf=radius+k;
    double u[3], v[3], beta0[3], s=dot(spec, axis);
    basis(axis, u, v);
    for(int i=0;i<3;i++) beta0[i]=spec[i]-s*axis[i];
    double bx=dot(beta0,u), by=dot(beta0,v);
    for(int attempt=0; attempt<100000; attempt++) {
        double target=uniform(rng);
        int64_t lo=0, hi=k-1;
        while(hi-lo>1) { int64_t mid=(lo+hi)/2; if(cdf[mid]<=target) lo=mid; else hi=mid; }
        double span=cdf[hi]-cdf[lo];
        double r=radius[lo]+(span>0 ? (target-cdf[lo])/span : 0)*(radius[hi]-radius[lo]);
        double phi=2*pi*uniform(rng);
        double x=bx+r*std::cos(phi), y=by+r*std::sin(phi), b2=x*x+y*y;
        if(b2>=1) continue;
        double w=std::sqrt(1-b2);
        for(int i=0;i<3;i++) d[i]=x*u[i]+y*v[i]+w*axis[i];
        return true;
    }
    return false;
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
    if(hi<=lo || !std::isfinite(hi)) return;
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
// Outward unit normal (and offset) of an exterior face, from its owning cell.
const double *exterior_plane(const Config &c, int64_t face) {
    return c.planes + c.exterior[face*2]*16 + c.exterior[face*2+1]*4;
}
// Nearest exterior face hit from the ambient (entering its owner cell), found through the acceleration voxels.
int64_t ambient_hit(const Config &c, const double *p, const double *d, int64_t skip, double &best) {
    const double *box=c.accel;
    int64_t shape[3]={c.ax,c.ay,c.az};
    double lo=0, hi=INFINITY;
    for(int k=0;k<3;k++) {
        double lower=box[k], upper=box[k]+box[k+3]*shape[k];
        if(std::abs(d[k])<1e-15) {
            if(p[k]<lower || p[k]>upper) return -1;
        } else {
            double a=(lower-p[k])/d[k], b=(upper-p[k])/d[k];
            if(a>b) std::swap(a,b);
            lo=std::max(lo,a); hi=std::min(hi,b);
        }
    }
    if(hi<lo) return -1;
    int64_t ijk[3];
    for(int k=0;k<3;k++) {
        double q=(p[k]+lo*d[k]-box[k])/box[k+3];
        ijk[k]=std::clamp<int64_t>(int64_t(std::floor(q)),0,shape[k]-1);
    }
    best=INFINITY;
    int64_t hit=-1;
    while(true) {
        double next=hi;
        int axis=-1;
        for(int k=0;k<3;k++) {
            if(std::abs(d[k])<1e-15) continue;
            double face=box[k]+(ijk[k]+(d[k]>0 ? 1 : 0))*box[k+3];
            double t=(face-p[k])/d[k];
            if(t<next) { next=t; axis=k; }
        }
        int64_t voxel=(ijk[0]*c.ay+ijk[1])*c.az+ijk[2];
        for(int64_t i=c.accel_start[voxel]; i<c.accel_start[voxel+1]; i++) {
            int64_t f=c.accel_items[i];
            if(f==skip) continue;
            const double *n=exterior_plane(c, f);
            if(dot(n, d) >= 0) continue;          // leaving, not entering, the owner cell
            const int64_t *ids=c.face_nodes+f*3;
            const double *a=c.points+ids[0]*3, *b=c.points+ids[1]*3, *e=c.points+ids[2]*3;
            double e1[3], e2[3], s[3];
            for(int k=0;k<3;k++) { e1[k]=b[k]-a[k]; e2[k]=e[k]-a[k]; s[k]=p[k]-a[k]; }
            double h[3]={d[1]*e2[2]-d[2]*e2[1], d[2]*e2[0]-d[0]*e2[2], d[0]*e2[1]-d[1]*e2[0]};
            double det=dot(e1,h);
            if(std::abs(det)<1e-300) continue;
            double u=dot(s,h)/det;
            if(u<-1e-10 || u>1+1e-10) continue;
            double q[3]={s[1]*e1[2]-s[2]*e1[1], s[2]*e1[0]-s[0]*e1[2], s[0]*e1[1]-s[1]*e1[0]};
            double v=dot(d,q)/det;
            if(v<-1e-10 || u+v>1+1e-10) continue;
            double t=dot(e2,q)/det;
            // A ray leaving through a convex edge grazes the neighbouring face at t ~ 0: not an entry.
            double scale=std::max({std::abs(p[0]),std::abs(p[1]),std::abs(p[2]),
                                   box[3]*shape[0],box[4]*shape[1],box[5]*shape[2]});
            double roundoff=64*std::numeric_limits<double>::epsilon()*scale;
            if(t>roundoff && t<best) { best=t; hit=f; }
        }
        if(hit>=0 && best<=next+c.tolerance) return hit;
        if(axis<0 || next>=hi) return hit;
        ijk[axis]+=d[axis]>0 ? 1 : -1;
        if(ijk[axis]<0 || ijk[axis]>=shape[axis]) return hit;
    }
}

struct Path {
    int32_t *codes;
    int64_t depth, count;
    int32_t last;
    void add(int64_t id, int type) {
        int32_t code=int32_t((id+1)*16+type);
        if(type==VOLUME && code==last) return;    // consecutive volume scattering in one domain
        if(count<depth) codes[count]=code;
        count++;
        last=code;
    }
};

// Interaction at `face`, the packet travelling in cell `from` (-1: ambient) towards `to` (-1: ambient) with
// `normal` the unit normal pointing from `from` into `to`. Returns the cell the packet continues in.
int64_t interact(const Config &c, std::mt19937_64 &rng, int64_t face, const double *normal, int64_t from,
                 int64_t to, double *d, double &power, double *sf, double *eb, int64_t *ev, Path &path,
                 double &ended) {
    const double *s=c.surfaces+face*SF;
    int64_t label=c.face_labels[face];
    double n1=from<0 ? c.outside_index : c.properties[from*7], n2=to<0 ? c.outside_index : c.properties[to*7];
    sf[face*SC]+=power;
    double a=power*s[2];
    eb[3]+=a; sf[face*SC+1]+=a; power-=a;
    if(power<=0 || s[2]>=1) { ended=a; power=0; path.add(label, ABSORBED); return from; }
    double ci=std::clamp(dot(normal,d),0.0,1.0), si=std::sqrt(std::max(0.0,1-ci*ci));
    double tis_r=s[6]>=0 ? abg_tis(c.surface_tables+int64_t(s[6]), si) : 0;
    double beta_t=n1/n2*si;
    double tis_t=(s[7]>=0 && beta_t<1) ? abg_tis(c.surface_tables+int64_t(s[7]), beta_t) : 0;
    double pick=uniform(rng)*(1-s[2]);
    double spec[3];
    for(int k=0;k<3;k++) spec[k]=d[k]-2*ci*normal[k];
    double back[3]={-normal[0],-normal[1],-normal[2]};
    if(pick<s[1]) {
        ev[2]++;
        for(int k=0;k<3;k++) d[k]=back[k];
        turn(d,std::sqrt(uniform(rng)),2*pi*uniform(rng));
        if(label>=0) path.add(label, LAMBERT);
        return from;
    }
    pick-=s[1];
    if(pick<s[0]) {
        ev[2]++;
        for(int k=0;k<3;k++) d[k]=spec[k];
        if(label>=0) path.add(label, SPECULAR);
        return from;
    }
    pick-=s[0];
    if(pick<tis_r) {
        ev[2]++;
        if(!abg_sample(c.surface_tables+int64_t(s[6]), back, spec, d, rng))
            for(int k=0;k<3;k++) d[k]=spec[k];
        if(label>=0) path.add(label, ABG_R);
        return from;
    }
    pick-=tis_r;
    double ratio=n1/n2, ct=0;
    bool transmit;
    int type=TRANSMIT;
    if(pick<tis_t) {
        ct=std::sqrt(std::max(0.0,1-beta_t*beta_t));
        double refracted[3];
        for(int k=0;k<3;k++) refracted[k]=ratio*d[k]+(ct-ratio*ci)*normal[k];
        if(!abg_sample(c.surface_tables+int64_t(s[7]), normal, refracted, d, rng))
            for(int k=0;k<3;k++) d[k]=refracted[k];
        transmit=true;
        type=ABG_T;
    } else {
        int64_t front=int64_t(s[5]);
        double table=(from==front) ? s[3] : s[4];
        if(table>=0) {
            const double *t=c.surface_tables+int64_t(table);
            int64_t m=int64_t(t[0]);
            double r=lookup(t+1, m, ci), absorbed=std::clamp(lookup(t+1+m, m, ci), 0.0, 1.0);
            double lost=power*absorbed;
            eb[3]+=lost; sf[face*SC+1]+=lost; power-=lost;
            if(power<=0) { ended=lost; power=0; path.add(label, ABSORBED); return from; }
            fresnel(ci,n1,n2,ct);
            transmit=ct>0 && uniform(rng)*(1-absorbed)>=r;
        } else {
            transmit=uniform(rng)>=fresnel(ci,n1,n2,ct);
        }
        if(!transmit) {
            ev[2]++;
            for(int k=0;k<3;k++) d[k]=spec[k];
            if(label>=0) path.add(label, SPECULAR);
            return from;
        }
        for(int k=0;k<3;k++) d[k]=ratio*d[k]+(ct-ratio*ci)*normal[k];
    }
    if(from>=0 && to>=0) sf[face*SC+(from<to ? 3 : 4)]+=power;
    else if(to<0) sf[face*SC+2]+=power;
    else sf[face*SC+5]+=power;
    if(from<0) path.add(label, type==ABG_T ? ABG_T : ENTER);
    else if(to<0) path.add(label, type==ABG_T ? ABG_T : ESCAPE);
    else if(label>=0 && (type==ABG_T || n1!=n2)) path.add(label, type);
    return to;
}
}

// score: batch, cell, [integral P ds, absorbed W, vector integral P direction ds].
// surface: batch, face, SC channels (see above).
// balance: batch, [emitted, escaped, volume absorption, surface absorption, limited, lost].
// paths: packet, path_depth codes; path_count: events per packet; terminal: power ending the path (escape or
// complete absorption at a surface).
OPTICAL_API void optical_run(const Config *cfg, double *score, double *surface,
                            double *balance, int64_t *events, double *history, double *grid_score,
                            int32_t *paths, int64_t *path_count, double *terminal) {
    const Config &c = *cfg;
    #pragma omp parallel for num_threads(c.threads) schedule(static)
    for (int64_t batch=0; batch<c.batches; batch++) {
        std::mt19937_64 rng(c.seeds[batch]);
        double *sc = score + batch*c.cells*5;
        double *sf = surface + batch*c.faces*SC;
        double *eb = balance + batch*6;
        int64_t *ev = events + batch*3;
        double *gs=grid_score+batch*c.gx*c.gy*c.gz*5;
        for (int64_t j=0; j<c.packets; j++) {
            int64_t packet = batch*c.packets+j;
            const double *src = c.launch + packet*7;
            double p[3] = {src[0],src[1],src[2]}, d[3] = {src[3],src[4],src[5]}, power=src[6];
            int64_t cell = c.initial_cells[packet], last_face=-1;
            Path path{c.path_depth ? paths+packet*c.path_depth : nullptr, c.path_depth, 0, -1};
            double tau = -std::log(uniform(rng)), ended=0;
            eb[0] += power;
            for (int64_t step=0; step<c.max_events; step++) {
                if (packet < c.histories) {
                    double *h = history + (packet*(c.max_events+1)+step)*4;
                    for(int k=0;k<3;k++) h[k]=p[k];
                    h[3]=power;
                }
                ev[0]++;
                if (cell < 0) {
                    double t=INFINITY;
                    int64_t hit=c.ambient ? ambient_hit(c, p, d, last_face, t) : -1;
                    if (hit<0) {
                        grid_segment(c, gs, p, d, INFINITY, power, 0);
                        eb[1]+=power;
                        if((path.last & 15)!=ESCAPE) path.add(-1, ESCAPE);    // into the ambient, to infinity
                        ended=power; power=0;
                        break;
                    }
                    grid_segment(c, gs, p, d, t, power, 0);
                    for(int k=0;k<3;k++) p[k]+=t*d[k];
                    const double *plane=exterior_plane(c, hit);
                    double inward[3]={-plane[0],-plane[1],-plane[2]};
                    cell=interact(c, rng, hit, inward, -1, c.exterior[hit*2], d, power, sf, eb, ev, path, ended);
                    last_face=hit;
                } else {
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
                    if (power==0) {
                        if (packet<c.histories) {
                            double *h=history+(packet*(c.max_events+1)+step+1)*4;
                            for(int k=0;k<3;k++) h[k]=p[k];
                            h[3]=power;
                        }
                        break;
                    }
                    if (scattering) {
                        ev[1]++;
                        double mu=scatter_mu(prop,c.phase_tables,rng);
                        turn(d, mu, 2*pi*uniform(rng));
                        tau=-std::log(uniform(rng));
                        path.add(c.cell_domains[cell], VOLUME);
                    } else {
                        tau=std::max(0.0,tau-prop[2]*length);
                        int64_t face=c.face_ids[cell*4+f], next=c.neighbours[cell*4+f];
                        int64_t now=interact(c, rng, face, plane+f*4, cell, next, d, power, sf, eb, ev, path, ended);
                        if(power>0 && now<0) {
                            last_face=face;
                            if(!c.ambient) { eb[1]+=power; ended=power; power=0; }
                        }
                        cell=now;
                    }
                }
                if (packet<c.histories) {
                    double *h=history+(packet*(c.max_events+1)+step+1)*4;
                    for(int k=0;k<3;k++) h[k]=p[k];
                    h[3]=power;
                }
                if(power==0) break;
            }
            if(power>0) eb[4]+=power;
            if(c.path_depth) { path_count[packet]=path.count; terminal[packet]=ended; }
        }
    }
}

OPTICAL_API void optical_phase_samples(const double *properties, const double *table,
                                      int64_t count, uint64_t seed, double *output) {
    std::mt19937_64 rng(seed);
    for(int64_t i=0;i<count;i++) output[i]=scatter_mu(properties,table,rng);
}

// Verification helper: scattered directions of an ABg table about `spec` on the side of `axis`.
OPTICAL_API void optical_abg_samples(const double *table, const double *axis, const double *spec,
                                    int64_t count, uint64_t seed, double *output) {
    std::mt19937_64 rng(seed);
    for(int64_t i=0;i<count;i++)
        if(!abg_sample(table, axis, spec, output+i*3, rng)) for(int k=0;k<3;k++) output[i*3+k]=NAN;
}
