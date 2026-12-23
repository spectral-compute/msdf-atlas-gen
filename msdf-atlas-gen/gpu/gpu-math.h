
#pragma once

// Device versions of the msdfgen core routines used by the GPU generator. Each function follows its namesake in msdfgen/core.

#include <cfloat>
#include <cmath>

namespace msdf_atlas {
namespace gpu {

#define DEV __device__ __forceinline__

struct Vec2 {
    double x, y;
};

struct Edge {
    Vec2 p[4];
    /// Normalized directions at the start and end point
    Vec2 aDir, bDir;
    /// Bisectors of the angles between this edge and the previous / next one
    Vec2 aBisector, bBisector;
    double yMin, yMax;
    int type; // 1 = linear, 2 = quadratic, 3 = cubic (same as msdfgen's EDGE_TYPE)
    int color;
    int flags;
};

enum {
    EDGE_NO_A_DIR = 1,
    EDGE_NO_B_DIR = 2,
    EDGE_STARTS_WITH_CORNER = 4
};

/// Single precision summary of an edge, used to find out which edges can be skipped
struct EdgeBounds {
    float ax, ay, bx, by;
    /// The edge is nowhere further than this from its chord (the line segment between its end points)
    float deviation;
    int type;
    /// Points at 1/4, 1/2, 3/4 of a curve and the deviation from the four chords between them
    float x[3], y[3];
    float partDeviation;
    float aDirX, aDirY, bDirX, bDirY;
    float aBisectorX, aBisectorY, bBisectorX, bBisectorY;
    int color;
    float xMin, yMin, yMax;
};

struct Contour {
    int edgeStart, edgeEnd;
    int winding;
};

struct Glyph {
    double scale;
    Vec2 translate;
    double mapScale, mapTranslate;
    float zeroValue;
    /// Upper bound of the error of the single precision distances
    float tolerance;
    int contourStart, contourEnd;
    int atlasX, atlasY, w, h;
    int pixelStart;
    int tileStart;
};

DEV Vec2 operator+(Vec2 a, Vec2 b) { return Vec2 { a.x+b.x, a.y+b.y }; }
DEV Vec2 operator-(Vec2 a, Vec2 b) { return Vec2 { a.x-b.x, a.y-b.y }; }
DEV Vec2 operator-(Vec2 a) { return Vec2 { -a.x, -a.y }; }
DEV Vec2 operator*(double a, Vec2 b) { return Vec2 { a*b.x, a*b.y }; }
DEV double dot(Vec2 a, Vec2 b) { return a.x*b.x+a.y*b.y; }
DEV double cross(Vec2 a, Vec2 b) { return a.x*b.y-a.y*b.x; }
DEV double length(Vec2 a) { return sqrt(a.x*a.x+a.y*a.y); }
DEV double nonZeroSign(double x) { return x > 0 ? 1. : -1.; }
DEV Vec2 normalize(Vec2 a) {
    double len = length(a);
    return len ? Vec2 { a.x/len, a.y/len } : Vec2 { 0, 1 };
}

template <typename T>
DEV T min2(T a, T b) { return b < a ? b : a; }
template <typename T>
DEV T max2(T a, T b) { return a < b ? b : a; }
template <typename T>
DEV T median(T a, T b, T c) { return max2(min2(a, b), min2(max2(a, b), c)); }
DEV float mixf(float a, float b, double w) { return float((1.-w)*a+w*b); }

struct SignedDistance {
    double distance, dot;
};

DEV bool operator<(const SignedDistance &a, const SignedDistance &b) {
    return fabs(a.distance) < fabs(b.distance) || (fabs(a.distance) == fabs(b.distance) && a.dot < b.dot);
}

DEV int solveQuadratic(double x[2], double a, double b, double c) {
    if (a == 0 || fabs(b) > 1e12*fabs(a)) {
        if (b == 0)
            return 0; // The callers treat "infinitely many" (-1) like "none"
        x[0] = -c/b;
        return 1;
    }
    double dscr = b*b-4*a*c;
    if (dscr > 0) {
        dscr = sqrt(dscr);
        x[0] = (-b+dscr)/(2*a);
        x[1] = (-b-dscr)/(2*a);
        return 2;
    } else if (dscr == 0) {
        x[0] = -b/(2*a);
        return 1;
    }
    return 0;
}

DEV int solveCubic(double x[3], double a, double b, double c, double d) {
    if (a != 0) {
        double bn = b/a;
        if (fabs(bn) < 1e6) {
            double cn = c/a, dn = d/a;
            double a2 = bn*bn;
            double q = 1/9.*(a2-3*cn);
            double r = 1/54.*(bn*(2*a2-9*cn)+27*dn);
            double r2 = r*r;
            double q3 = q*q*q;
            bn *= 1/3.;
            if (r2 < q3) {
                double t = r/sqrt(q3);
                if (t < -1) t = -1;
                if (t > 1) t = 1;
                t = acos(t);
                q = -2*sqrt(q);
                x[0] = q*cos(1/3.*t)-bn;
                x[1] = q*cos(1/3.*(t+2*M_PI))-bn;
                x[2] = q*cos(1/3.*(t-2*M_PI))-bn;
                return 3;
            } else {
                double u = (r < 0 ? 1 : -1)*cbrt(fabs(r)+sqrt(r2-q3));
                double v = u == 0 ? 0 : q/u;
                x[0] = (u+v)-bn;
                if (u == v || fabs(u-v) < 1e-12*fabs(u+v)) {
                    x[1] = -.5*(u+v)-bn;
                    return 2;
                }
                return 1;
            }
        }
    }
    return solveQuadratic(x, b, c, d);
}

/// Single precision distance between a point and a line segment
DEV float segmentDistance(float px, float py, float ax, float ay, float bx, float by) {
    float x = px-ax, y = py-ay;
    float dx = bx-ax, dy = by-ay;
    float lengthSquared = dx*dx+dy*dy;
    float t = lengthSquared > 0.f ? fminf(fmaxf((x*dx+y*dy)/lengthSquared, 0.f), 1.f) : 0.f;
    x -= t*dx, y -= t*dy;
    return sqrtf(x*x+y*y);
}

/// Returns true if the whole edge is certainly further from the point than the limit
DEV bool isFurtherThan(const EdgeBounds &b, float px, float py, float limit) {
    if (segmentDistance(px, py, b.ax, b.ay, b.bx, b.by)-b.deviation > limit)
        return true;
    if (b.type == 1)
        return false;
    float d = fminf(
        fminf(segmentDistance(px, py, b.ax, b.ay, b.x[0], b.y[0]), segmentDistance(px, py, b.x[0], b.y[0], b.x[1], b.y[1])),
        fminf(segmentDistance(px, py, b.x[1], b.y[1], b.x[2], b.y[2]), segmentDistance(px, py, b.x[2], b.y[2], b.bx, b.by))
    );
    return d-b.partDeviation > limit;
}

DEV Vec2 startDirection(const Edge &e) {
    Vec2 d = e.p[1]-e.p[0];
    if (e.type > 1 && !d.x && !d.y)
        d = e.p[2]-e.p[0];
    return d;
}

DEV Vec2 endDirection(const Edge &e) {
    Vec2 d = e.p[e.type]-e.p[e.type-1];
    if (e.type > 1 && !d.x && !d.y)
        d = e.p[e.type]-e.p[e.type-2];
    return d;
}

/// param is only used in comparisons with 0 and 1, so it's one of -1, .5, 2 here, which saves a division
DEV SignedDistance linearDistance(const Edge &e, Vec2 origin, double &param) {
    Vec2 aq = origin-e.p[0];
    Vec2 ab = e.p[1]-e.p[0];
    double projection = dot(aq, ab), lengthSquared = dot(ab, ab);
    param = projection < 0 ? -1 : projection > lengthSquared ? 2 : .5;
    Vec2 eq = (projection > .5*lengthSquared ? e.p[1] : e.p[0])-origin;
    double endpointDistanceSquared = dot(eq, eq);
    if (projection > 0 && projection < lengthSquared) {
        double orthoDistance = cross(aq, e.aDir);
        // The square root is only needed if it's a close call
        if (orthoDistance*orthoDistance < (1-1e-12)*endpointDistanceSquared || fabs(orthoDistance) < sqrt(endpointDistanceSquared))
            return SignedDistance { orthoDistance, 0 };
    }
    double endpointDistance = sqrt(endpointDistanceSquared);
    Vec2 direction = { 0, 1 };
    if (endpointDistance)
        direction.x = eq.x/endpointDistance, direction.y = eq.y/endpointDistance;
    return SignedDistance { nonZeroSign(cross(aq, ab))*endpointDistance, fabs(dot(e.aDir, direction)) };
}

/// Common ending of the quadratic and cubic distance
DEV SignedDistance finishDistance(const Edge &e, Vec2 qa, Vec2 qb, double minDistance, double param) {
    if (param >= 0 && param <= 1)
        return SignedDistance { minDistance, 0 };
    if (param < .5)
        return SignedDistance { minDistance, fabs(dot(e.aDir, normalize(qa))) };
    return SignedDistance { minDistance, fabs(dot(e.bDir, normalize(qb))) };
}

DEV SignedDistance quadraticDistance(const Edge &e, Vec2 origin, double &param) {
    Vec2 qa = e.p[0]-origin;
    Vec2 qb = e.p[2]-origin;
    Vec2 ab = e.p[1]-e.p[0];
    Vec2 br = e.p[2]-e.p[1]-ab;
    double t[3];
    int solutions = solveCubic(t, dot(br, br), 3*dot(ab, br), 2*dot(ab, ab)+dot(qa, br), dot(qa, ab));

    Vec2 epDir = startDirection(e);
    double minDistance = nonZeroSign(cross(epDir, qa))*length(qa);
    param = -dot(qa, epDir)/dot(epDir, epDir);
    double distance = length(qb);
    if (distance < fabs(minDistance)) {
        epDir = endDirection(e);
        minDistance = nonZeroSign(cross(epDir, qb))*distance;
        param = dot(origin-e.p[1], epDir)/dot(epDir, epDir);
    }
    for (int i = 0; i < solutions; ++i) {
        if (t[i] > 0 && t[i] < 1) {
            Vec2 qe = qa+2*t[i]*ab+t[i]*t[i]*br;
            distance = length(qe);
            if (distance <= fabs(minDistance)) {
                minDistance = nonZeroSign(cross(ab+t[i]*br, qe))*distance;
                param = t[i];
            }
        }
    }
    return finishDistance(e, qa, qb, minDistance, param);
}

#define CUBIC_SEARCH_STARTS 4
#define CUBIC_SEARCH_STEPS 4

DEV SignedDistance cubicDistance(const Edge &e, Vec2 origin, double &param) {
    Vec2 qa = e.p[0]-origin;
    Vec2 qb = e.p[3]-origin;
    Vec2 ab = e.p[1]-e.p[0];
    Vec2 br = e.p[2]-e.p[1]-ab;
    Vec2 as = (e.p[3]-e.p[2])-(e.p[2]-e.p[1])-br;

    Vec2 epDir = startDirection(e);
    double minDistance = nonZeroSign(cross(epDir, qa))*length(qa);
    param = -dot(qa, epDir)/dot(epDir, epDir);
    double distance = length(qb);
    if (distance < fabs(minDistance)) {
        epDir = endDirection(e);
        minDistance = nonZeroSign(cross(epDir, qb))*distance;
        param = dot(epDir-qb, epDir)/dot(epDir, epDir);
    }
    // The iterative search only has to find the parameter t, whose error has a negligible (quadratic) effect on the distance, so it runs in single precision.
    // The distance itself is then computed in double precision. This doesn't hold very close to the curve (where the effect is linear and the sign is at stake)
    // or if the search hasn't converged (where the result depends on the exact values of all steps, and there may be several almost equally close points),
    // so in those cases, the search is repeated in double precision.
    float qax = float(qa.x), qay = float(qa.y), abx = float(ab.x), aby = float(ab.y), brx = float(br.x), bry = float(br.y), asx = float(as.x), asy = float(as.y);
    float found[CUBIC_SEARCH_STARTS+1], foundDistance[CUBIC_SEARCH_STARTS+1];
    bool inexact[CUBIC_SEARCH_STARTS+1];
    float size = fabsf(abx)+fabsf(aby)+fabsf(brx)+fabsf(bry)+fabsf(asx)+fabsf(asy);
    float nearest = FLT_MAX;
    for (int i = 0; i <= CUBIC_SEARCH_STARTS; ++i) {
        float t = 1.f/CUBIC_SEARCH_STARTS*i, improvedT = t;
        float qex, qey, lastStep;
        int step = 0;
        // Set if the search in single precision may take a different path than in double precision
        bool unstable = false;
        do {
            t = improvedT;
            qex = qax+t*(3*abx+t*(3*brx+t*asx)), qey = qay+t*(3*aby+t*(3*bry+t*asy));
            if (step == CUBIC_SEARCH_STEPS)
                break;
            float d1x = 3*abx+t*(6*brx+3*t*asx), d1y = 3*aby+t*(6*bry+3*t*asy);
            float d2x = 6*brx+6*t*asx, d2y = 6*bry+6*t*asy;
            float d1d1 = d1x*d1x+d1y*d1y, qed2 = qex*d2x+qey*d2y;
            improvedT = t-(qex*d1x+qey*d1y)/(d1d1+qed2);
            // The denominator is a small difference of large numbers or the derivative is close to zero
            unstable |= fabsf(d1d1+qed2) < 1e-3f*d1d1 || d1d1 < 1e-3f*size*size;
            lastStep = improvedT-t;
            // The search may stop one step earlier or later
            unstable |= fabsf(improvedT) < 1e-3f || fabsf(improvedT-1) < 1e-3f;
            ++step;
        } while (improvedT > 0 && improvedT < 1);
        found[i] = t;
        // If not even the first step stays within the curve, the starting point isn't considered
        foundDistance[i] = step > 1 ? sqrtf(qex*qex+qey*qey) : FLT_MAX;
        // Only a search that has clearly converged, or left the curve with the first step, is certain to end up at the same point as in double precision
        unstable |= step > 1 && !(fabsf(lastStep) < 1e-3f);
        inexact[i] = unstable || !(foundDistance[i] > 1e-2f*size);
        if (unstable)
            foundDistance[i] = 0; // Always try again
        else
            nearest = fminf(nearest, foundDistance[i]);
    }
    float previous = -1.f;
    for (int i = 0; i <= CUBIC_SEARCH_STARTS; ++i)
        // Different starting points usually lead to the same solution
        if (foundDistance[i] < FLT_MAX && foundDistance[i] <= nearest*1.0001f+1e-5f*size && (inexact[i] || fabsf(found[i]-previous) > 1e-5f)) {
            if (!inexact[i])
                previous = found[i];
            double t = found[i];
            if (inexact[i]) {
                t = 1./CUBIC_SEARCH_STARTS*i;
                int step = 0;
                for (; step < CUBIC_SEARCH_STEPS; ++step) {
                    Vec2 qe = qa+3*t*ab+3*t*t*br+t*t*t*as;
                    Vec2 d1 = 3*ab+6*t*br+3*t*t*as;
                    double improvedT = t-dot(qe, d1)/(dot(d1, d1)+dot(qe, 6*br+6*t*as));
                    if (!(improvedT > 0 && improvedT < 1))
                        break;
                    t = improvedT;
                }
                if (!step)
                    continue;
            }
            Vec2 qe = qa+3*t*ab+3*t*t*br+t*t*t*as;
            distance = length(qe);
            if (distance < fabs(minDistance)) {
                minDistance = nonZeroSign(cross(3*ab+6*t*br+3*t*t*as, qe))*distance;
                param = t;
            }
        }
    return finishDistance(e, qa, qb, minDistance, param);
}

DEV SignedDistance signedDistance(const Edge &e, Vec2 origin, double &param) {
    switch (e.type) {
        case 1:
            return linearDistance(e, origin, param);
        case 2:
            return quadraticDistance(e, origin, param);
        default:
            return cubicDistance(e, origin, param);
    }
}

/// Sum of the directions of the edge's intersections with the horizontal line at p.y that are not to the right of p.x (see EdgeSegment::scanlineIntersections)
DEV int windingContribution(const Edge &e, Vec2 origin) {
    double y = origin.y;
    if (y < e.yMin || y > e.yMax)
        return 0;
    const Vec2 &first = e.p[0], &last = e.p[e.type];
    if (e.type == 1) {
        if ((y >= first.y && y < last.y) || (y >= last.y && y < first.y)) {
            double param = (y-first.y)/(last.y-first.y);
            if ((1.-param)*first.x+param*last.x <= origin.x)
                return first.y < last.y ? 1 : -1;
        }
        return 0;
    }
    double x[4];
    int dy[4];
    int maxTotal = e.type;
    int total = 0;
    int nextDY = y > first.y ? 1 : -1;
    x[0] = first.x;
    if (first.y == y) {
        bool startsUp = first.y < e.p[1].y || (first.y == e.p[1].y && (first.y < e.p[2].y || (e.type == 3 && first.y == e.p[2].y && first.y < e.p[3].y)));
        if (startsUp)
            dy[total++] = 1;
        else
            nextDY = 1;
    }
    Vec2 ab = e.p[1]-e.p[0];
    Vec2 br = e.p[2]-e.p[1]-ab;
    Vec2 as = { 0, 0 };
    double t[3];
    int solutions;
    if (e.type == 2)
        solutions = solveQuadratic(t, br.y, 2*ab.y, first.y-y);
    else {
        as = (e.p[3]-e.p[2])-(e.p[2]-e.p[1])-br;
        solutions = solveCubic(t, as.y, 3*br.y, 3*ab.y, first.y-y);
    }
    double tmp;
    if (solutions >= 2) {
        if (t[0] > t[1])
            tmp = t[0], t[0] = t[1], t[1] = tmp;
        if (solutions >= 3 && t[1] > t[2]) {
            tmp = t[1], t[1] = t[2], t[2] = tmp;
            if (t[0] > t[1])
                tmp = t[0], t[0] = t[1], t[1] = tmp;
        }
    }
    for (int i = 0; i < solutions && total < maxTotal; ++i) {
        if (t[i] >= 0 && t[i] <= 1) {
            double slope;
            if (e.type == 2) {
                x[total] = first.x+2*t[i]*ab.x+t[i]*t[i]*br.x;
                slope = ab.y+t[i]*br.y;
            } else {
                x[total] = first.x+3*t[i]*ab.x+3*t[i]*t[i]*br.x+t[i]*t[i]*t[i]*as.x;
                slope = ab.y+2*t[i]*br.y+t[i]*t[i]*as.y;
            }
            if (nextDY*slope >= 0) {
                dy[total++] = nextDY;
                nextDY = -nextDY;
            }
        }
    }
    if (last.y == y) {
        if (nextDY > 0 && total > 0) {
            --total;
            nextDY = -1;
        }
        const Vec2 &c1 = e.p[e.type-1], &c2 = e.p[e.type-2];
        bool endsDown = last.y < c1.y || (last.y == c1.y && (last.y < c2.y || (e.type == 3 && last.y == c2.y && last.y < first.y)));
        if (endsDown && total < maxTotal) {
            x[total] = last.x;
            if (nextDY < 0) {
                dy[total++] = -1;
                nextDY = 1;
            }
        }
    }
    if (nextDY != (y >= last.y ? 1 : -1)) {
        if (total > 0)
            --total;
        else {
            if (fabs(last.y-y) < fabs(first.y-y))
                x[total] = last.x;
            dy[total++] = nextDY;
        }
    }
    int sum = 0;
    for (int i = 0; i < total; ++i)
        if (x[i] <= origin.x)
            sum += dy[i];
    return sum;
}

/// State of a single color channel (PerpendicularDistanceSelectorBase)
struct Channel {
    SignedDistance minTrue;
    double minNegative, minPositive;
    double nearParam;
    int nearEdge;

    DEV void reset() {
        minTrue.distance = -DBL_MAX;
        minTrue.dot = 0;
        minNegative = -DBL_MAX;
        minPositive = DBL_MAX;
        nearEdge = -1;
        nearParam = 0;
    }

    DEV void addTrueDistance(int edge, const SignedDistance &distance, double param) {
        // The edges are not always added in order, but if there are several equally close ones, it has to be the first one
        if (distance < minTrue || (edge < nearEdge && !(minTrue < distance))) {
            minTrue = distance;
            nearEdge = edge;
            nearParam = param;
        }
    }

    DEV void addPerpendicularDistance(double distance) {
        if (distance <= 0 && distance > minNegative)
            minNegative = distance;
        if (distance >= 0 && distance < minPositive)
            minPositive = distance;
    }

    DEV void merge(const Channel &other) {
        if (other.minTrue < minTrue) {
            minTrue = other.minTrue;
            nearEdge = other.nearEdge;
            nearParam = other.nearParam;
        }
        if (other.minNegative > minNegative)
            minNegative = other.minNegative;
        if (other.minPositive < minPositive)
            minPositive = other.minPositive;
    }

    DEV double distance(const Edge *edges, Vec2 p) const {
        double minDistance = minTrue.distance < 0 ? minNegative : minPositive;
        if (nearEdge >= 0) {
            const Edge &e = edges[nearEdge];
            double d = minTrue.distance;
            if (nearParam < 0) {
                Vec2 aq = p-e.p[0];
                if (dot(aq, e.aDir) < 0) {
                    double pd = cross(aq, e.aDir);
                    if (fabs(pd) <= fabs(d))
                        d = pd;
                }
            } else if (nearParam > 1) {
                Vec2 bq = p-e.p[e.type];
                if (dot(bq, e.bDir) > 0) {
                    double pd = cross(bq, e.bDir);
                    if (fabs(pd) <= fabs(d))
                        d = pd;
                }
            }
            if (fabs(d) < fabs(minDistance))
                minDistance = d;
        }
        return minDistance;
    }
};

struct MultiDistance {
    double r, g, b;
    /// True distance (4th channel), only computed if there is one
    double a;
    DEV double resolve() const { return median(r, g, b); }
};

/// MultiDistanceSelector
struct Selector {
    Channel c[3];

    DEV void reset() {
        c[0].reset(), c[1].reset(), c[2].reset();
    }

    DEV void addPerpendicularDistance(int color, double distance) {
        for (int i = 0; i < 3; ++i)
            if (color>>i&1)
                c[i].addPerpendicularDistance(distance);
    }

    /// Adds the exact distance to an edge and lowers the limits of its channels accordingly
    DEV void addExact(const Edge *edges, int index, Vec2 p, float limit[3], float tolerance) {
        const Edge &e = edges[index];
        double param;
        SignedDistance distance = signedDistance(e, p, param);
        for (int i = 0; i < 3; ++i)
            if (e.color>>i&1) {
                c[i].addTrueDistance(index, distance, param);
                limit[i] = fminf(limit[i], float(fabs(distance.distance))+tolerance);
            }
        addPerpendicularA(e, p, fabs(distance.distance));
        addPerpendicularB(e, p, fabs(distance.distance));
    }

    /// Adds the edges of a contour that are in the list between start and end. Has the same result as MultiDistanceSelector::addEdge for each edge, but only computes the (expensive) exact distances to edges that can affect the result.
    DEV void addContour(const Edge *edges, const EdgeBounds *bounds, const unsigned short *list, int start, int end, Vec2 p, float tolerance) {
        float px = float(p.x), py = float(p.y);
        // For each channel, find the edge that is probably the nearest one and compute its exact distance, which is an upper bound.
        float nearest[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
        int nearestEdge[3] = { -1, -1, -1 };
        for (int i = start; i < end; ++i) {
            int e = list[i];
            const EdgeBounds &b = bounds[e];
            float d = segmentDistance(px, py, b.ax, b.ay, b.bx, b.by)+.5f*b.deviation;
            for (int i = 0; i < 3; ++i)
                if (b.color>>i&1 && d < nearest[i])
                    nearest[i] = d, nearestEdge[i] = e;
        }
        float limit[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
        for (int i = 0; i < 3; ++i)
            if (nearestEdge[i] >= 0 && !(i > 0 && nearestEdge[i] == nearestEdge[0]) && !(i > 1 && nearestEdge[i] == nearestEdge[1]))
                addExact(edges, nearestEdge[i], p, limit, tolerance);

        for (int i = start; i < end; ++i) {
            int e = list[i];
            if (e == nearestEdge[0] || e == nearestEdge[1] || e == nearestEdge[2])
                continue;
            const EdgeBounds &b = bounds[e];
            float edgeLimit = -1.f;
            for (int i = 0; i < 3; ++i)
                if (b.color>>i&1)
                    edgeLimit = fmaxf(edgeLimit, limit[i]);
            edgeLimit += tolerance;
            if (!isFurtherThan(b, px, py, edgeLimit+2*tolerance)) {
                addExact(edges, e, p, limit, tolerance);
                continue;
            }
            // The edge is too far away, but its extension beyond the end points may be close.
            float ax = px-b.ax, ay = py-b.ay, bx = px-b.bx, by = py-b.by;
            float pdA = fabsf(ax*b.aDirY-ay*b.aDirX), pdB = fabsf(bx*b.bDirY-by*b.bDirX);
            bool nearA = pdA <= edgeLimit && ax*b.aBisectorX+ay*b.aBisectorY >= -tolerance && ax*b.aDirX+ay*b.aDirY <= tolerance;
            bool nearB = pdB <= edgeLimit && bx*b.bBisectorX+by*b.bBisectorY <= tolerance && bx*b.bDirX+by*b.bDirY >= -tolerance;
            // Here, both perpendicular distances are lower than edgeLimit and therefore than the edge's true distance
            if (nearA)
                addPerpendicularA(edges[e], p, DBL_MAX);
            if (nearB)
                addPerpendicularB(edges[e], p, DBL_MAX);
        }
    }

    /// Adds the perpendicular distance to the extension of the edge beyond its start point
    DEV void addPerpendicularA(const Edge &e, Vec2 p, double trueDistance) {
        Vec2 ap = p-e.p[0];
        if (dot(ap, e.aBisector) > 0 && !(e.flags&EDGE_NO_A_DIR) && dot(ap, e.aDir) < 0) {
            double pd = cross(ap, e.aDir);
            if (fabs(pd) < trueDistance)
                addPerpendicularDistance(e.color, pd);
        }
    }

    /// Adds the perpendicular distance to the extension of the edge beyond its end point
    DEV void addPerpendicularB(const Edge &e, Vec2 p, double trueDistance) {
        Vec2 bp = p-e.p[e.type];
        if (dot(bp, e.bBisector) < 0 && !(e.flags&EDGE_NO_B_DIR) && dot(bp, e.bDir) > 0) {
            double pd = cross(bp, e.bDir);
            if (fabs(pd) < trueDistance)
                addPerpendicularDistance(e.color, pd);
        }
    }

    DEV void merge(const Selector &other) {
        c[0].merge(other.c[0]), c[1].merge(other.c[1]), c[2].merge(other.c[2]);
    }

    template <int N>
    DEV MultiDistance distance(const Edge *edges, Vec2 p) const {
        return MultiDistance { c[0].distance(edges, p), c[1].distance(edges, p), c[2].distance(edges, p), N >= 4 ? trueDistance() : 0 };
    }

    DEV double trueDistance() const {
        SignedDistance d = c[0].minTrue;
        if (c[1].minTrue < d)
            d = c[1].minTrue;
        if (c[2].minTrue < d)
            d = c[2].minTrue;
        return d.distance;
    }
};

}
}
