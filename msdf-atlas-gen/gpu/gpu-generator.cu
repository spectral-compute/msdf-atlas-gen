
#include <future>
#include <memory>
#include "../Workload.h"
#include "gpu-generator.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>
#include "gpu-math.h"

namespace msdf_atlas {
namespace gpu {

// Pixels are processed in tiles of 8 x 4, one tile per 32 threads, so that threads which run together work on nearby pixels of the same glyph.
#define TILE_W 8
#define TILE_H 4
#define TILE_SIZE (TILE_W*TILE_H)
#define TILES_PER_BLOCK 1
#define BLOCK_SIZE (TILES_PER_BLOCK*TILE_SIZE)

/// Glyphs with more contours than this are left to the CPU
#define MAX_CONTOURS 96
/// ... or more edges than this
#define MAX_EDGES 1024
/// Maximum number of pixels in GPU memory at once
#define MAX_BATCH_PIXELS (128<<20)
/// Maximum number of pixel-edge pairs per launch of the distance kernel, keeps each launch short
#define MAX_LAUNCH_WORK 1.5e8

#define PROTECTED 1

struct Scene {
    const Glyph *glyphs;
    const Contour *contours;
    const Edge *edges;
    const EdgeBounds *bounds;
    int glyphCount;
    /// Outputs of the distance kernel
    float *field;
    signed char *match;
    unsigned char *stencil;
    int *ambiguous;
};

struct Pixel {
    int glyph;
    int x, y;
    int index;
    /// Position within the glyph of the center of the tile
    float tileX, tileY;
};

/// Finds the pixel assigned to the current thread. Returns false if there is none.
static DEV bool locatePixel(Pixel &pixel, const Scene &scene, int firstTile, int tileCount) {
    int tile = blockIdx.x;
    if (tile >= tileCount)
        return false;
    tile += firstTile;
    int lo = 0, hi = scene.glyphCount-1;
    while (lo < hi) {
        int mid = (lo+hi+1)>>1;
        if (scene.glyphs[mid].tileStart <= tile)
            lo = mid;
        else
            hi = mid-1;
    }
    const Glyph &g = scene.glyphs[lo];
    tile -= g.tileStart;
    int tilesPerRow = (g.w+TILE_W-1)/TILE_W;
    int lane = threadIdx.x%TILE_SIZE;
    pixel.glyph = lo;
    pixel.x = tile%tilesPerRow*TILE_W+lane%TILE_W;
    pixel.y = tile/tilesPerRow*TILE_H+lane/TILE_W;
    pixel.tileX = tile%tilesPerRow*TILE_W+.5f*TILE_W;
    pixel.tileY = tile/tilesPerRow*TILE_H+.5f*TILE_H;
    pixel.index = g.pixelStart+pixel.y*g.w+pixel.x;
    return pixel.x < g.w && pixel.y < g.h;
}

/// The edges that can affect any pixel of a tile
struct TileEdges {
    /// Indices of edges (within the glyph) for the distance computation, grouped by contour
    unsigned short distance[MAX_EDGES];
    unsigned short contourStart[MAX_CONTOURS+1];
    /// Indices of edges that may be crossed to the left of a pixel
    unsigned short winding[MAX_EDGES];
    unsigned short windingCount;
};

static DEV float warpMin(float x) {
    for (int i = TILE_SIZE/2; i; i >>= 1)
        x = fminf(x, __shfl_xor_sync(0xffffffffu, x, i));
    return x;
}

/// Appends index to list for each thread where condition is true, keeping the order. Returns the new length of the list.
static DEV int warpAppend(unsigned short *list, int length, int index, bool condition) {
    unsigned mask = __ballot_sync(0xffffffffu, condition);
    int lane = threadIdx.x%TILE_SIZE;
    if (condition)
        list[length+__popc(mask&((1u<<lane)-1))] = (unsigned short) index;
    return length+__popc(mask);
}

/// Finds the edges that can affect any pixel of the tile. The threads of the tile divide the edges between them.
static DEV void cullEdges(TileEdges &tile, const Scene &scene, const Glyph &g, const Pixel &pixel) {
    float scale = float(1/fabs(g.scale));
    float px = float(pixel.tileX/g.scale-g.translate.x), py = float(pixel.tileY/g.scale-g.translate.y);
    float halfW = .5f*(TILE_W-1)*scale+g.tolerance, halfH = .5f*(TILE_H-1)*scale+g.tolerance;
    float radius = sqrtf(halfW*halfW+halfH*halfH)+g.tolerance;
    int lane = threadIdx.x%TILE_SIZE;
    int distanceCount = 0, windingCount = 0;
    int glyphEdges = scene.contours[g.contourStart].edgeStart;
    for (int i = g.contourStart; i < g.contourEnd; ++i) {
        int start = scene.contours[i].edgeStart, end = scene.contours[i].edgeEnd;
        // Upper bounds for the distance to the nearest edge of each channel from anywhere in the tile
        float limit[3] = { FLT_MAX, FLT_MAX, FLT_MAX };
        for (int e = start+lane; e < end; e += TILE_SIZE) {
            const EdgeBounds &b = scene.bounds[e];
            float d = segmentDistance(px, py, b.ax, b.ay, b.bx, b.by)+b.deviation+radius;
            for (int j = 0; j < 3; ++j)
                if (b.color>>j&1)
                    limit[j] = fminf(limit[j], d);
        }
        for (int j = 0; j < 3; ++j)
            limit[j] = warpMin(limit[j]);

        tile.contourStart[i-g.contourStart] = (unsigned short) distanceCount;
        for (int first = start; first < end; first += TILE_SIZE) {
            int e = first+lane;
            bool nearby = false, crossed = false;
            if (e < end) {
                const EdgeBounds &b = scene.bounds[e];
                float edgeLimit = -1.f;
                for (int j = 0; j < 3; ++j)
                    if (b.color>>j&1)
                        edgeLimit = fmaxf(edgeLimit, limit[j]);
                edgeLimit += radius+4*g.tolerance;
                nearby = !isFurtherThan(b, px, py, edgeLimit);
                if (!nearby) {
                    // The extensions of the edge beyond its end points may still be close enough
                    float ax = px-b.ax, ay = py-b.ay, bx = px-b.bx, by = py-b.by;
                    nearby = (
                        fabsf(ax*b.aDirY-ay*b.aDirX) <= edgeLimit && ax*b.aBisectorX+ay*b.aBisectorY >= -radius && ax*b.aDirX+ay*b.aDirY <= radius
                    ) || (
                        fabsf(bx*b.bDirY-by*b.bDirX) <= edgeLimit && bx*b.bBisectorX+by*b.bBisectorY <= radius && bx*b.bDirX+by*b.bDirY >= -radius
                    );
                }
                crossed = !(py+halfH < b.yMin || py-halfH > b.yMax || px+halfW < b.xMin);
            }
            distanceCount = warpAppend(tile.distance, distanceCount, e-glyphEdges, nearby);
            windingCount = warpAppend(tile.winding, windingCount, e-glyphEdges, crossed);
        }
    }
    tile.contourStart[g.contourEnd-g.contourStart] = (unsigned short) distanceCount;
    tile.windingCount = (unsigned short) windingCount;
    __syncthreads();
}

/// OverlappingContourCombiner
static DEV MultiDistance overlappingDistance(const Scene &scene, const TileEdges &tile, const Glyph &g, Vec2 p, double &trueDistance) {
    MultiDistance contourDistances[MAX_CONTOURS];
    Selector shape, inner, outer;
    shape.reset(), inner.reset(), outer.reset();
    int contourCount = g.contourEnd-g.contourStart;
    const Contour *contours = scene.contours+g.contourStart;
    int firstEdge = contours[0].edgeStart;
    const Edge *edges = scene.edges+firstEdge;
    for (int i = 0; i < contourCount; ++i) {
        Selector selector;
        selector.reset();
        selector.addContour(edges, scene.bounds+firstEdge, tile.distance, tile.contourStart[i], tile.contourStart[i+1], p, g.tolerance);
        MultiDistance d = selector.distance(edges, p);
        contourDistances[i] = d;
        shape.merge(selector);
        if (contours[i].winding > 0 && d.resolve() >= 0)
            inner.merge(selector);
        if (contours[i].winding < 0 && d.resolve() <= 0)
            outer.merge(selector);
    }
    trueDistance = shape.trueDistance();

    MultiDistance shapeDistance = shape.distance(edges, p);
    MultiDistance innerDistance = inner.distance(edges, p);
    MultiDistance outerDistance = outer.distance(edges, p);
    double innerScalar = innerDistance.resolve(), outerScalar = outerDistance.resolve();
    MultiDistance distance;
    double scalar;
    int winding;
    if (innerScalar >= 0 && fabs(innerScalar) <= fabs(outerScalar)) {
        distance = innerDistance, scalar = innerScalar;
        winding = 1;
        for (int i = 0; i < contourCount; ++i)
            if (contours[i].winding > 0) {
                double s = contourDistances[i].resolve();
                if (fabs(s) < fabs(outerScalar) && s > scalar)
                    distance = contourDistances[i], scalar = s;
            }
    } else if (outerScalar <= 0 && fabs(outerScalar) < fabs(innerScalar)) {
        distance = outerDistance, scalar = outerScalar;
        winding = -1;
        for (int i = 0; i < contourCount; ++i)
            if (contours[i].winding < 0) {
                double s = contourDistances[i].resolve();
                if (fabs(s) < fabs(innerScalar) && s < scalar)
                    distance = contourDistances[i], scalar = s;
            }
    } else
        return shapeDistance;
    for (int i = 0; i < contourCount; ++i)
        if (contours[i].winding != winding) {
            double s = contourDistances[i].resolve();
            if (s*scalar >= 0 && fabs(s) < fabs(scalar))
                distance = contourDistances[i], scalar = s;
        }
    if (scalar == shapeDistance.resolve())
        distance = shapeDistance;
    return distance;
}

/// Computes the distance field and corrects its signs (generateDistanceField, multiDistanceSignCorrection)
template <int N>
__global__ void distanceKernel(Scene scene, int firstTile, int tileCount) {
    __shared__ TileEdges tile;
    if (blockIdx.x >= tileCount)
        return;
    Pixel pixel;
    bool isInside = locatePixel(pixel, scene, firstTile, tileCount);
    const Glyph &g = scene.glyphs[pixel.glyph];
    cullEdges(tile, scene, g, pixel);
    if (!isInside)
        return;
    Vec2 p = { (pixel.x+.5)/g.scale-g.translate.x, (pixel.y+.5)/g.scale-g.translate.y };

    double trueDistance;
    MultiDistance d = overlappingDistance(scene, tile, g, p, trueDistance);
    float v[4] = {
        float(g.mapScale*(d.r+g.mapTranslate)),
        float(g.mapScale*(d.g+g.mapTranslate)),
        float(g.mapScale*(d.b+g.mapTranslate)),
        float(g.mapScale*(trueDistance+g.mapTranslate))
    };

    int winding = 0;
    float px = float(p.x), py = float(p.y);
    int firstEdge = scene.contours[g.contourStart].edgeStart;
    for (int i = 0; i < tile.windingCount; ++i) {
        int e = firstEdge+tile.winding[i];
        const EdgeBounds &b = scene.bounds[e];
        if (!(py < b.yMin-g.tolerance || py > b.yMax+g.tolerance || px < b.xMin-g.tolerance))
            winding += windingContribution(scene.edges[e], p);
    }
    bool fill = winding != 0;
    float doubleZero = g.zeroValue+g.zeroValue;
    float m = median(v[0], v[1], v[2]);
    signed char match = 1;
    if (m == g.zeroValue) {
        match = 0;
        *scene.ambiguous = 1;
    } else if ((m > g.zeroValue) != fill) {
        v[0] = doubleZero-v[0], v[1] = doubleZero-v[1], v[2] = doubleZero-v[2];
        match = -1;
    }
    if (N >= 4 && (v[3] > g.zeroValue) != fill)
        v[3] = doubleZero-v[3];

    for (int i = 0; i < N; ++i)
        scene.field[N*pixel.index+i] = v[i];
    scene.match[pixel.index] = match;
}

/// Second pass of multiDistanceSignCorrection - pixels exactly on the edge follow the majority of their neighbors
template <int N>
__global__ void ambiguousSignKernel(Scene scene, int tileCount) {
    Pixel pixel;
    if (!locatePixel(pixel, scene, 0, tileCount))
        return;
    const Glyph &g = scene.glyphs[pixel.glyph];
    const signed char *match = scene.match+pixel.index;
    if (*match)
        return;
    int neighborMatch = 0;
    if (pixel.x > 0) neighborMatch += match[-1];
    if (pixel.x < g.w-1) neighborMatch += match[1];
    if (pixel.y > 0) neighborMatch += match[-g.w];
    if (pixel.y < g.h-1) neighborMatch += match[g.w];
    if (neighborMatch < 0) {
        float *v = scene.field+N*pixel.index;
        for (int i = 0; i < 3; ++i)
            v[i] = g.zeroValue+g.zeroValue-v[i];
    }
}

// ERROR CORRECTION - see MSDFErrorCorrection.cpp

/// MSDFErrorCorrection::protectCorners, one thread per edge
__global__ void protectCornersKernel(Scene scene, const int *edgeGlyphs, int edgeCount) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= edgeCount || !(scene.edges[i].flags&EDGE_STARTS_WITH_CORNER))
        return;
    const Glyph &g = scene.glyphs[edgeGlyphs[i]];
    Vec2 p = scene.edges[i].p[0];
    int l = (int) floor(g.scale*(p.x+g.translate.x)-.5);
    int b = (int) floor(g.scale*(p.y+g.translate.y)-.5);
    // Several threads may write to the same pixel, but always the same value
    for (int y = max(b, 0); y <= min(b+1, g.h-1); ++y)
        for (int x = max(l, 0); x <= min(l+1, g.w-1); ++x)
            scene.stencil[g.pixelStart+y*g.w+x] = PROTECTED;
}

static DEV bool edgeBetweenTexelsChannel(const float *a, const float *b, int channel) {
    double t = (a[channel]-.5)/(a[channel]-b[channel]);
    if (t > 0 && t < 1) {
        float c[3] = { mixf(a[0], b[0], t), mixf(a[1], b[1], t), mixf(a[2], b[2], t) };
        return median(c[0], c[1], c[2]) == c[channel];
    }
    return false;
}

/// Returns true if texel a has to be protected because of an edge between texels a, b
static DEV bool isExtremeAtEdge(const float *a, const float *b, float radius) {
    float am = median(a[0], a[1], a[2]);
    float bm = median(b[0], b[1], b[2]);
    if (!(fabsf(am-.5f)+fabsf(bm-.5f) < radius))
        return false;
    for (int i = 0; i < 3; ++i)
        if (a[i] != am && edgeBetweenTexelsChannel(a, b, i))
            return true;
    return false;
}

static DEV bool isExtremeAtEdgeReverse(const float *a, const float *b, float radius) {
    // The interpolation in edgeBetweenTexelsChannel isn't perfectly symmetrical, so the order of the texels must be the same as in the CPU version
    float am = median(a[0], a[1], a[2]);
    float bm = median(b[0], b[1], b[2]);
    if (!(fabsf(am-.5f)+fabsf(bm-.5f) < radius))
        return false;
    for (int i = 0; i < 3; ++i)
        if (b[i] != bm && edgeBetweenTexelsChannel(a, b, i))
            return true;
    return false;
}

/// MSDFErrorCorrection::protectEdges, rearranged so that each thread only decides about its own pixel
template <int N>
__global__ void protectEdgesKernel(Scene scene, int tileCount) {
    Pixel pixel;
    if (!locatePixel(pixel, scene, 0, tileCount) || scene.stencil[pixel.index]&PROTECTED)
        return;
    const Glyph &g = scene.glyphs[pixel.glyph];
    const float *c = scene.field+N*pixel.index;
    int row = N*g.w;
    double texel = fabs(g.mapScale/g.scale);
    float radius = float(1.001*texel);
    float diagonalRadius = float(1.001*sqrt(texel*texel+texel*texel));
    bool l = pixel.x > 0, r = pixel.x < g.w-1, b = pixel.y > 0, t = pixel.y < g.h-1;
    if (
        (r && isExtremeAtEdge(c, c+N, radius)) ||
        (l && isExtremeAtEdgeReverse(c-N, c, radius)) ||
        (t && isExtremeAtEdge(c, c+row, radius)) ||
        (b && isExtremeAtEdgeReverse(c-row, c, radius)) ||
        (r && t && isExtremeAtEdge(c, c+row+N, diagonalRadius)) ||
        (l && b && isExtremeAtEdgeReverse(c-row-N, c, diagonalRadius)) ||
        (l && t && isExtremeAtEdge(c, c+row-N, diagonalRadius)) ||
        (r && b && isExtremeAtEdgeReverse(c-row+N, c, diagonalRadius))
    )
        scene.stencil[pixel.index] = PROTECTED;
}

/// BaseArtifactClassifier (only answers whether there is an artifact)
struct Classifier {
    double span;
    bool isProtected;

    DEV bool rangeTest(double at, double bt, double xt, float am, float bm, float xm) const {
        if ((am > .5f && bm > .5f && xm <= .5f) || (am < .5f && bm < .5f && xm >= .5f) || (!isProtected && median(am, bm, xm) != xm)) {
            double axSpan = (xt-at)*span, bxSpan = (bt-xt)*span;
            return !(xm >= am-axSpan && xm <= am+axSpan && xm >= bm-bxSpan && xm <= bm+bxSpan);
        }
        return false;
    }
};

#define ARTIFACT_T_EPSILON .01

static DEV bool hasLinearArtifactInner(const Classifier &classifier, float am, float bm, const float *a, const float *b, float dA, float dB) {
    // No solution between 0 and 1 (exclusive) unless the signs differ
    if (!((dA > 0 && dB < 0) || (dA < 0 && dB > 0)))
        return false;
    double t = (double) dA/(dA-dB);
    if (t > ARTIFACT_T_EPSILON && t < 1-ARTIFACT_T_EPSILON) {
        float xm = median(mixf(a[0], b[0], t), mixf(a[1], b[1], t), mixf(a[2], b[2], t));
        return classifier.rangeTest(0, 1, t, am, bm, xm);
    }
    return false;
}

static DEV bool hasLinearArtifact(const Classifier &classifier, float am, const float *a, const float *b) {
    float bm = median(b[0], b[1], b[2]);
    return fabsf(am-.5f) >= fabsf(bm-.5f) && (
        hasLinearArtifactInner(classifier, am, bm, a, b, a[1]-a[0], b[1]-b[0]) ||
        hasLinearArtifactInner(classifier, am, bm, a, b, a[2]-a[1], b[2]-b[1]) ||
        hasLinearArtifactInner(classifier, am, bm, a, b, a[0]-a[2], b[0]-b[2])
    );
}

static DEV float interpolatedMedian(const float *a, const float *l, const float *q, double t) {
    return float(median(t*(t*q[0]+l[0])+a[0], t*(t*q[1]+l[1])+a[1], t*(t*q[2]+l[2])+a[2]));
}

static DEV bool hasDiagonalArtifactInner(const Classifier &classifier, float am, float dm, const float *a, const float *l, const float *q, float dA, float dBC, float dD, int ex0, int ex1) {
    // The equation as a Bezier curve has control points dA, dBC/2, dD - if none of them has the opposite sign, there is no solution between 0 and 1 (exclusive)
    if ((dA >= 0 && dBC >= 0 && dD >= 0) || (dA <= 0 && dBC <= 0 && dD <= 0))
        return false;
    double t[2];
    int solutions = solveQuadratic(t, dD-dBC+dA, dBC-dA-dA, dA);
    for (int i = 0; i < solutions; ++i) {
        if (t[i] > ARTIFACT_T_EPSILON && t[i] < 1-ARTIFACT_T_EPSILON) {
            float xm = interpolatedMedian(a, l, q, t[i]);
            if (classifier.rangeTest(0, 1, t[i], am, dm, xm))
                return true;
            for (int j = 0; j < 2; ++j) {
                int ex = j ? ex1 : ex0;
                double tEx = -.5*l[ex]/q[ex];
                if (tEx > 0 && tEx < 1) {
                    float em = interpolatedMedian(a, l, q, tEx);
                    if (tEx > t[i] ? classifier.rangeTest(0, tEx, t[i], am, em, xm) : classifier.rangeTest(tEx, 1, t[i], em, dm, xm))
                        return true;
                }
            }
        }
    }
    return false;
}

static DEV bool hasDiagonalArtifact(const Classifier &classifier, float am, const float *a, const float *b, const float *c, const float *d) {
    float dm = median(d[0], d[1], d[2]);
    if (!(fabsf(am-.5f) >= fabsf(dm-.5f)))
        return false;
    float l[3], q[3];
    for (int i = 0; i < 3; ++i) {
        float abc = a[i]-b[i]-c[i];
        l[i] = -a[i]-abc;
        q[i] = d[i]+abc;
    }
    return (
        hasDiagonalArtifactInner(classifier, am, dm, a, l, q, a[1]-a[0], b[1]-b[0]+c[1]-c[0], d[1]-d[0], 0, 1) ||
        hasDiagonalArtifactInner(classifier, am, dm, a, l, q, a[2]-a[1], b[2]-b[1]+c[2]-c[1], d[2]-d[1], 1, 2) ||
        hasDiagonalArtifactInner(classifier, am, dm, a, l, q, a[0]-a[2], b[0]-b[2]+c[0]-c[2], d[0]-d[2], 2, 0)
    );
}

/// MSDFErrorCorrection::findErrors
static DEV bool isArtifact(const float *c, int N, const Glyph &g, int x, int y, bool isProtected, double minDeviationRatio) {
    double texel = fabs(g.mapScale/g.scale);
    Classifier straight = { minDeviationRatio*texel, isProtected };
    Classifier diagonal = { minDeviationRatio*sqrt(texel*texel+texel*texel), isProtected };
    float cm = median(c[0], c[1], c[2]);
    int row = N*g.w;
    const float *l = c-N, *r = c+N, *b = c-row, *t = c+row;
    bool hasL = x > 0, hasR = x < g.w-1, hasB = y > 0, hasT = y < g.h-1;
    return (
        (hasL && hasLinearArtifact(straight, cm, c, l)) ||
        (hasB && hasLinearArtifact(straight, cm, c, b)) ||
        (hasR && hasLinearArtifact(straight, cm, c, r)) ||
        (hasT && hasLinearArtifact(straight, cm, c, t)) ||
        (hasL && hasB && hasDiagonalArtifact(diagonal, cm, c, l, b, b-N)) ||
        (hasR && hasB && hasDiagonalArtifact(diagonal, cm, c, r, b, b+N)) ||
        (hasL && hasT && hasDiagonalArtifact(diagonal, cm, c, l, t, t-N)) ||
        (hasR && hasT && hasDiagonalArtifact(diagonal, cm, c, r, t, t+N))
    );
}

static DEV void storePixel(unsigned char &dst, float x) {
    dst = (unsigned char) ~int(255.5f-255.f*(x >= 0.f && x <= 1.f ? x : float(x > 0.f)));
}

static DEV void storePixel(float &dst, float x) {
    dst = x;
}

/// Finds and corrects artifacts and writes the finished pixels into the atlas
template <typename T, int N>
__global__ void outputKernel(Scene scene, int tileCount, T *atlas, int atlasWidth, bool errorCorrection, double minDeviationRatio) {
    Pixel pixel;
    if (!locatePixel(pixel, scene, 0, tileCount))
        return;
    const Glyph &g = scene.glyphs[pixel.glyph];
    const float *c = scene.field+N*pixel.index;
    float v[4];
    for (int i = 0; i < N; ++i)
        v[i] = c[i];
    if (errorCorrection && isArtifact(c, N, g, pixel.x, pixel.y, scene.stencil[pixel.index]&PROTECTED, minDeviationRatio))
        v[0] = v[1] = v[2] = median(v[0], v[1], v[2]);
    T *dst = atlas+N*((size_t) atlasWidth*(g.atlasY+pixel.y)+g.atlasX+pixel.x);
    for (int i = 0; i < N; ++i)
        storePixel(dst[i], v[i]);
}

// HOST CODE

typedef std::chrono::steady_clock Clock;

static double msSince(Clock::time_point &start) {
    Clock::time_point now = Clock::now();
    double ms = std::chrono::duration<double, std::milli>(now-start).count();
    start = now;
    return ms;
}

static bool failed(cudaError_t error, const char *what) {
    if (error != cudaSuccess)
        fprintf(stderr, "GPU error (%s): %s\n", what, cudaGetErrorString(error));
    return error != cudaSuccess;
}

#define CHECK(call) do { if (failed(call, #call)) return false; } while (false)

/// Memory on the GPU which frees itself
template <typename T>
class DeviceArray {
    T *data;
    size_t capacity;
public:
    DeviceArray() : data(nullptr), capacity(0) { }
    ~DeviceArray() { cudaFree(data); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
    operator T *() const { return data; }
    bool resize(size_t size) {
        if (size > capacity) {
            cudaFree(data);
            data = nullptr, capacity = 0;
            CHECK(cudaMalloc(&data, size*sizeof(T)));
            capacity = size;
        }
        return true;
    }
    template <typename Array>
    bool upload(const Array &src) {
        if (!resize(src.size()))
            return false;
        CHECK(cudaMemcpy(data, &src[0], src.size()*sizeof(T), cudaMemcpyHostToDevice));
        return true;
    }
};

static int blockCount(int items, int blockSize) {
    return (items+blockSize-1)/blockSize;
}

static Vec2 toVec2(const msdfgen::Vector2 &v) {
    return Vec2 { v.x, v.y };
}

/// Array whose elements are left uninitialized until they are filled in by several threads
template <typename T>
struct HostArray {
    std::unique_ptr<T[]> data;
    size_t length = 0;
    void allocate(size_t n) { data.reset(new T[n]), length = n; }
    size_t size() const { return length; }
    T &operator[](size_t i) { return data[i]; }
    const T &operator[](size_t i) const { return data[i]; }
};

/// The glyphs of one batch in the form of plain arrays
struct FlatGlyphs {
    std::vector<Glyph> glyphs;
    HostArray<Contour> contours;
    HostArray<Edge> edges;
    HostArray<EdgeBounds> bounds;
    HostArray<int> edgeGlyphs;
    int pixels = 0, tiles = 0;

    /// Reserves space for the glyph, which is filled in by finish
    void add(const GlyphGeometry &glyph) {
        Glyph g = { };
        glyph.getBoxRect(g.atlasX, g.atlasY, g.w, g.h);
        g.pixelStart = pixels;
        g.tileStart = tiles;
        g.contourStart = contourCount;
        contourCount += (int) glyph.getShape().contours.size();
        g.contourEnd = contourCount;
        pixels += g.w*g.h;
        tiles += ((g.w+TILE_W-1)/TILE_W)*((g.h+TILE_H-1)/TILE_H);
        glyphs.push_back(g);
        sources.push_back(&glyph);
        edgeStarts.push_back(edgeCount);
        edgeCount += glyph.getShape().edgeCount();
    }

    /// Fills in the data of all added glyphs
    void finish(int threadCount) {
        contours.allocate(contourCount);
        edges.allocate(edgeCount);
        bounds.allocate(edgeCount);
        edgeGlyphs.allocate(edgeCount);
        const int chunkSize = 32;
        Workload([this](int chunk, int) -> bool {
            for (int i = chunkSize*chunk; i < std::min(chunkSize*(chunk+1), (int) glyphs.size()); ++i)
                fill(i);
            return true;
        }, blockCount((int) glyphs.size(), chunkSize)).finish(threadCount);
    }

private:
    std::vector<const GlyphGeometry *> sources;
    std::vector<int> edgeStarts;
    int contourCount = 0, edgeCount = 0;

    void fill(int index) {
        const GlyphGeometry &glyph = *sources[index];
        const msdfgen::Shape &shape = glyph.getShape();
        Glyph &g = glyphs[index];
        g.scale = glyph.getBoxScale();
        g.translate = toVec2(glyph.getBoxTranslate());
        msdfgen::Range range = glyph.getBoxRange();
        g.mapScale = 1/(range.upper-range.lower);
        g.mapTranslate = -range.lower;
        g.zeroValue = range.lower != range.upper ? float(range.lower/(range.lower-range.upper)) : .5f;
        int contourIndex = g.contourStart, edgeStart = edgeStarts[index], edgeEnd = edgeStart;
        for (const msdfgen::Contour &contour : shape.contours) {
            int n = (int) contour.edges.size();
            contours[contourIndex++] = Contour { edgeEnd, edgeEnd+n, contour.winding() };
            // The CPU version starts with the last edge. The order matters if two edges are equally distant.
            for (int i = 0; i < n; ++i)
                fillEdge(edgeEnd++, contour.edges[(i+n-2+n)%n], contour.edges[(i+n-1)%n], contour.edges[i]);
        }
        // Everything is computed from coordinates no larger than this, each with a relative error of around 1e-7
        double maxCoord = std::max(
            std::max(fabs(g.translate.x), fabs(g.w/g.scale-g.translate.x)),
            std::max(fabs(g.translate.y), fabs(g.h/g.scale-g.translate.y))
        );
        for (int i = edgeStart; i < edgeEnd; ++i) {
            edgeGlyphs[i] = index;
            for (int j = 0; j <= edges[i].type; ++j)
                maxCoord = std::max(maxCoord, std::max(fabs(edges[i].p[j].x), fabs(edges[i].p[j].y)));
        }
        g.tolerance = float(4e-6*maxCoord);
    }

    void fillEdge(int index, const msdfgen::EdgeSegment *prev, const msdfgen::EdgeSegment *edge, const msdfgen::EdgeSegment *next) {
        Edge e = { };
        e.type = edge->type();
        e.color = edge->color;
        e.yMin = DBL_MAX, e.yMax = -DBL_MAX;
        for (int i = 0; i <= e.type; ++i) {
            e.p[i] = toVec2(edge->controlPoints()[i]);
            e.yMin = std::min(e.yMin, e.p[i].y);
            e.yMax = std::max(e.yMax, e.p[i].y);
        }
        msdfgen::Vector2 aDir = edge->direction(0), bDir = edge->direction(1);
        e.aDir = toVec2(aDir.normalize());
        e.bDir = toVec2(bDir.normalize());
        e.aBisector = toVec2((prev->direction(1).normalize(true)+aDir.normalize(true)).normalize(true));
        e.bBisector = toVec2((bDir.normalize(true)+next->direction(0).normalize(true)).normalize(true));
        int commonColor = prev->color&edge->color;
        e.flags = (!aDir ? EDGE_NO_A_DIR : 0)|(!bDir ? EDGE_NO_B_DIR : 0)|(!(commonColor&(commonColor-1)) ? EDGE_STARTS_WITH_CORNER : 0);
        edges[index] = e;

        EdgeBounds b = { };
        b.ax = float(e.p[0].x), b.ay = float(e.p[0].y);
        b.bx = float(e.p[e.type].x), b.by = float(e.p[e.type].y);
        b.type = e.type;
        if (e.type > 1) {
            // Control points as a cubic curve
            msdfgen::Point2 q[4] = { edge->controlPoints()[0], edge->controlPoints()[1], edge->controlPoints()[2], edge->controlPoints()[e.type] };
            if (e.type == 2) {
                q[2] = (2*q[1]+q[3])/3;
                q[1] = (q[0]+2*q[1])/3;
            }
            b.deviation = float(maxDeviation(q, 0, 1));
            for (int i = 0; i < 4; ++i) {
                b.partDeviation = std::max(b.partDeviation, float(maxDeviation(q, .25*i, .25*(i+1))));
                if (i) {
                    msdfgen::Point2 point = blossom(q, .25*i, .25*i, .25*i);
                    b.x[i-1] = float(point.x), b.y[i-1] = float(point.y);
                }
            }
        }
        b.aDirX = float(e.aDir.x), b.aDirY = float(e.aDir.y);
        b.bDirX = float(e.bDir.x), b.bDirY = float(e.bDir.y);
        b.aBisectorX = float(e.aBisector.x), b.aBisectorY = float(e.aBisector.y);
        b.bBisectorX = float(e.bBisector.x), b.bBisectorY = float(e.bBisector.y);
        b.color = e.color;
        b.yMin = float(e.yMin), b.yMax = float(e.yMax);
        b.xMin = float(e.p[0].x);
        for (int i = 1; i <= e.type; ++i)
            b.xMin = std::min(b.xMin, float(e.p[i].x));
        bounds[index] = b;
    }

    /// Polar form of a cubic curve: blossom(t, t, t) is the point at t, blossom(s, s, t) and blossom(s, t, t) are the inner control points of the part between s and t.
    static msdfgen::Point2 blossom(const msdfgen::Point2 q[4], double s, double t, double u) {
        msdfgen::Point2 a = (1-s)*q[0]+s*q[1], b = (1-s)*q[1]+s*q[2], c = (1-s)*q[2]+s*q[3];
        a = (1-t)*a+t*b, b = (1-t)*b+t*c;
        return (1-u)*a+u*b;
    }

    /// Upper bound of the distance between the part of a cubic curve between s and t and its chord: The weights of the inner control points add up to at most 3/4.
    static double maxDeviation(const msdfgen::Point2 q[4], double s, double t) {
        msdfgen::LinearSegment chord(blossom(q, s, s, s), blossom(q, t, t, t));
        return .75*std::max(distanceToChord(chord, blossom(q, s, s, t)), distanceToChord(chord, blossom(q, s, t, t)));
    }

    static double distanceToChord(const msdfgen::LinearSegment &chord, msdfgen::Point2 point) {
        if (chord.p[0] == chord.p[1])
            return (point-chord.p[0]).length();
        double param;
        return fabs(chord.signedDistance(point, param).distance);
    }
};

template <typename T, int N>
class Generator {
    DeviceArray<Glyph> glyphs;
    DeviceArray<Contour> contours;
    DeviceArray<Edge> edges;
    DeviceArray<EdgeBounds> bounds;
    DeviceArray<int> edgeGlyphs;
    DeviceArray<float> field;
    DeviceArray<signed char> match;
    DeviceArray<unsigned char> stencil;
    DeviceArray<int> ambiguous;

public:
    bool process(T *atlas, int atlasWidth, const FlatGlyphs &flat, const msdfgen::ErrorCorrectionConfig &ec, GPUGeneratorTimes &times) {
        Clock::time_point clock = Clock::now();
        if (!(glyphs.upload(flat.glyphs) && contours.upload(flat.contours) && edges.upload(flat.edges) && bounds.upload(flat.bounds) && edgeGlyphs.upload(flat.edgeGlyphs)))
            return false;
        if (!(field.resize((size_t) N*flat.pixels) && match.resize(flat.pixels) && stencil.resize(flat.pixels) && ambiguous.resize(1)))
            return false;
        times.upload += msSince(clock);

        Scene scene = { glyphs, contours, edges, bounds, (int) flat.glyphs.size(), field, match, stencil, ambiguous };
        CHECK(cudaMemset(ambiguous, 0, sizeof(int)));
        CHECK(cudaMemset(stencil, ec.mode == msdfgen::ErrorCorrectionConfig::EDGE_ONLY ? PROTECTED : 0, flat.pixels));

        // Distances, split into short launches
        for (size_t first = 0; first < flat.glyphs.size();) {
            double work = 0;
            size_t last = first;
            do {
                const Glyph &g = flat.glyphs[last++];
                work += double(g.w)*g.h*(flat.contours[g.contourEnd-1].edgeEnd-flat.contours[g.contourStart].edgeStart);
            } while (last < flat.glyphs.size() && work < MAX_LAUNCH_WORK);
            int firstTile = flat.glyphs[first].tileStart;
            int tileCount = (last < flat.glyphs.size() ? flat.glyphs[last].tileStart : flat.tiles)-firstTile;
            Clock::time_point launchClock = Clock::now();
            distanceKernel<N><<<blockCount(tileCount, TILES_PER_BLOCK), BLOCK_SIZE>>>(scene, firstTile, tileCount);
            CHECK(cudaDeviceSynchronize());
            times.longestLaunch = std::max(times.longestLaunch, msSince(launchClock));
            ++times.launches;
            first = last;
        }

        int blocks = blockCount(flat.tiles, TILES_PER_BLOCK);
        int anyAmbiguous = 0;
        CHECK(cudaMemcpy(&anyAmbiguous, ambiguous, sizeof(int), cudaMemcpyDeviceToHost));
        if (anyAmbiguous)
            ambiguousSignKernel<N><<<blocks, BLOCK_SIZE>>>(scene, flat.tiles);
        if (ec.mode == msdfgen::ErrorCorrectionConfig::EDGE_PRIORITY) {
            protectCornersKernel<<<blockCount((int) flat.edges.size(), 64), 64>>>(scene, edgeGlyphs, (int) flat.edges.size());
            protectEdgesKernel<N><<<blocks, BLOCK_SIZE>>>(scene, flat.tiles);
        }
        outputKernel<T, N><<<blocks, BLOCK_SIZE>>>(scene, flat.tiles, atlas, atlasWidth, ec.mode != msdfgen::ErrorCorrectionConfig::DISABLED, ec.minDeviationRatio);
        CHECK(cudaDeviceSynchronize());
        times.kernels += msSince(clock);
        return true;
    }
};

}

bool initializeGPU() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return false;
    // Allocating memory makes sure that the context exists
    void *memory = nullptr;
    if (gpu::failed(cudaMalloc(&memory, 4), "initialization"))
        return false;
    cudaFree(memory);
    return true;
}

bool gpuGeneratorSupports(const GeneratorAttributes &attributes) {
    return attributes.config.overlapSupport && attributes.scanlinePass;
}

/// Collects glyphs, starting with the one with index next, until the batch is full
template <typename T, int N>
static void nextBatch(gpu::FlatGlyphs &flat, int &next, const msdfgen::BitmapSection<T, N> &output, const GlyphGeometry *glyphs, int count, int threadCount, std::vector<int> &skipped) {
    flat = gpu::FlatGlyphs();
    for (; next < count && flat.pixels < MAX_BATCH_PIXELS; ++next) {
        const GlyphGeometry &glyph = glyphs[next];
        if (glyph.isWhitespace())
            continue;
        int l, b, w, h;
        glyph.getBoxRect(l, b, w, h);
        const msdfgen::Shape &shape = glyph.getShape();
        if (
            !shape.edgeCount() || shape.contours.size() > MAX_CONTOURS || shape.edgeCount() > MAX_EDGES || shape.getYAxisOrientation() != output.yOrientation ||
            l < 0 || b < 0 || l+w > output.width || b+h > output.height
        )
            skipped.push_back(next);
        else if (w > 0 && h > 0)
            flat.add(glyph);
    }
    flat.finish(threadCount);
}

template <typename T, int N>
bool generateOnGPU(const msdfgen::BitmapSection<T, N> &output, const GlyphGeometry *glyphs, int count, const GeneratorAttributes &attributes, int threadCount, std::vector<int> &skipped, GPUGeneratorTimes *timesOutput) {
    using namespace gpu;
    GPUGeneratorTimes times = { };
    Clock::time_point start = Clock::now(), clock = start;
    // Prepare the first batch while the GPU starts up
    std::future<bool> initialization = std::async(std::launch::async, initializeGPU);
    int next = 0;
    FlatGlyphs flat;
    nextBatch(flat, next, output, glyphs, count, threadCount, skipped);
    times.flatten = msSince(clock);
    if (!initialization.get()) {
        fputs("No usable GPU found.\n", stderr);
        return false;
    }
    times.startup = msSince(clock);

    size_t atlasSize = (size_t) N*output.width*output.height;
    DeviceArray<T> atlas;
    if (!atlas.resize(atlasSize))
        return false;
    CHECK(cudaMemset(atlas, 0, atlasSize*sizeof(T)));
    Generator<T, N> generator;
    times.upload = msSince(clock);

    while (!flat.glyphs.empty()) {
        if (!generator.process(atlas, output.width, flat, attributes.config.errorCorrection, times))
            return false;
        clock = Clock::now();
        nextBatch(flat, next, output, glyphs, count, threadCount, skipped);
        times.flatten += msSince(clock);
    }

    // The atlas must be stored without gaps (as in BitmapAtlasStorage)
    CHECK(cudaMemcpy(output.pixels, atlas, atlasSize*sizeof(T), cudaMemcpyDeviceToHost));
    times.download = msSince(clock);
    times.total = msSince(start);
    if (timesOutput)
        *timesOutput = times;
    return true;
}

template bool generateOnGPU(const msdfgen::BitmapSection<byte, 3> &, const GlyphGeometry *, int, const GeneratorAttributes &, int, std::vector<int> &, GPUGeneratorTimes *);
template bool generateOnGPU(const msdfgen::BitmapSection<byte, 4> &, const GlyphGeometry *, int, const GeneratorAttributes &, int, std::vector<int> &, GPUGeneratorTimes *);
template bool generateOnGPU(const msdfgen::BitmapSection<float, 3> &, const GlyphGeometry *, int, const GeneratorAttributes &, int, std::vector<int> &, GPUGeneratorTimes *);
template bool generateOnGPU(const msdfgen::BitmapSection<float, 4> &, const GlyphGeometry *, int, const GeneratorAttributes &, int, std::vector<int> &, GPUGeneratorTimes *);

}
