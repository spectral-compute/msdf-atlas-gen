
#pragma once

#include <vector>
#include "../GlyphGeometry.h"
#include "../AtlasGenerator.h"

namespace msdf_atlas {

/// Time spent in the individual stages of generateOnGPU in milliseconds
struct GPUGeneratorTimes {
    double startup, flatten, upload, kernels, download, total;
    int launches;
    double longestLaunch;
};

/// Creates the GPU context (otherwise done by the first generateOnGPU call). Returns false if there is no usable GPU.
bool initializeGPU();

/// Returns true if the GPU generator implements the given settings.
bool gpuGeneratorSupports(const GeneratorAttributes &attributes);

/**
 * GPU equivalent of msdfGenerator (N = 3) and mtsdfGenerator (N = 4) for a whole set of glyphs, which writes
 * the results directly into the atlas (output). Glyphs that the GPU version cannot process are left out
 * and their indices are added to skipped. threadCount is the number of CPU threads used to prepare the data. Returns false if a GPU error occurred.
 */
template <typename T, int N>
bool generateOnGPU(const msdfgen::BitmapSection<T, N> &output, const GlyphGeometry *glyphs, int count, const GeneratorAttributes &attributes, int threadCount, std::vector<int> &skipped, GPUGeneratorTimes *times = nullptr);

}
