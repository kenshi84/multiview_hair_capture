// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#pragma once

#include <cstdint>
#include <vector>

#include "common/camera_array.h"
#include "common/config.h"
#include "mvs/patchmatch_mvs.h"

namespace strand_surfels {

bool ExportInputs(const std::vector<ViewMvsResult>& views, const CameraArray& cameras,
                  const Config& config,
                  const std::vector<std::vector<uint8_t>>& consistency,
                  size_t num_fused_points);

}  // namespace strand_surfels
