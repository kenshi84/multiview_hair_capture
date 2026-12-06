// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include "mvs/strand_surfels_export.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>

#include "common/logger.h"
#include "mvs/image_loader.h"

namespace strand_surfels {
namespace {

constexpr float kMillimetersToMeters = 0.001f;
constexpr float kPi = 3.14159265358979323846f;

class ExportDirectory {
 public:
  explicit ExportDirectory(const std::filesystem::path& destination)
      : destination_(destination) {
    std::filesystem::create_directories(destination_);
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    for (unsigned int suffix = 0;; ++suffix) {
      staging_ = destination_ / (".export-" + std::to_string(stamp) + "-" +
                                 std::to_string(suffix));
      if (std::filesystem::create_directory(staging_))
        break;
    }
  }

  ~ExportDirectory() {
    std::error_code error;
    std::filesystem::remove_all(staging_, error);
  }

  std::filesystem::path File(const std::string& name) const {
    return staging_ / name;
  }

  void Publish() const {
    for (const auto& file : std::filesystem::directory_iterator(staging_))
      std::filesystem::rename(file.path(), destination_ / file.path().filename());
  }

 private:
  std::filesystem::path destination_;
  std::filesystem::path staging_;
};

class NpyWriter {
 public:
  NpyWriter(const std::filesystem::path& path, std::initializer_list<size_t> shape)
      : path_(path), stream_(path, std::ios::binary) {
    if (!stream_)
      throw std::runtime_error("Cannot open " + path_.string());

    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const uint16_t one = 1;
    const bool little_endian = *reinterpret_cast<const unsigned char*>(&one) == 1;
    std::string header = "{'descr': '";
    header += little_endian ? "<f4" : ">f4";
    header += "', 'fortran_order': False, 'shape': (";
    for (size_t size : shape)
      header += std::to_string(size) + ", ";
    header += "), }";

    // NPY 1.0: magic and version, two-byte little-endian header size, then
    // a newline-terminated header padded to align the data to 64 bytes.
    header.append(63 - (10 + header.size()) % 64, ' ');
    header += '\n';
    const unsigned char length[] = {static_cast<unsigned char>(header.size() & 255),
                                    static_cast<unsigned char>(header.size() >> 8)};
    stream_.write("\x93NUMPY\x01\x00", 8);
    stream_.write(reinterpret_cast<const char*>(length), sizeof(length));
    stream_.write(header.data(), header.size());
  }

  void Write(const float* data, size_t count) {
    stream_.write(reinterpret_cast<const char*>(data), count * sizeof(float));
  }

  void Close() {
    stream_.close();
    if (!stream_)
      throw std::runtime_error("Cannot write " + path_.string());
  }

 private:
  std::filesystem::path path_;
  std::ofstream stream_;
};

float OrientationConfidence(float variance) {
  if (!std::isfinite(variance) || variance <= 0.0f)
    return 0.0f;
  // Use the MVS inverse-square weighting, bounded to the SMHC confidence scale.
  const float bounded_variance = std::max(variance, 0.1f);
  return 1.0f / (bounded_variance * bounded_variance);
}

void WriteIntMap(const std::filesystem::path& path, const std::vector<float>& map,
                 const ViewMvsResult& view, unsigned int width, unsigned int height,
                 float scale) {
  NpyWriter writer(path, {height, width, 3});
  if (scale == 1.0f) {
    writer.Write(map.data(), map.size());
  } else {
    // Use the same pixel-centre convention as Camera::Downsize. Copy the
    // entire nearest triplet to keep depth and 2D orientation samples distinct.
    std::vector<float> row(static_cast<size_t>(width) * 3);
    for (unsigned int y = 0; y < height; ++y) {
      const auto src_y = std::min(static_cast<unsigned int>((y + 0.5f) * scale),
                                  view.height - 1);
      for (unsigned int x = 0; x < width; ++x) {
        const auto src_x = std::min(static_cast<unsigned int>((x + 0.5f) * scale),
                                    view.width - 1);
        const size_t pixel = static_cast<size_t>(src_y) * view.width + src_x;
        std::copy_n(map.data() + 3 * pixel, 3, row.data() + 3 * x);
      }
      writer.Write(row.data(), row.size());
    }
  }
  writer.Close();
}

}  // namespace

bool ExportInputs(const std::vector<ViewMvsResult>& views, const CameraArray& cameras,
                  const Config& config,
                  const std::vector<std::vector<uint8_t>>& consistency,
                  size_t num_fused_points) {
  try {
    const bool write_maps = !config.smhc_int_dir.empty();
    const bool write_points = !config.smhc_filtered_dir.empty();
    for (size_t i = 0; i < views.size(); ++i) {
      if (views[i].ref_index < 0)
        throw std::runtime_error("MVS result is missing for camera " +
                                 std::to_string(cameras.GetCamId(i)));
    }
    if (views.empty() || (write_points && num_fused_points == 0))
      throw std::runtime_error("No multi-view-consistent points for Strand-Surfels");

    // Stage the files until all writes succeed so a failed export leaves
    // existing arrays intact and never exposes a partially written array.
    std::optional<ExportDirectory> maps_dir;
    std::optional<ExportDirectory> points_dir;
    std::optional<NpyWriter> positions;
    std::optional<NpyWriter> directions;
    if (write_points) {
      points_dir.emplace(config.smhc_filtered_dir);
      positions.emplace(points_dir->File("filtered_positions.npy"),
                        std::initializer_list<size_t>{num_fused_points, 4});
      directions.emplace(points_dir->File("filtered_directions.npy"),
                         std::initializer_list<size_t>{num_fused_points, 4});
    }
    if (write_maps)
      maps_dir.emplace(config.smhc_int_dir);

    for (size_t i = 0; i < views.size(); ++i) {
      const auto& view = views[i];
      const auto cam_id = cameras.GetCamId(i);
      const auto camera = cameras.GetCamera(i).BuildGpuCamera();
      const bool has_lines = !view.line_map.empty();
      if (!write_maps && !has_lines)
        continue;
      const bool sample_gray = write_points && has_lines;
      unsigned int output_width = view.width;
      unsigned int output_height = view.height;
      Image gray;
      if (sample_gray || config.downsample != 1.0f) {
        const auto path = image_loader::FormatPath(config.image_dir, cam_id);
        gray = image_loader::LoadGrayImage(path, 1.0f);
        if (gray.Empty())
          throw std::runtime_error("Cannot load reference image " + path);
        output_width = gray.width;
        output_height = gray.height;
        if (static_cast<unsigned int>(gray.width * config.downsample) != view.width ||
            static_cast<unsigned int>(gray.height * config.downsample) != view.height)
          throw std::runtime_error("Reference image dimensions changed: " + path);
        if (sample_gray && config.downsample != 1.0f)
          gray = image_io::Resize(gray, view.width, view.height);
        if (sample_gray && config.distorted_images)
          image_loader::UndistortImage(gray, camera.K, camera.dist);
      }

      const size_t num_pixels = static_cast<size_t>(view.width) * view.height;
      std::vector<float> map;
      if (write_maps)
        map.resize(num_pixels * 3);
      for (size_t pixel = 0; pixel < num_pixels; ++pixel) {
        if (!has_lines || !consistency[i][pixel]) {
          if (write_maps) {
            const float conf = OrientationConfidence(view.variance[pixel]);
            map[3 * pixel] = -1.0f;
            // The Gabor angle describes the filter normal. Strand-Surfels
            // traces along the tangent, whose undirected angle is modulo pi.
            map[3 * pixel + 1] = conf > 0.0f
                                      ? std::fmod(view.orientation[pixel] + kPi / 2, kPi)
                                      : 0.0f;
            map[3 * pixel + 2] = conf;
          }
          continue;
        }

        const auto& line = view.line_map[pixel];
        const float depth = kMillimetersToMeters *
            (camera.R[6] * line.p.x + camera.R[7] * line.p.y +
             camera.R[8] * line.p.z + camera.t[2]);
        Vec3f tangent(line.v.x, line.v.y, line.v.z);
        const float length = tangent.Magnitude();
        if (!std::isfinite(depth) || depth <= 0.0f ||
            !std::isfinite(length) || length <= 1e-6f)
          throw std::runtime_error("Invalid fused line for camera " +
                                   std::to_string(cam_id));
        tangent = tangent / length;
        // Both outputs store world-space directions. The map implies +z.
        if (tangent.z < 0.0f)
          tangent = -tangent;
        if (write_maps) {
          map[3 * pixel] = depth;
          map[3 * pixel + 1] = tangent.x;
          map[3 * pixel + 2] = tangent.y;
        }
        if (write_points) {
          const float position[] = {line.p.x * kMillimetersToMeters,
                                    line.p.y * kMillimetersToMeters,
                                    line.p.z * kMillimetersToMeters, depth};
          const float direction[] = {tangent.x, tangent.y, tangent.z,
                                     std::clamp(gray.data[pixel], 0.0f, 1.0f)};
          positions->Write(position, 4);
          directions->Write(direction, 4);
        }
      }
      if (write_maps) {
        std::ostringstream name;
        name << "int_map_" << std::setfill('0') << std::setw(6) << cam_id << ".npy";
        WriteIntMap(maps_dir->File(name.str()), map, view, output_width, output_height,
                    config.downsample);
      }
    }
    if (write_points) {
      positions->Close();
      directions->Close();
      points_dir->Publish();
    }
    if (write_maps)
      maps_dir->Publish();
    LOG_INFO("Exported Strand-Surfels inputs for %zu views", views.size());
    return true;
  } catch (const std::exception& e) {
    LOG_ERROR("Strand-Surfels export failed: %s", e.what());
    return false;
  }
}

}  // namespace strand_surfels
