// 用 Stonefish 自己的渲染器（OpenGL 4.3）把一段记录好的轨迹画出来，无窗口运行（SDL offscreen + EGL）。
// 不推进物理：每帧把机器人设成记录的状态（与 sfenv 相同的 set_body），相机跟着航行器，读出像素写到输出（原始 RGB）。
//
//   SDL_VIDEODRIVER=offscreen sf_render <场景.scn> <数据目录/> <帧.bin> <输出.rgb|-> <宽> <高>
//
// 帧.bin：float64，每帧 30 个数 = sfenv 的 body 状态 27 个
//   [位置 3, 四元数 wxyz 4, 世界系线速度 3, 角速度 3, 关节角 7, 关节速度 7]
//   + 相机 3 个 [方位角 rad（从北向东，相机在航行器的这个方向上）, 仰角 rad（向上为正）, 距离 m]。
// 输出：每帧 宽×高×3 字节，自下而上的行（OpenGL 习惯，ffmpeg 里用 vflip）。
#include <core/GraphicalSimulationApp.h>
#include <graphics/OpenGLPipeline.h>
#include <graphics/OpenGLTrackball.h>

#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/quaternion.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

#include "../../sfenv/src/sf_sim.hpp"

namespace {

constexpr int kState = 27;
constexpr int kCam = 3;
constexpr int kRow = kState + kCam;

class RenderApp : public sf::GraphicalSimulationApp {
 public:
  RenderApp(std::string data, sf::RenderSettings rs, sf::HelperSettings hs, sfsim::Manager* m,
            std::vector<double> frames, std::FILE* out)
      : sf::GraphicalSimulationApp("sf_render", data, rs, hs, m), frames_(std::move(frames)), out_(out),
        w_(rs.windowW), h_(rs.windowH) {
    n_ = int(frames_.size() / kRow);
    buf_.resize(size_t(w_) * h_ * 3);
  }

 protected:
  void LoopInternal() override {
    if (!ready_) Setup();
    if (k_ >= n_) {
      Quit();
      return;
    }
    const double* row = &frames_[size_t(k_) * kRow];
    sim_.set_body(row);
    AimCamera(row[kState], row[kState + 1], row[kState + 2]);

    sf::OpenGLPipeline* gl = getGLPipeline();
    SDL_LockMutex(gl->getDrawingQueueMutex());
    getSimulationManager()->UpdateDrawingQueue();
    SDL_UnlockMutex(gl->getDrawingQueueMutex());
    gl->Render(getSimulationManager());
    gl->DrawDisplay();
    glFinish();
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(0, 0, w_, h_, GL_RGB, GL_UNSIGNED_BYTE, buf_.data());
    std::fwrite(buf_.data(), 1, buf_.size(), out_);
    if (++k_ % 100 == 0) std::fprintf(stderr, "[sf_render] %d/%d\n", k_, n_);
  }

 private:
  void Setup() {
    sim_.sm = static_cast<sfsim::Manager*>(getSimulationManager());
    sim_.bind();
    tb_ = getSimulationManager()->getTrackball();
    tb_->GlueToMoving(sim_.dyn->getLink(0).solid);
    ready_ = true;
  }

  // 相机在航行器的 (方位角, 仰角) 方向、距离 r 处，看向航行器。NED：z 向下，所以"上"是 (0,0,-1)。
  void AimCamera(double az, double el, double r) {
    const glm::vec3 up(0.f, 0.f, -1.f);
    const glm::vec3 e(float(std::cos(el) * std::cos(az)), float(std::cos(el) * std::sin(az)), float(-std::sin(el)));
    const glm::vec3 d = -glm::normalize(e);                       // 视线方向
    const glm::vec3 u = glm::normalize(up - glm::dot(up, d) * d);  // 与视线正交的"上"
    const glm::vec3 x = glm::cross(-d, u);
    // 轨迹球内部：视线 = inverse(rotation)·(0,-1,0)，上 = inverse(rotation)·(0,0,1)。
    // 所以 rotation 把 (x, -d, u) 映射到 (e_x, e_y, e_z)，即矩阵的行是 x、-d、u。
    const glm::mat3 m_t(x, -d, u);  // glm 按列构造，这是所需矩阵的转置
    const glm::quat q = glm::quat_cast(glm::transpose(m_t));
    // Rotate(rot) 设 rotation = rotation(up, +z) * rot
    const glm::quat r0 = glm::rotation(up, glm::vec3(0.f, 0.f, 1.f));
    tb_->Rotate(glm::inverse(r0) * q);
    // MouseScroll(s)：radius += s * radius / 15。先记下当前半径，再一次调到目标值。
    if (radius_ < 0.f) radius_ = 5.f;  // SimulationManager 建轨迹球时的初始半径
    const float s = 15.f * (float(r) / radius_ - 1.f);
    tb_->MouseScroll(s);
    radius_ = float(r);
  }

  std::vector<double> frames_;
  std::FILE* out_;
  int w_, h_, n_ = 0, k_ = 0;
  bool ready_ = false;
  float radius_ = -1.f;
  std::vector<unsigned char> buf_;
  sfsim::Sim sim_;
  sf::OpenGLTrackball* tb_ = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: sf_render <scn> <data_dir/> <frames.bin> <out.rgb|-> <width> <height>\n");
    return 2;
  }
  std::ifstream f(argv[3], std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "cannot read %s\n", argv[3]);
    return 1;
  }
  const std::streamsize bytes = f.tellg();
  f.seekg(0);
  std::vector<double> frames(size_t(bytes) / sizeof(double));
  f.read(reinterpret_cast<char*>(frames.data()), bytes);
  if (frames.size() % kRow != 0) {
    std::fprintf(stderr, "frames.bin size is not a multiple of %d doubles\n", kRow);
    return 1;
  }
  std::FILE* out = std::string(argv[4]) == "-" ? stdout : std::fopen(argv[4], "wb");

  sf::RenderSettings rs;
  rs.windowW = std::atoi(argv[5]);
  rs.windowH = std::atoi(argv[6]);
  rs.shadows = sf::RenderQuality::HIGH;
  rs.ao = sf::RenderQuality::HIGH;
  rs.atmosphere = sf::RenderQuality::HIGH;
  rs.ocean = sf::RenderQuality::HIGH;
  rs.aa = sf::RenderQuality::HIGH;
  rs.ssr = sf::RenderQuality::HIGH;
  sf::HelperSettings hs;

  auto* manager = new sfsim::Manager(100.0, argv[1]);
  RenderApp app(argv[2], rs, hs, manager, std::move(frames), out);
  app.Run(false, false);  // 不启动仿真、不起仿真线程：只渲染
  if (out != stdout) std::fclose(out);
  return 0;
}
