"""用 Stonefish 自己的渲染器重放评估轨迹，生成视频（无窗口，GPU 上的 EGL）。

  python -I tools/render_stonefish.py data/eval/first/it_0010000 --clip 1 --out demo/clip_01_stonefish.mp4
  # 右边拼上 visualize_eval.py 画的俯视轨迹和误差（同一条片段的 vis/clip_XX.mp4）
  python -I tools/render_stonefish.py data/eval/first/it_0010000 --clip 1 --side data/eval/first/it_0010000/vis/clip_01.mp4

做法：tools/sf_render（C++）加载场景，每帧把机器人设成 rollouts.npz 里记录的状态（sfenv 的 set_body，不推进物理），
相机跟着航行器，读出像素送进 ffmpeg。场景用训练场景 rov_alpha5.scn，另外加上太阳、沙地海底和散布的珊瑚、石头当参照物；
这些只影响画面，不影响机器人（不做物理计算）。需要先编译：

  conda activate stonefish
  cmake -S tools/sf_render -B tools/sf_render/build -DCMAKE_PREFIX_PATH="$PWD/third_party/stonefish_install;$CONDA_PREFIX" \
    -DStonefish_DIR=$PWD/third_party/stonefish_install/lib/cmake/Stonefish && cmake --build tools/sf_render/build
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))

from rovmimic.paths import DATA_DIR, SCENARIO_DIR  # noqa: E402

RENDERER = WS / "tools" / "sf_render" / "build" / "sf_render"
NQ = 7

SCENERY_LOOKS = """
  <looks>
    <look name="render_sand" gray="1.0" roughness="0.8" metalness="0.1" texture="SoilBeach0078_1_350.jpg"/>
    <look name="render_coral" gray="1.0" roughness="0.6" texture="coral/coral.png"/>
    <look name="render_stone" gray="1.0" roughness="0.9" texture="stone/stone.png"/>
    <look name="render_grass" gray="1.0" roughness="0.9" texture="grassstone/grass.png"/>
  </looks>
"""


def scenery(seabed_z: float, extent: float, spacing: float, seed: int) -> str:
  """沙地海底 + 网格上带随机抖动的珊瑚、石头、草皮（NED：z 向下；模型的 +z 朝上，所以绕 x 翻转 180°）。"""
  rng = np.random.default_rng(seed)
  out = [f"""
  <static name="RenderSeabed" type="model">
    <physical><mesh filename="flat.obj" scale="1.0"/><origin rpy="0 0 0" xyz="0 0 0"/></physical>
    <material name="Neutral"/><look name="render_sand"/>
    <world_transform rpy="0 0 0" xyz="0 0 {seabed_z}"/>
  </static>"""]
  kinds = [("coral/coral.obj", "render_coral", 2.5), ("stone/stone.obj", "render_stone", 3.0),
           ("grassstone/grass.obj", "render_grass", 1.2)]
  g = np.arange(-extent, extent + 1e-6, spacing)
  i = 0
  for x in g:
    for y in g:
      mesh, look, sc = kinds[int(rng.integers(len(kinds)))]
      px, py = x + rng.uniform(-0.4, 0.4) * spacing, y + rng.uniform(-0.4, 0.4) * spacing
      yaw = rng.uniform(-np.pi, np.pi)
      s = sc * rng.uniform(0.7, 1.3)
      out.append(f"""
  <static name="RenderProp{i}" type="model">
    <physical><mesh filename="{mesh}" scale="{s:.3f}"/><origin rpy="0 0 0" xyz="0 0 0"/></physical>
    <material name="Neutral"/><look name="{look}"/>
    <world_transform rpy="3.14159 0 {yaw:.3f}" xyz="{px:.2f} {py:.2f} {seabed_z - 0.2:.2f}"/>
  </static>""")
      i += 1
  return "".join(out)


def render_scn(base: Path, out: Path, seabed_z: float, extent: float, spacing: float, seed: int) -> Path:
  text = base.read_text()
  if "<atmosphere>" not in text:
    text = text.replace("</environment>",
                        "  <atmosphere>\n      <sun azimuth=\"30.0\" elevation=\"60.0\"/>\n    </atmosphere>\n  </environment>", 1)
  text = text.replace("</looks>", "</looks>" + SCENERY_LOOKS, 1)
  text = text.replace("</scenario>", scenery(seabed_z, extent, spacing, seed) + "\n</scenario>")
  out.write_text(text)
  return out


def quat_yaw(q: np.ndarray) -> np.ndarray:
  w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
  return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def frames_for_clip(R: dict, i: int, fps: int, seconds: float, az_offset: float, elev: float, radius: float,
                    tau: float, start: float = 0.0) -> tuple[np.ndarray, float]:
  dt = float(R["dt"])
  n = int(R["length"][i])
  if seconds > 0:
    n = min(n, int(seconds / dt))
  stride = max(1, int(round(1 / (fps * dt))))
  st = R["state"][i, :n].astype(np.float64)  # full_state：pos 3, quat 4, q 7, v 3, w 3, vj 7
  body = np.concatenate([st[:, 0:3], st[:, 3:7], st[:, 14:17], st[:, 17:20], st[:, 7:14], st[:, 20:27]], 1)
  # 相机方位跟着航行器偏航走，但做一阶低通，免得画面跟着抖
  yaw = np.unwrap(quat_yaw(st[:, 3:7]))
  a = dt / (tau + dt)
  sm = np.empty_like(yaw)
  sm[0] = yaw[0]
  for k in range(1, n):
    sm[k] = sm[k - 1] + a * (yaw[k] - sm[k - 1])
  cam = np.stack([sm + np.deg2rad(az_offset), np.full(n, np.deg2rad(elev)), np.full(n, radius)], 1)
  rows = np.concatenate([body, cam], 1)[int(start / dt)::stride]
  return np.ascontiguousarray(rows), dt * stride


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("eval_dir")
  ap.add_argument("--clip", type=int, default=0, help="rollouts.npz 里保存的第几条片段")
  ap.add_argument("--out", help="输出 mp4（默认 <eval_dir>/vis/clip_XX_stonefish.mp4）")
  ap.add_argument("--side", help="拼在右边的视频（visualize_eval.py 的 clip_XX.mp4），只取它的右半（俯视轨迹）")
  ap.add_argument("--fps", type=int, default=25)
  ap.add_argument("--seconds", type=float, default=0.0, help="渲染到第几秒为止（0 = 全程）")
  ap.add_argument("--start", type=float, default=0.0, help="从第几秒开始（调视角时只渲染一小段）")
  ap.add_argument("--gpu", default=os.environ.get("SDL_HINT_EGL_DEVICE", ""), help="EGL 设备编号（不设则由驱动选）")
  ap.add_argument("--size", default="1280x720")
  ap.add_argument("--az", type=float, default=150.0, help="相机相对航行器艏向的方位角（度，180 = 正后方）")
  ap.add_argument("--elev", type=float, default=25.0, help="相机仰角（度）")
  ap.add_argument("--radius", type=float, default=2.2, help="相机到航行器的距离（m）")
  ap.add_argument("--tau", type=float, default=1.5, help="相机方位跟随偏航的时间常数（s）")
  ap.add_argument("--seabed", type=float, default=5.0, help="海底深度（m，NED z）")
  ap.add_argument("--scn", default=str(SCENARIO_DIR / "rov_alpha5.scn"))
  ap.add_argument("--crf", type=int, default=24)
  args = ap.parse_args()

  if not RENDERER.exists():
    sys.exit(f"没有找到 {RENDERER}，先按本文件开头的说明编译 tools/sf_render")
  ed = Path(args.eval_dir)
  R = dict(np.load(ed / "rollouts.npz", allow_pickle=False))
  name = str(R["name"][args.clip])
  rows, fdt = frames_for_clip(R, args.clip, args.fps, args.seconds, args.az, args.elev, args.radius, args.tau,
                               args.start)
  fps = round(1 / fdt)
  w, h = (int(v) for v in args.size.split("x"))
  out = Path(args.out) if args.out else ed / "vis" / f"clip_{args.clip:02d}_stonefish.mp4"
  out.parent.mkdir(parents=True, exist_ok=True)

  with tempfile.TemporaryDirectory(prefix="sf_render_") as td:
    td = Path(td)
    # 场景放在训练场景同一目录（里面的相对路径都相对数据目录，不受影响）
    scn = render_scn(Path(args.scn), td / "render.scn", args.seabed, 30.0, 5.0, seed=0)
    fr = td / "frames.bin"
    rows.astype(np.float64).tofile(fr)
    fifo = td / "video.rgb"
    os.mkfifo(fifo)
    raw = out.with_suffix(".sf.mp4") if args.side else out
    ff = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
         "-i", str(fifo), "-vf", "vflip", "-c:v", "libx264", "-crf", str(args.crf), "-preset", "medium",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(raw)])
    env = dict(os.environ, SDL_VIDEODRIVER="offscreen")
    if args.gpu != "":
      env["SDL_HINT_EGL_DEVICE"] = str(args.gpu)
    log = td / "sf_render.log"
    with open(log, "w") as lf:
      sf = subprocess.Popen([str(RENDERER), str(scn), DATA_DIR, str(fr), str(fifo), str(w), str(h)],
                            stdout=lf, stderr=subprocess.STDOUT, env=env)
      sf.wait()
    ff.wait()
    if sf.returncode != 0 or ff.returncode != 0:
      print(log.read_text()[-3000:])
      sys.exit(f"渲染失败：sf_render {sf.returncode}，ffmpeg {ff.returncode}")

  if args.side:
    # 右边：visualize_eval 视频的右半（俯视轨迹），按帧率对齐、缩放到同样的高度
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-i", args.side, "-filter_complex",
         f"[1:v]crop=iw/2:ih:iw/2:0,fps={fps},scale=-2:{h}[b];[0:v][b]hstack=inputs=2:shortest=1",
         "-c:v", "libx264", "-crf", str(args.crf), "-preset", "medium", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(out)], check=True)
    raw.unlink()
  print(f"[render] {name}: {len(rows)} 帧，{fps} fps -> {out}")


if __name__ == "__main__":
  main()
