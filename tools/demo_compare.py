"""把同一条测试片段的"策略"和"开环重放"做成一段对照视频（给 demo 用）。

  python -I tools/demo_compare.py --policy data/eval/x/it_0025000 --open-loop data/eval/x/open_loop --clip 37 \\
      --out demo/media/cmp_clip037.mp4 --seconds 30 --gpu 3

画面：
  上半  左 = 策略，右 = 开环重放，都是 Stonefish 渲染（tools/render_stonefish.py），相机各自跟随航行器。
        开环失败（位置误差超过 0.5 m）后停在最后一帧并变灰。
  下半  俯视轨迹（参考 = 橙色虚线，策略 = 蓝，开环 = 红）、深度随时间、航行器位置误差随时间（灰色虚线 = 0.5 m 失败线）。
两个评估目录的 rollouts.npz 都要包含这条片段（eval.py 的 --save-clips 足够大）。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

WS = Path(__file__).resolve().parents[1]
REF_C, POL_C, OL_C = "#d97f06", "#1f6fd1", "#c8412f"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
TASKS = {
    "Pick up the pipe": "抓取管子", "Pick up the red cylinder": "抓取红色圆柱", "Pick up the blue cylinder": "抓取蓝色圆柱",
    "Pick up the red cylinder and transfer it to the box": "抓取红色圆柱放进箱子", "Go to the charge station": "前往充电站",
    "Go to the water tower": "前往水塔", "Scan the ship": "扫描船体", "Inspect the pipeline": "巡检管线",
    "Follow the boat": "跟随船只",
}
ARM = {"usim": "机械臂按 USIM 原始动作", "random": "机械臂随机目标"}


def load(d: Path) -> tuple[dict, dict]:
  R = dict(np.load(d / "rollouts.npz", allow_pickle=False))
  meta = json.loads((d / "metrics.json").read_text())["meta"]
  return R, meta


def clip_info(refs: str, name: str) -> str:
  clips = {c["name"]: c for c in json.loads((Path(refs) / "meta.json").read_text())["clips"]}
  c = clips.get(name)
  if c is None:
    return name
  return f"USIM 任务「{TASKS.get(c['task_text'], c['task_text'])}」· {ARM.get(c['arm_mode'], c['arm_mode'])}"


def render_sf(eval_dir: Path, clip: int, seconds: float, out: Path, gpu: str, view: list[str]) -> None:
  cmd = [sys.executable, "-I", str(WS / "tools" / "render_stonefish.py"), str(eval_dir), "--clip", str(clip),
         "--seconds", str(seconds), "--out", str(out), "--gpu", gpu, *view]
  r = subprocess.run(cmd, capture_output=True, text=True)
  if r.returncode != 0:
    sys.exit(f"渲染失败 {eval_dir}:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")


def panel_video(Rp: dict, Ro: dict, i: int, n_p: int, n_o: int, failed: bool, fps: int, title: str,
                out: Path) -> None:
  from matplotlib.animation import FFMpegWriter, FuncAnimation

  plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False,
                       "font.size": 12})
  dt = float(Rp["dt"])
  stride = max(1, int(round(1 / (fps * dt))))
  sp, so, ref = Rp["state"][i, :n_p, :3], Ro["state"][i, :n_o, :3], Rp["ref"][i, :n_p, :3]
  ep, eo = Rp["err_anchor_pos"][i, :n_p], Ro["err_anchor_pos"][i, :n_o]
  tp = Rp["err_tcp_pos"][i, :n_p]
  t = np.arange(n_p) * dt

  fig = plt.figure(figsize=(19.2, 4.8), dpi=100)
  gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.85, 1.25], left=0.045, right=0.99, bottom=0.14, top=0.84,
                        wspace=0.2)
  ax = fig.add_subplot(gs[0])
  az = fig.add_subplot(gs[1])
  ae = fig.add_subplot(gs[2])

  # 俯视：沿主要运动方向放横轴。北向跨度大时北朝右、东朝下（仍是从上往下看）
  pts = np.concatenate([sp, so, ref])
  north_right = np.ptp(pts[:, 0]) >= np.ptp(pts[:, 1])
  h, v = (0, 1) if north_right else (1, 0)
  ax.plot(ref[:, h], ref[:, v], color=REF_C, ls="--", lw=1.8, label="参考")
  ln_p, = ax.plot([], [], color=POL_C, lw=2.2, label="策略")
  ln_o, = ax.plot([], [], color=OL_C, lw=2.2, label="开环")
  mk_p, = ax.plot([], [], "o", color=POL_C, ms=7)
  mk_o, = ax.plot([], [], "o", color=OL_C, ms=7)
  mk_r, = ax.plot([], [], "o", color=REF_C, mfc="none", ms=8, mew=1.8)
  ax.set_aspect("equal", adjustable="datalim")
  pad = 0.3
  ax.set_xlim(pts[:, h].min() - pad, pts[:, h].max() + pad)
  ax.set_ylim(pts[:, v].min() - pad, pts[:, v].max() + pad)
  if north_right:
    ax.invert_yaxis()
    ax.set(xlabel="北 x (m)", ylabel="东 y (m)")
  else:
    ax.set(xlabel="东 y (m)", ylabel="北 x (m)")
  ax.set_title("俯视轨迹", fontsize=13)
  ax.legend(loc="best", fontsize=11, framealpha=0.85)
  ax.grid(alpha=0.25)

  # 深度（NED z，向下为正），深的画在下面
  az.plot(t, ref[:, 2], color=REF_C, ls="--", lw=1.8, label="参考")
  lz_p, = az.plot([], [], color=POL_C, lw=2.2, label="策略")
  lz_o, = az.plot([], [], color=OL_C, lw=2.2, label="开环")
  zz = np.concatenate([sp[:, 2], so[:, 2], ref[:, 2]])
  zc, zh = (zz.max() + zz.min()) / 2, max(0.15, (zz.max() - zz.min()) / 2 + 0.05)
  az.set(xlim=(0, t[-1]), ylim=(zc + zh, zc - zh), xlabel="时间 (s)", ylabel="深度 (m)")
  az.set_title("深度", fontsize=13)
  az.legend(loc="best", fontsize=11, framealpha=0.85)
  az.grid(alpha=0.25)
  curz = az.axvline(0, color="#333333", lw=1)

  ae.axhline(0.5, color="#888888", ls="--", lw=1.2)
  ae.text(t[-1], 0.5, "失败线 0.5 m ", ha="right", va="bottom", color="#666666", fontsize=11)
  le_p, = ae.plot([], [], color=POL_C, lw=2.2, label="策略：航行器位置误差")
  le_t, = ae.plot([], [], color=POL_C, lw=1.4, ls=":", label="策略：TCP 误差")
  le_o, = ae.plot([], [], color=OL_C, lw=2.2, label="开环：航行器位置误差")
  cur = ae.axvline(0, color="#333333", lw=1)
  ae.set(xlim=(0, t[-1]), ylim=(0, max(0.6, float(np.nanmax(eo)) * 1.1 if n_o else 0.6)),
         xlabel="时间 (s)", ylabel="误差 (m)")
  ae.set_title("误差随时间", fontsize=13)
  ae.legend(loc="upper left", fontsize=11, framealpha=0.85)
  ae.grid(alpha=0.25)
  head = fig.text(0.05, 0.985, "", fontsize=14, va="top", ha="left")
  if failed:
    tf = (n_o - 1) * dt
    fail_mk, = ae.plot([], [], "x", color=OL_C, ms=12, mew=3)

  def draw(k):
    ko = min(k, n_o - 1)
    ln_p.set_data(sp[:k + 1, h], sp[:k + 1, v])
    ln_o.set_data(so[:ko + 1, h], so[:ko + 1, v])
    mk_p.set_data([sp[k, h]], [sp[k, v]])
    mk_o.set_data([so[ko, h]], [so[ko, v]])
    mk_r.set_data([ref[k, h]], [ref[k, v]])
    le_p.set_data(t[:k + 1], ep[:k + 1])
    le_t.set_data(t[:k + 1], tp[:k + 1])
    le_o.set_data(t[:ko + 1], eo[:ko + 1])
    cur.set_xdata([t[k], t[k]])
    curz.set_xdata([t[k], t[k]])
    lz_p.set_data(t[:k + 1], sp[:k + 1, 2])
    lz_o.set_data(t[:ko + 1], so[:ko + 1, 2])
    if failed and k >= n_o - 1:
      fail_mk.set_data([(n_o - 1) * dt], [eo[-1]])
    ol = f"开环 {eo[ko] * 100:5.1f} cm" if not (failed and k >= n_o - 1) else f"开环在 {(n_o - 1) * dt:.1f} s 失败"
    head.set_text(f"{title}     t = {t[k]:4.1f} s     策略：航行器 {ep[k] * 100:4.1f} cm，TCP {tp[k] * 100:4.1f} cm"
                  f"     {ol}")
    return []

  anim = FuncAnimation(fig, draw, frames=np.arange(0, n_p, stride), blit=False)
  anim.save(str(out), writer=FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"]))
  plt.close(fig)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--policy", required=True, help="策略的评估目录（rollouts.npz）")
  ap.add_argument("--open-loop", required=True, help="开环重放的评估目录（同一组测试片段、同样的噪声设置）")
  ap.add_argument("--clip", type=int, required=True, help="rollouts.npz 里的第几条片段")
  ap.add_argument("--out", required=True)
  ap.add_argument("--seconds", type=float, default=30.0, help="最多多少秒")
  ap.add_argument("--fps", type=int, default=25)
  ap.add_argument("--gpu", default=os.environ.get("SDL_HINT_EGL_DEVICE", ""))
  ap.add_argument("--label", default="策略 · 25k 快照", help="左上角的标签")
  ap.add_argument("--view", default="--az 45 --elev 28 --radius 1.2", help="传给 render_stonefish.py 的相机参数")
  ap.add_argument("--crf", type=int, default=26)
  args = ap.parse_args()

  dp, do = Path(args.policy), Path(args.open_loop)
  Rp, mp = load(dp)
  Ro, _ = load(do)
  i = args.clip
  name = str(Rp["name"][i])
  if str(Ro["name"][i]) != name:
    sys.exit(f"两个评估目录的第 {i} 条片段不同：{name} / {Ro['name'][i]}")
  dt = float(Rp["dt"])
  cap = int(round(args.seconds / dt)) if args.seconds > 0 else 10 ** 9
  n_p = min(int(Rp["length"][i]), cap)
  n_o = min(int(Ro["length"][i]), cap)
  failed = int(Ro["length"][i]) < int(Rp["length"][i]) and n_o < n_p
  title = clip_info(mp["refs"], name)
  out = Path(args.out)
  out.parent.mkdir(parents=True, exist_ok=True)

  with tempfile.TemporaryDirectory(prefix="demo_cmp_") as td:
    td = Path(td)
    secs = (n_p + 0.5) * dt  # 多给半步，免得 int(秒数 / dt) 舍掉最后一帧
    view = args.view.split()
    with ThreadPoolExecutor(3) as ex:
      jobs = [ex.submit(render_sf, dp, i, secs, td / "pol.mp4", args.gpu, view),
              ex.submit(render_sf, do, i, secs, td / "ol.mp4", args.gpu, view),
              ex.submit(panel_video, Rp, Ro, i, n_p, n_o, failed, args.fps, title, td / "panel.mp4")]
      for j in jobs:
        j.result()
    tf = (n_o - 1) * dt if failed else 1e9
    frames = len(range(0, n_p, max(1, int(round(1 / (args.fps * dt))))))
    lab = lambda txt, en="1": (f"drawtext=fontfile={FONT}:text='{txt}':x=24:y=20:fontsize=34:fontcolor=white:"  # noqa: E731
                               f"box=1:boxcolor=black@0.45:boxborderw=10:enable='{en}'")
    fc = (f"[0:v]scale=960:540,setsar=1,{lab(args.label)}[a];"
          f"[1:v]scale=960:540,setsar=1,tpad=stop_mode=clone:stop_duration=600,"
          f"hue=s='if(gte(t,{tf:.3f}),0,1)',{lab('开环重放', f'lt(t,{tf:.3f})')},"
          f"{lab('开环重放 · 已失败', f'gte(t,{tf:.3f})')}[b];"
          f"[a][b]hstack=inputs=2[top];[top][2:v]vstack=inputs=2,format=yuv420p[v]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(td / "pol.mp4"), "-i", str(td / "ol.mp4"), "-i",
                    str(td / "panel.mp4"), "-filter_complex", fc, "-map", "[v]", "-frames:v", str(frames), "-r",
                    str(args.fps), "-c:v", "libx264", "-crf", str(args.crf), "-preset", "medium", "-movflags",
                    "+faststart", str(out)], check=True)
  print(f"[demo] clip {i} {name}: {n_p * dt:.1f} s，开环{'在 %.1f s 失败' % ((n_o - 1) * dt) if failed else '跑完'} -> {out}")


if __name__ == "__main__":
  main()
