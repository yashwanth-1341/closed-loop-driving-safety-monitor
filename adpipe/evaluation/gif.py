"""Cut clips out of dashboard videos and join them into one GIF with a palette made for exactly these frames.

Usage: python -m adpipe.evaluation.gif docs/demo.gif docs/carla/city_rain_dusk.mp4:19:24 docs/carla/camera_glare.mp4:4.8:9
"""
import argparse
import subprocess


def make_gif(out: str, clips: list[str], width: int = 960, fps: float = 12.5, colours: int = 256) -> None:
    import imageio_ffmpeg

    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y"]
    for c in clips:
        path, start, end = c.rsplit(":", 2)
        cmd += ["-ss", start, "-t", str(float(end) - float(start)), "-i", path]
    joined = "".join(f"[{i}:v]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1"
    # stats_mode=full keeps enough colours for the sky; diff_mode only stores the rectangle that changed.
    cmd += ["-filter_complex", f"{joined},fps={fps},scale={width}:-2:flags=lanczos,split[a][b];"
            f"[a]palettegen=max_colors={colours}:stats_mode=full[p];"
            "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle", out]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("clips", nargs="+", help="video.mp4:start:end in seconds")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--fps", type=float, default=12.5)
    a = ap.parse_args()
    make_gif(a.out, a.clips, a.width, a.fps)
