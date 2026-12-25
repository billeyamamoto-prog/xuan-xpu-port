# muxer.py — MP4 muxer via ffmpeg subprocess (pure Python, host only).
# Mirrors include/muxer.hpp. Muxes rawvideo RGB24 + f32le audio into MP4.
# Requires system ffmpeg. No GPU required.
import subprocess
import tempfile
import os
import struct


class Muxer:
    def __init__(self, ffmpeg_bin="ffmpeg", fps=24, vcodec="libx264",
                 acodec="aac", pix_fmt="yuv420p",
                 audio_sample_rate=32000, preset="medium", crf="18"):
        self.ffmpeg_bin = ffmpeg_bin
        self.fps = fps
        self.vcodec = vcodec
        self.acodec = acodec
        self.pix_fmt = pix_fmt
        self.audio_sample_rate = audio_sample_rate
        self.preset = preset
        self.crf = crf

    def available(self):
        try:
            subprocess.run([self.ffmpeg_bin, "-version"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=True)
            return True
        except Exception:
            return False

    def mux(self, video_rgb, W, H, T, audio_pcm=None,
            audio_channels=2, audio_samples=0, out_path="out.mp4"):
        if not self.available():
            raise RuntimeError("ffmpeg not found: " + self.ffmpeg_bin)
        # write temp rawvideo
        with tempfile.NamedTemporaryFile(suffix=".rgb24", delete=False) as vf:
            tmp_video = vf.name
        frame_bytes = W * H * 3
        with open(tmp_video, "wb") as f:
            for t in range(T):
                for y in range(H):
                    for x in range(W):
                        for c in range(3):
                            v = video_rgb[(c * T * H * W) + (t * H * W) + (y * W) + x]
                            v = max(0.0, min(1.0, v))
                            f.write(bytes([int(v * 255)]))
        tmp_audio = None
        if audio_pcm is not None and audio_samples > 0:
            tmp_audio = tmp_video + ".audio.f32le"
            with open(tmp_audio, "wb") as f:
                f.write(struct.pack("<" + "f" * len(audio_pcm), *audio_pcm))
        args = [self.ffmpeg_bin, "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-s", f"{W}x{H}", "-pix_fmt", self.pix_fmt,
                "-r", str(self.fps),
                "-i", tmp_video]
        if audio_pcm is not None and audio_samples > 0:
            args += ["-f", "f32le", "-ar", str(self.audio_sample_rate),
                     "-ac", str(audio_channels), "-i", tmp_audio]
        args += ["-map", "0:v", "-c:v", self.vcodec, "-preset", self.preset,
                 "-crf", self.crf, "-pix_fmt", self.pix_fmt]
        if audio_pcm is not None and audio_samples > 0:
            args += ["-map", "1:a", "-c:a", self.acodec,
                     "-ar", str(self.audio_sample_rate)]
        args.append(out_path)
        try:
            subprocess.run(args, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as e:
            raise RuntimeError("ffmpeg failed: " + e.stderr.decode(errors="replace"))
        finally:
            os.unlink(tmp_video)
            if tmp_audio and os.path.exists(tmp_audio):
                os.unlink(tmp_audio)
        return out_path


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 6:
        print("usage: muxer.py <video.rgb24> <W> <H> <T> [audio.f32le] <out.mp4>")
        sys.exit(2)
    W, H, T = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    with open(sys.argv[1], "rb") as f:
        rgb = f.read(W * H * 3 * T)
    audio = None
    argi = 5
    # phase 16 fix: the delivered condition looked at argv[argi+1] for ".mp4"
    # and then took argv[argi] as the output path (wrong argument on both
    # branches). Correct: argv[argi] is either audio.f32le (with out=argv[argi+1])
    # or out.mp4 directly (no audio).
    if sys.argv[argi].endswith(".mp4"):
        out = sys.argv[argi]
    else:
        with open(sys.argv[argi], "rb") as f:
            audio = f.read()
        out = sys.argv[argi + 1]
    m = Muxer()
    if not m.available():
        print("ffmpeg not found", file=sys.stderr)
        sys.exit(1)
    m.mux(rgb, W, H, T, audio, out_path=out)
    print("wrote", out)
