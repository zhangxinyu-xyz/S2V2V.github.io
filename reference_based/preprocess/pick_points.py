#!/usr/bin/env python
"""Sparse points: click the point(s) to follow in every anchor frame of the reference clip, or draw given tracks.

The GUI needs a display and pygame but not torch, so it runs on a laptop: copy <work_dir>/reference.gif (written by
stage 1, prepare_reference.py) from the GPU machine.

    pip install pygame imageio pillow numpy
    python preprocess/pick_points.py --video outputs/ucf_lifting/reference.gif
    python preprocess/pick_points.py --video outputs/ucf_lifting/reference.gif --num_points 2 --names weights head
    python preprocess/pick_points.py --video <any .gif/.mp4/.npy> --draw "[(11, 36), (11, 34), ...]"   # no GUI

Picking. One window per anchor frame f = 0..14 of a 16-frame clip (the last frame is no anchor: it has no later frame,
and build_guidance.py repeats the last point for it):
  left click                    place the next point (point 1, then 2, ... with --num_points > 1)
  right click / Backspace       remove the last point of this frame
  Enter / Space / close window  next frame, once all points of the frame are placed
  Left arrow                    back to the previous frame (its points are cleared)
  G                             show/hide the latent grid
  Esc                           quit without saving
Hollow circles show the points of the previous frame. A click at pixel (x, y) of a W x H frame becomes
(int(x / W * 48), int(y / H * 48)) on the 48x48 latent grid (x = column, y = row).
Several points per frame give several tracks.

Writes to --out_dir (default: <video folder>/points): points.json, frame<f>.jpg (the frame with its clicks),
tracks.gif, and prints the POINTS line for configs/*.sh / build_guidance.py --points.

--draw "<tracks>": marks the given tracks (same format as --points) on the video, e.g. a generated one for a figure
panel: red dots of radius 4 at (x * W / 48, y * H / 48), the corner of the latent
cell (--center: its centre), on the anchor frames. Writes <out_dir>/frame_<f>.png and tracks.gif.
"""
import argparse
import ast
import json
import os

import imageio
import numpy as np
from PIL import Image, ImageDraw

COLORS = [(255, 0, 0), (0, 160, 255), (255, 210, 0), (0, 220, 90), (255, 0, 255), (255, 128, 0), (140, 70, 255),
          (0, 255, 255)]


def load_frames(path):
    if path.endswith(".npy"):
        frames = np.load(path)
    elif path.endswith(".gif"):
        frames = np.stack([np.asarray(Image.fromarray(f).convert("RGB")) for f in imageio.mimread(path, memtest=False)])
    else:
        frames = np.stack([f[..., :3] for f in imageio.v2.mimread(path, format="FFMPEG", memtest=False)])
    return np.ascontiguousarray(frames.astype(np.uint8))


def parse_tracks(text):
    """'[(x,y), ...]' -> one track; '[[(x,y), ...], [(x,y), ...]]' -> several (as s2v2v.utils.parse_tracks)."""
    value = ast.literal_eval(text)
    if len(value) and isinstance(value[0], (list, tuple)) and len(value[0]) == 2 and isinstance(value[0][0], int):
        value = [value]
    return [[tuple(p) for p in track] for track in value]


def format_tracks(tracks):
    """The --points / POINTS string: one track as "[(x, y), ...]", several as "[[...], [...]]"."""
    text = [str([tuple(p) for p in t]) for t in tracks]
    return text[0] if len(text) == 1 else "[" + ", ".join(text) + "]"


def to_latent(x, y, width, height, latent_w, latent_h):
    return int(x / width * latent_w), int(y / height * latent_h)


def draw_tracks(frames, tracks, latent_w, latent_h, radius=4, center=False, colors=None):
    """Frames with the track points drawn on their anchor frames (frame i gets point i of every track)."""
    H, W = frames.shape[1:3]
    out = []
    for i, frame in enumerate(frames):
        im = Image.fromarray(frame)
        draw = ImageDraw.Draw(im)
        for k, track in enumerate(tracks):
            if i < len(track):
                x = int((track[i][0] + 0.5 * center) * W / latent_w)
                y = int((track[i][1] + 0.5 * center) * H / latent_h)
                color = colors[k % len(colors)] if colors else "red"
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=color)
        out.append(np.asarray(im))
    return out


def pick(frames, num_frames, num_points, names, scale, latent_w, latent_h):
    """The click GUI. Returns clicks[f][k] = (x, y) in frame pixels, or None if aborted."""
    import pygame

    H, W = frames.shape[1:3]
    pygame.init()
    screen = pygame.display.set_mode((round(W * scale), round(H * scale)))
    font = pygame.font.SysFont(None, 22)
    clock = pygame.time.Clock()
    clicks, f, show_grid, note = [[]], 0, False, ""

    def surface(frame):
        s = pygame.image.frombuffer(frame.tobytes(), (W, H), "RGB")
        return pygame.transform.scale(s, screen.get_size()) if scale != 1 else s

    image = surface(frames[0])
    while f < num_frames:
        for event in pygame.event.get():
            if f >= num_frames:
                break
            cur = clicks[f]
            key = event.key if event.type == pygame.KEYDOWN else None
            if key == pygame.K_ESCAPE:
                pygame.quit()
                return None
            if event.type == pygame.QUIT or key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                if len(cur) < num_points:
                    note = f"place {num_points - len(cur)} more point(s) first (Esc quits)"
                    continue
                f, note = f + 1, ""
                if f < num_frames:
                    clicks.append([])
                    image = surface(frames[f])
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                x, y = event.pos[0] / scale, event.pos[1] / scale
                if len(cur) < num_points and 0 <= x < W and 0 <= y < H:
                    cur.append((x, y))
                    print(f"frame {f} {names[len(cur) - 1]}: pixel ({x:.0f}, {y:.0f}) -> latent "
                          f"{to_latent(x, y, W, H, latent_w, latent_h)}")
            elif (event.type == pygame.MOUSEBUTTONDOWN and event.button == 3) or key == pygame.K_BACKSPACE:
                if cur:
                    cur.pop()
            elif key == pygame.K_LEFT and f > 0:
                clicks.pop()
                f -= 1
                clicks[f] = []
                image = surface(frames[f])
            elif key == pygame.K_g:
                show_grid = not show_grid
        if f >= num_frames:
            break

        screen.blit(image, (0, 0))
        if show_grid:
            for i in range(1, latent_w):
                x = round(i * W / latent_w * scale)
                pygame.draw.line(screen, (90, 90, 90), (x, 0), (x, screen.get_height()))
            for j in range(1, latent_h):
                y = round(j * H / latent_h * scale)
                pygame.draw.line(screen, (90, 90, 90), (0, y), (screen.get_width(), y))
        if f > 0:
            for k, (x, y) in enumerate(clicks[f - 1]):
                pygame.draw.circle(screen, COLORS[k % len(COLORS)], (round(x * scale), round(y * scale)), 7, width=2)
        for k, (x, y) in enumerate(clicks[f]):
            pygame.draw.circle(screen, COLORS[k % len(COLORS)], (round(x * scale), round(y * scale)), 5)
        k = len(clicks[f])
        status = (f"frame {f}/{num_frames - 1}  " + (f"click {names[k]}" if k < num_points else "Enter: next frame")
                  + ("  (Left: back)" if f > 0 else ""))
        pygame.display.set_caption(status)
        for i, text in enumerate((status, note)):
            if text:
                label = font.render(text, True, (255, 255, 255), (0, 0, 0))
                screen.blit(label, (4, 4 + 20 * i))
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()
    return clicks


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True, help="reference.gif / .mp4 / .npy of stage 1 (or any video with --draw)")
    p.add_argument("--num_frames", type=int, default=None, help="anchor frames to click (default: frames - 1)")
    p.add_argument("--num_points", type=int, default=1, help="points per frame = number of tracks")
    p.add_argument("--names", nargs="+", default=None, help="labels of the points, e.g. weights head")
    p.add_argument("--scale", type=float, default=2.0, help="window zoom (clicks are mapped back)")
    p.add_argument("--latent_height", type=int, default=48, help="grid of the points (H/8)")
    p.add_argument("--latent_width", type=int, default=48)
    p.add_argument("--out_dir", default=None, help="default: <video folder>/points")
    p.add_argument("--draw", default=None, help="draw these tracks instead of picking (no GUI)")
    p.add_argument("--center", action="store_true", help="--draw: dot at the cell centre, not its corner")
    args = p.parse_args()

    frames = load_frames(args.video)
    F, H, W = frames.shape[:3]
    lw, lh = args.latent_width, args.latent_height
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.video)), "points")
    os.makedirs(out_dir, exist_ok=True)

    if args.draw:
        tracks = parse_tracks(args.draw)
        drawn = draw_tracks(frames, tracks, lw, lh, center=args.center)
        for i in range(max(len(t) for t in tracks)):
            Image.fromarray(drawn[i]).save(os.path.join(out_dir, f"frame_{i}.png"))
        imageio.mimsave(os.path.join(out_dir, "tracks.gif"), drawn, "GIF", duration=125, loop=0)
        print(f"Saved frame_<i>.png and tracks.gif to {out_dir}")
        return

    num_frames = min(args.num_frames or F - 1, F)
    names = args.names or [f"point {k + 1}" for k in range(args.num_points)]
    assert len(names) == args.num_points, "--names needs one label per point"
    print(f"{F} frames of {W}x{H}; click {args.num_points} point(s) in frames 0..{num_frames - 1} "
          f"(latent grid {lw}x{lh})")
    clicks = pick(frames, num_frames, args.num_points, names, args.scale, lw, lh)
    if clicks is None:
        raise SystemExit("Aborted, nothing saved.")

    tracks = [[to_latent(*clicks[f][k], W, H, lw, lh) for f in range(num_frames)] for k in range(args.num_points)]
    for f in range(num_frames):
        im = Image.fromarray(frames[f])
        draw = ImageDraw.Draw(im)
        for k, (x, y) in enumerate(clicks[f]):
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill=COLORS[k % len(COLORS)])
        im.save(os.path.join(out_dir, f"frame{f}.jpg"))
    drawn = draw_tracks(frames, tracks, lw, lh, center=True, colors=COLORS)
    imageio.mimsave(os.path.join(out_dir, "tracks.gif"), drawn, "GIF", duration=125, loop=0)
    with open(os.path.join(out_dir, "points.json"), "w") as fh:
        json.dump({"video": os.path.abspath(args.video), "frame_size": [W, H], "latent_size": [lw, lh],
                   "names": names, "tracks": tracks,
                   "clicks": [[[round(x, 1), round(y, 1)] for x, y in c] for c in clicks]}, fh, indent=1)
    for name, track in zip(names, tracks):
        print(f"{name}: {track}")
    print(f'\nPOINTS="{format_tracks(tracks)}"\nSaved points.json, frame<f>.jpg and tracks.gif to {out_dir}')


if __name__ == "__main__":
    main()
