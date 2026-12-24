#!/usr/bin/env python3
"""Render a vertical 1080x1920 product video in the ALDAR (الدار) style.

Product colour rule (owner, 2026-12-23: the colour must never differ from the real product):
  before rendering run tools/colorlock.py photos <option photo> <other photos of the SAME colour>;
  leave out (or colorlock.py match) any photo marked BAD, then run colorlock.py check on the
  finished video. Never publish a video with a BAD shot. Photos of other colour options are fine
  only with their own colour name on screen.

Usage:
  render.py spec.json out.mp4                 -> full video (with audio if spec has "audio")
  render.py spec.json out --stills 1.5,4.0    -> JPEG stills at those seconds, for checking

spec.json:
{
 "duration": 17.2,
 "audio": "/path/vo.wav", "audio_offset": 0.3,
 "scenes": [
   {"start": 0.0, "img": "a.jpg", "head": "...", "sub": "...", "zoom": [1.0, 1.1], "label": "رمادي"},
   {"start": 9.0, "grid": ["a.jpg","b.jpg","c.jpg","d.jpg"], "labels": ["أبيض","أزرق","رمادي","بني"],
    "head": "...", "sub": "...", "badge": "تبدأ من 96 ر.س", "badge_at": 10.5},
   {"start": 14.0, "kind": "end", "pre": "اطلبها الحين", "name": "...", "price": "تبدأ من 96 ر.س"}
 ]
}
"""
import json, sys, subprocess, os, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1080, 1920, 30
GREEN = (0x22, 0x44, 0x3C); SAND = (0xE4, 0xDC, 0xCB); GOLD = (0xB9, 0x8A, 0x3E)
LIGHT = (0xF4, 0xF2, 0xEC); CALM = (0xC9, 0xD4, 0xC5)
FONT_B = os.path.join(HERE, 'fonts', 'TajawalAll-800.ttf')
FONT_M = os.path.join(HERE, 'fonts', 'TajawalAll-500.ttf')
BOX = 1000; BX = (W - BOX) // 2; BY = 560          # product photo box
FADE = 6


def font(p, s): return ImageFont.truetype(p, s)


def rtext(d, xy, s, f, fill, anchor='mm'):
    d.text(xy, s, font=f, fill=fill, anchor=anchor, direction='rtl')


def fit_font(d, s, path, size, maxw):
    while size > 30:
        f = font(path, size)
        if d.textlength(s, font=f, direction='rtl') <= maxw: return f
        size -= 4
    return font(path, size)


def load_square(path, size):
    im = Image.open(path).convert('RGB')
    w, h = im.size; m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
    return im.resize((size, size), Image.LANCZOS)


def grid(paths, labels, size):
    g = Image.new('RGB', (size, size), SAND)
    gap = 16; t = (size - gap) // 2
    d = ImageDraw.Draw(g); f = font(FONT_B, 44)
    for k, p in enumerate(paths[:4]):
        tile = load_square(p, t)
        x = (k % 2) * (t + gap); y = (k // 2) * (t + gap)
        g.paste(tile, (x, y))
        if labels:
            lw = d.textlength(labels[k], font=f, direction='rtl') + 44
            cx = x + t // 2; cy = y + 56
            d.rounded_rectangle((cx - lw / 2, cy - 34, cx + lw / 2, cy + 34), 34, fill=GREEN)
            rtext(d, (cx, cy + 2), labels[k], f, LIGHT)
    return g


def background(photo):
    bg = photo.resize((H, H), Image.BILINEAR).crop(((H - W) // 2, 0, (H - W) // 2 + W, H))
    small = bg.resize((W // 4, H // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(10))
    bg = small.resize((W, H), Image.BILINEAR)
    bg = Image.blend(bg, Image.new('RGB', (W, H), GREEN), 0.72)
    grad = Image.linear_gradient('L').resize((W, H)).point(lambda v: int(150 * max(0, 1 - v / 140)))
    return Image.composite(Image.new('RGB', (W, H), (14, 30, 26)), bg, grad)


def end_card(sc):
    im = Image.new('RGB', (W, H), GREEN)
    d = ImageDraw.Draw(im)
    for r, a in ((900, 12), (650, 10), (420, 8)):
        d.ellipse((W / 2 - r, 880 - r, W / 2 + r, 880 + r), outline=(0x2C, 0x55, 0x4B), width=a)
    rtext(d, (W // 2, 700), sc.get('pre', 'اطلبها الحين'), font(FONT_M, 70), SAND)
    rtext(d, (W // 2, 880), 'الدار', font(FONT_B, 220), GOLD)
    d.line((W // 2 - 190, 1020, W // 2 + 190, 1020), fill=GOLD, width=4)
    name = sc.get('name', '')
    if name:
        rtext(d, (W // 2, 1100), name, fit_font(d, name, FONT_B, 66, W - 160), LIGHT)
    if sc.get('price'):
        f = font(FONT_B, 64); s = sc['price']
        lw = d.textlength(s, font=f, direction='rtl') + 80
        d.rounded_rectangle((W / 2 - lw / 2, 1170, W / 2 + lw / 2, 1270), 50, fill=GOLD)
        rtext(d, (W // 2, 1222), s, f, GREEN)
    rtext(d, (W // 2, 1370), 'aldars.store', font(FONT_M, 56), CALM)
    return np.array(im)[:, :, ::-1].copy()


def scene_static(sc):
    if sc.get('kind') == 'end':
        return end_card(sc), None
    photo = grid(sc['grid'], sc.get('labels'), BOX) if 'grid' in sc else load_square(sc['img'], int(BOX * 1.12))
    bg = background(photo.resize((BOX, BOX)))
    d = ImageDraw.Draw(bg)
    rtext(d, (W // 2, 228), 'الدار', font(FONT_B, 54), GOLD)
    d.line((W // 2 - 70, 268, W // 2 + 70, 268), fill=GOLD, width=3)
    rtext(d, (W // 2, 370), sc['head'], fit_font(d, sc['head'], FONT_B, 92, W - 120), LIGHT)
    if sc.get('sub'):
        rtext(d, (W // 2, 470), sc['sub'], fit_font(d, sc['sub'], FONT_M, 58, W - 140), SAND)
    d.rounded_rectangle((BX - 6, BY - 6, BX + BOX + 6, BY + BOX + 6), 40, outline=GOLD, width=5)
    return np.array(bg)[:, :, ::-1].copy(), np.array(photo)[:, :, ::-1].copy()


def badge(text):
    f = font(FONT_B, 66)
    tw = int(ImageDraw.Draw(Image.new('RGB', (10, 10))).textlength(text, font=f, direction='rtl')) + 90
    im = Image.new('RGBA', (tw + 20, 140), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((10, 14, tw + 10, 126), 56, fill=GOLD + (255,), outline=LIGHT + (255,), width=4)
    rtext(d, ((tw + 20) // 2, 72), text, f, GREEN)
    a = np.array(im)
    return a[:, :, 2::-1].copy(), a[:, :, 3:4].astype(np.float32) / 255.0


def pill(text):
    """colour-name tag for a single-photo scene (optional "label"), same style as the grid labels"""
    f = font(FONT_B, 46)
    tw = int(ImageDraw.Draw(Image.new('RGB', (10, 10))).textlength(text, font=f, direction='rtl')) + 52
    im = Image.new('RGBA', (tw, 76), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, tw - 1, 75), 38, fill=GREEN + (235,))
    rtext(d, (tw // 2, 40), text, f, LIGHT)
    a = np.array(im)
    return a[:, :, 2::-1].copy(), a[:, :, 3:4].astype(np.float32) / 255.0


def main():
    spec = json.load(open(sys.argv[1])); out = sys.argv[2]
    stills = [float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 and sys.argv[3] == '--stills' else None
    scenes = spec['scenes']; total = spec['duration']
    for k, sc in enumerate(scenes):
        sc['end'] = scenes[k + 1]['start'] if k + 1 < len(scenes) else total
        sc['bg'], sc['photo'] = scene_static(sc)
        if sc.get('badge'): sc['badge_img'] = badge(sc['badge'])
        if sc.get('label'): sc['label_img'] = pill(sc['label'])
    mask = np.zeros((BOX, BOX), np.uint8)
    cv2.rectangle(mask, (0, 0), (BOX - 1, BOX - 1), 255, -1)
    r = 36
    mask[:r, :r] = 0; mask[:r, -r:] = 0; mask[-r:, :r] = 0; mask[-r:, -r:] = 0
    for cx, cy in ((r, r), (BOX - r - 1, r), (r, BOX - r - 1), (BOX - r - 1, BOX - r - 1)):
        cv2.circle(mask, (cx, cy), r, 255, -1, cv2.LINE_AA)

    def render(sc, t):
        fr = sc['bg'].copy()
        if sc['photo'] is None: return fr
        p = sc['photo']; ps = p.shape[0]
        u = (t - sc['start']) / max(0.1, sc['end'] - sc['start'])
        z0, z1 = sc.get('zoom', (1.0, 1.08))
        z = z0 + (z1 - z0) * (0.5 - 0.5 * math.cos(math.pi * min(1, max(0, u))))
        s = z * BOX / ps
        pan = sc.get('pan', (0, 0))
        cx = ps / 2 + pan[0] * u * ps; cy = ps / 2 + pan[1] * u * ps
        M = np.float32([[s, 0, BOX / 2 - s * cx], [0, s, BOX / 2 - s * cy]])
        crop = cv2.warpAffine(p, M, (BOX, BOX), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        cv2.copyTo(crop, mask, fr[BY:BY + BOX, BX:BX + BOX])
        if sc.get('label_img'):
            limg, la = sc['label_img']; lh, lw = limg.shape[:2]; x = BX + BOX - lw - 30; y = BY + 30
            reg = fr[y:y + lh, x:x + lw].astype(np.float32)
            fr[y:y + lh, x:x + lw] = (limg * la + reg * (1 - la)).astype(np.uint8)
        if sc.get('badge_img') and t >= sc.get('badge_at', sc['start']):
            bimg, ba = sc['badge_img']; bh, bw = bimg.shape[:2]
            k = min(1.0, (t - sc.get('badge_at', sc['start'])) / 0.25)
            y = BY + BOX - bh - 40 + int((1 - k) * 40); x = (W - bw) // 2
            reg = fr[y:y + bh, x:x + bw].astype(np.float32); a = ba * k
            fr[y:y + bh, x:x + bw] = (bimg * a + reg * (1 - a)).astype(np.uint8)
        return fr

    def frame_at(t):
        for k, sc in enumerate(scenes):
            if sc['start'] <= t < sc['end'] or k == len(scenes) - 1:
                f = render(sc, t); fd = FADE / FPS
                if k > 0 and t < sc['start'] + fd:
                    a = (t - sc['start']) / fd
                    f = cv2.addWeighted(render(scenes[k - 1], t), 1 - a, f, a, 0)
                return f

    if stills:
        for t in stills:
            cv2.imwrite(f'{out}_still_{t:05.2f}.jpg', frame_at(t), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return
    n = int(round(total * FPS)); tmp = out[:-4] + '.part.mp4'
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
           '-r', str(FPS), '-i', '-']
    if spec.get('audio'):
        cmd += ['-itsoffset', str(spec.get('audio_offset', 0.3)), '-i', spec['audio'],
                '-map', '0:v', '-map', '1:a', '-c:a', 'aac', '-b:a', '160k', '-af', 'apad', '-shortest']
    # HD players read untagged video as BT.709: convert and tag it, otherwise product colours shift
    cmd += ['-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-colorspace', 'bt709', '-color_primaries', 'bt709',
            '-color_trc', 'bt709', '-color_range', 'tv', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', '-t', str(total), tmp]
    pr = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(n):
        pr.stdin.write(frame_at(i / FPS).tobytes())
    pr.stdin.close()
    if pr.wait() == 0: os.replace(tmp, out)
    else: sys.exit('ffmpeg failed')


if __name__ == '__main__':
    main()
