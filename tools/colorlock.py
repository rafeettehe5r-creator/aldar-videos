#!/usr/bin/env python3
"""قفل لون المنتج - keep the product colour identical in every shot.

Reference photo = the photo of the colour OPTION the customer picks in Salla
(if the product has no colour option: the main product photo).

  colorlock.py photos REF a.png b.png ...        compare photos of the SAME colour before editing
  colorlock.py match  REF in.png out.png         bring one photo's product colour to the reference
  colorlock.py check  REF video.mp4 t1,t2,...    compare video frames with the reference (t = seconds)
      add a box when something else in the shot has the same colour: 1.6@x0:y0:x1:y1 (0-1 fractions)

dE = Lab distance of the product's main colour. <= 4 ok, 4-7 look at it, > 7 do not publish.
Exit code 1 when any item is > 7. Use only for one colour variant at a time; black, white and
grey products have no main hue, so compare those by eye. It measures colour only: shape, buttons,
logo and part count still need a look at full-size frames.
"""
import sys, subprocess, numpy as np, cv2
BAD, WARN = 7.0, 4.0

def lab(im): return cv2.cvtColor(im.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)

def main_colour(im):
    """median Lab of the strongest hue among saturated pixels (white background ignored)"""
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); m = (h[..., 1] > 110) & (h[..., 2] > 60)
    if m.sum() < 400: return None
    hist = np.bincount(h[..., 0][m], minlength=180).astype(float)
    k = np.convolve(np.r_[hist[-8:], hist, hist[:8]], np.ones(17), 'valid'); hue = int(k.argmax())
    return stat(im, hue), hue

def near(im, hue, w=9):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); d = np.abs(h[..., 0].astype(int) - hue); d = np.minimum(d, 180 - d)
    return (d <= w) & (h[..., 1] > 110) & (h[..., 2] > 60)

def stat(im, hue):
    m = near(im, hue); return np.median(lab(im)[m], 0) if m.sum() > 400 else None

def match(im, ref, hue):
    """shift only the product-coloured pixels to the reference; shading and highlights stay"""
    cur = stat(im, hue)
    if cur is None: return im
    m = near(im, hue, 12).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    a = cv2.GaussianBlur(m, (0, 0), 1.2)[..., None] / 255.0
    L = lab(im); chroma = np.hypot(L[..., 1], L[..., 2])[..., None]; w = np.clip(chroma / max(1, np.hypot(*cur[1:])), 0, 1)
    out = L.copy(); out[..., :1] = L[..., :1] * (ref[0] / cur[0]); out[..., 1:] = L[..., 1:] * (ref[1:] / cur[1:])
    out = L + (out - L) * a * w
    return np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_Lab2BGR) * 255 + .5, 0, 255).astype(np.uint8)

def verdict(d): return 'OK' if d <= WARN else 'LOOK' if d <= BAD else 'BAD'

if __name__ == '__main__':
    if len(sys.argv) < 4: sys.exit(__doc__)
    cmd, refp = sys.argv[1:3]; r = main_colour(cv2.imread(refp))
    if r is None: sys.exit('no main hue in the reference (black/white/grey product): compare by eye')
    ref, hue = r; bad = 0; print('ref Lab', ref.round(1), 'hue', hue)
    if cmd == 'match':
        cv2.imwrite(sys.argv[4], match(cv2.imread(sys.argv[3]), ref, hue)); sys.argv = sys.argv[:3] + [sys.argv[4]]; cmd = 'photos'
    if cmd == 'photos': items = [(p, cv2.imread(p)) for p in sys.argv[3:]]
    else:
        items = []
        for t in sys.argv[4].split(','):
            t, _, box = t.partition('@')
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', t, '-i', sys.argv[3], '-frames:v', '1', '-vf',
                'scale=in_color_matrix=bt709:out_color_matrix=bt709', '-f', 'image2pipe', '-c:v', 'png', '-'], capture_output=True).stdout
            im = cv2.imdecode(np.frombuffer(raw, np.uint8), 1)
            if box:
                x0, y0, x1, y1 = map(float, box.split(':')); H, W = im.shape[:2]
                im = im[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
            items.append((t + 's', im))
    for n, im in items:
        s = stat(im, hue)
        if s is None: print(f'{n:>12}  product colour not in frame'); continue
        d = float(np.linalg.norm(s - ref)); bad |= d > BAD; print(f'{n:>12}  Lab {s.round(1)}  dE {d:4.1f}  {verdict(d)}')
    sys.exit(int(bad))
