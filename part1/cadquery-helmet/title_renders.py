"""Composite the transparent Cycles renders onto the soft studio gradient and add titles."""
import os, sys, glob, numpy as np
from PIL import Image, ImageDraw, ImageFont
RAW, OUT = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(OUT, "clean"), exist_ok=True)
FB = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"; FR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
F = ImageFont.truetype(FB, 54); f2 = ImageFont.truetype(FR, 32)
T = {
 "01_hero_front_iso": ("SONIC-EEG v4", "594-element histotripsy shell, 2 MHz skull-mapping film, fUSI, 25 stim pads, 64-ch EEG"),
 "02_assembled_back_iso": ("SONIC-EEG v4", "back: carbon headband, TI stimulator pod, connector and mux modules"),
 "03_left_side_fusi_ti": ("Left side", "fUSI probe on the temporal window, TI pads (orange), hybrid EEG/stim pads (pink), EEG (blue)"),
 "04_fusi_probe_closeup": ("fUSI probe", "1.2 + 2 MHz stacked row-column arrays, 32 x 32 mm, rim EEG pins, T7 hybrid pad (pink)"),
 "05_cutaway_dualband_elements_tumour": ("Inside the shell", "each 500 kHz element carries a 2 MHz imaging film (teal); tumour in purple"),
 "06_exploded": ("Exploded view", "every part pulled out along the direction it comes off"),
 "07_top": ("Top view", "shell centred on the tumour; headband and TI electrodes clear the water shell"),
 "08_sensing_layers_on_brain": ("What touches the brain's signals", "2 MHz film (teal), 1.2 + 2 MHz fUSI apertures (blue), stim pads (black/pink), tumour"),
}
for f in sorted(glob.glob(os.path.join(RAW, "*.png"))):
    n = os.path.splitext(os.path.basename(f))[0]
    im = Image.open(f).convert("RGBA"); w, h = im.size
    t = np.linspace(0, 1, h)[:, None, None]
    g = (np.array([250, 251, 253]) * (1 - t) + np.array([220, 225, 233]) * t).repeat(w, 1).astype(np.uint8)
    bg = Image.fromarray(g).convert("RGBA"); bg.alpha_composite(im)
    im.save(os.path.join(OUT, "clean", n + ".png"))
    a, b = T.get(n, (n, ""))
    ov = Image.new("RGBA", bg.size, (0, 0, 0, 0)); od = ImageDraw.Draw(ov)
    wb = max(od.textlength(a, font=F), od.textlength(b, font=f2))
    od.rounded_rectangle((36, 32, 60 + wb + 26, 172), 18, fill=(255, 255, 255, 215)); bg.alpha_composite(ov)
    d = ImageDraw.Draw(bg)
    d.text((60, 50), a, fill=(30, 32, 38), font=F); d.text((60, 120), b, fill=(95, 97, 105), font=f2)
    bg.convert("RGB").save(os.path.join(OUT, n + ".png"), optimize=True); print(n)
