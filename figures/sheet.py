"""sheet.py - contact sheet of all figures: python figures/sheet.py [out.png] [cols] [first] [last]"""
import glob, os, sys
from PIL import Image
H = os.path.dirname(os.path.abspath(__file__))
fs = sorted(glob.glob(os.path.join(H, "[0-9][0-9]_*.png")))
out, cols = (sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "contact_sheet.png")), int(sys.argv[2]) if len(sys.argv) > 2 else 4
if len(sys.argv) > 4:
    fs = [f for f in fs if int(sys.argv[3]) <= int(os.path.basename(f)[:2]) <= int(sys.argv[4])]
w = 2560 // cols if len(sys.argv) < 5 else 1900 // cols
h, g = w * 9 // 16, 14
rows = -(-len(fs) // cols)
im = Image.new("RGB", (cols * (w + g) + g, rows * (h + g) + g), "#9a9ea8")
for i, f in enumerate(fs):
    im.paste(Image.open(f).convert("RGB").resize((w, h), Image.LANCZOS), (g + i % cols * (w + g), g + i // cols * (h + g)))
im.save(out)
print(len(fs), "figures ->", out, im.size)
