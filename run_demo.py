import os, glob, json
from text_ocr import run_ocr

SAMPLES = "samples"
OUT = "outputs"

def main():
    os.makedirs(OUT, exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(SAMPLES,"*.png")) + glob.glob(os.path.join(SAMPLES,"*.jpg")))
    summary = []
    for p in imgs:
        base = os.path.splitext(os.path.basename(p))[0]
        ocr_json  = os.path.join(OUT, f"{base}_ocr.json")
        ocr_dbg   = os.path.join(OUT, f"{base}_ocr_dbg")

        r2 = run_ocr(p, ocr_json, ocr_dbg)
        summary.append({"image": base, "ocr": r2})

    open(os.path.join(OUT,"summary.json"),"w").write(json.dumps(summary, indent=2))
    print("Done. See outputs/")

if __name__ == "__main__":
    main()