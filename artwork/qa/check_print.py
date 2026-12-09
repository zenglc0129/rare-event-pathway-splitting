"""Inspect figure files after a full build. Uses PyMuPDF and Pillow."""
import argparse
import hashlib
import json
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageOps


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--figures",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    entries=json.loads((args.figures/"figure_manifest.json").read_text())["figures"]
    assert len(entries)==9
    audit={}
    overview=Image.new("RGB",(1650,1050),"white")
    grayscale=Image.new("L",(1650,1050),255)
    for i,(name,r) in enumerate(entries.items()):
        for ext,h in r["outputs_sha256"].items():
            assert digest(args.figures/f"{name}.{ext}")==h
        bitmaps={}
        for ext,dpi in (("png",600),("tif",500 if name=="FigS1" else 1000)):
            with Image.open(args.figures/f"{name}.{ext}") as im:
                assert im.mode=="RGB" and all(abs(x-dpi)<.05 for x in im.info["dpi"])
                if ext=="tif":
                    assert im.info["compression"]=="tiff_lzw"
                bitmaps[ext]=dict(pixels=list(im.size),dpi=dpi)
        with pymupdf.open(args.figures/f"{name}.pdf") as pdf:
            assert len(pdf)==1
            page=pdf[0]
            bbox=page.rect
            assert abs(bbox.width-190/25.4*72)<.01
            assert abs(bbox.height-r["height_mm"]/25.4*72)<.01
            fonts=page.get_fonts()
            embedded=[pdf.extract_font(f[0]) for f in fonts]
            assert fonts and all(f[1]=="ttf" and f[-1] for f in embedded)
            spans=[s for b in page.get_text("dict")["blocks"] if "lines" in b for line in b["lines"] for s in line["spans"]]
            assert all(bbox.contains(pymupdf.Rect(s["bbox"])) for s in spans)
            scale=r["word_width_in"]*72/bbox.width
            pt=min(s["size"] for s in spans)*scale
            assert pt>=5.99,(name,pt)
            images=len(page.get_images())
            assert images==0 if name!="FigS1" else images==2
            text=page.get_text().strip()
            for letter in "abcdef"[:{"Fig1":6,"Fig4":4,"FigS3":2}.get(name,3)]:
                assert "("+letter+")" in text,(name,letter)
            if name=="Fig4":
                assert all(s in text for s in ("0.834","0.800","0.50","0.03"))
            if name=="Fig1":
                assert "Budget RMSE at" in text and "35, 70" in text
                assert "unresolved" not in text
            if name=="FigS2":
                assert "−7.81" in text
            if name=="Fig3":
                assert all(w[4]!="Me" for w in page.get_text("words"))
                assert text.count("Mean estimated")==1
            pix=page.get_pixmap(matrix=pymupdf.Matrix(1.8,1.8),alpha=False)
            plate=Image.frombytes("RGB",(pix.width,pix.height),pix.samples)
            w,h=plate.size
            if name=="Fig1":
                plate.crop((int(.335*w),int(.518*h),int(.645*w),int(.945*h))).save(args.output/"Fig1e.png")
            if name=="Fig3":
                plate.crop((int(.005*w),int(.032*h),int(.289*w),int(.81*h))).save(args.output/"Fig3a.png")
                plate.crop((int(.288*w),int(.044*h),int(.652*w),int(.788*h))).save(args.output/"Fig3b.png")
            plate.thumbnail((525,318),Image.Resampling.LANCZOS)
            x,y=(i%3)*550+8,(i//3)*350+20
            overview.paste(plate,(x,y))
            grayscale.paste(ImageOps.grayscale(plate),(x,y))
            for canv in (overview,grayscale):
                ImageDraw.Draw(canv).text((x,y-14),name,fill=0)
            audit[name]=dict(vector_paths=len(page.get_drawings()),raster_images=images,
                fonts=sorted(f[0] for f in embedded),minimum_effective_glyph_pt=round(pt,3),
                body_glyph_pt_at_word_width=round(8.75*scale,3),
                all_text_within_page=True,word_width_in=r["word_width_in"],
                word_height_in=round(bbox.height/72*scale,4),bitmaps=bitmaps)
    overview.save(args.output/"overview.png")
    grayscale.save(args.output/"grayscale.png")
    (args.output/"print_check.json").write_text(json.dumps(audit,indent=2)+"\n")
    print("Nine one-page plates; all raster hashes, DPI, PDF fonts, page bounds and scaled text sizes verified.")


if __name__=="__main__":
    main()
