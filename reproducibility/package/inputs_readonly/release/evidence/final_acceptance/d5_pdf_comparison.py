"""Compare complete final/rebuilt PDFs and regenerated figures page by page."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pymupdf
from PIL import Image, ImageDraw


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compare(left,right,outdir):
    before,after=map(pymupdf.open,(left,right))
    assert len(before)==len(after)
    checks=[]; thumbs=[]
    for old,new in zip(before,after):
        assert old.rect==new.rect
        a,b=[p.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5),alpha=False) for p in (old,new)]
        diff=np.any(np.frombuffer(a.samples,np.uint8).reshape(-1,3)!=
                    np.frombuffer(b.samples,np.uint8).reshape(-1,3),axis=1)
        font_ok=all(len(before.extract_font(e[0])[-1])>0 for e in old.get_fonts())
        rec=dict(page=old.number+1,size=[old.rect.width,old.rect.height],
                 text_equal=old.get_text()==new.get_text(),pixels=a.width*a.height,
                 different_pixels=int(diff.sum()),embedded_fonts=font_ok,
                 old_render_sha256=digest(a.samples),new_render_sha256=digest(b.samples))
        checks.append(rec)
        im=Image.frombytes("RGB",(b.width,b.height),b.samples)
        im.thumbnail((225,303))
        thumbs.append(im)
    for offset in range(0,len(thumbs),12):
        subset=thumbs[offset:offset+12]
        ncol=min(4,len(subset)); rows=(len(subset)+ncol-1)//ncol
        sheet=Image.new("RGB",(ncol*239,rows*327),"#e1e1e1")
        draw=ImageDraw.Draw(sheet)
        for n,im in enumerate(subset):
            x=(n%ncol)*239+7;y=(n//ncol)*327+5
            sheet.paste(im,(x,y));draw.text((x+3,y+304),f"Page {offset+n+1}",fill="black")
        sheet.save(outdir/f"{left.stem}_p{offset+1}.png")
    before.close();after.close()
    return dict(original_sha256=digest(left.read_bytes()),rebuilt_sha256=digest(right.read_bytes()),
                page_count=len(checks),compared_at_dpi=108,pages=checks)


if __name__=="__main__":
    scratch=Path(sys.argv[1]);out=scratch/"visual_compare";out.mkdir(exist_ok=False)
    data={}
    for name in ("main_jcp_revised","supplement_jcp_revised","reference","confirmed_evidence"):
        fig=name in ("reference","confirmed_evidence")
        left=(scratch/"candidate"/"figures" if fig else scratch/"candidate")/(name+".pdf")
        right=(scratch if fig else scratch/"build")/(name+".pdf")
        row=compare(left,right,out)
        if not fig:
            log=(scratch/"build"/(name+".log")).read_text(encoding="utf8",errors="replace")
            warnings=[v for v in log.splitlines() if
                      re.search(r"overfull|underfull|warning|undefined references|undefined citations",v,re.I)]
            row["diagnostic_lines"]=warnings
        data[name]=row
        print(name,'pages',row["page_count"],'byte_equal',row["original_sha256"]==row["rebuilt_sha256"],
              'diff_pixels',sum(p["different_pixels"] for p in row["pages"]),
              'text_equal',all(p["text_equal"] for p in row["pages"]),'embedded_fonts',
              all(p["embedded_fonts"] for p in row["pages"]),'warnings',row.get("diagnostic_lines",[]))
    (out/"pdf_comparison.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    assert all(p["text_equal"] and p["different_pixels"]==0 and p["embedded_fonts"]
               for entry in data.values() for p in entry["pages"])
    print(datetime.now(timezone.utc).isoformat(),"ALL PAGE COMPARISONS PASS")
