"""Audit rendered PDF pages for replacement glyphs and text-anchored missing equations."""

import argparse
from collections import Counter
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile
import xml.etree.ElementTree as ET

import pymupdf

from word_math_review import BASE,M,W,math_text


def tokenize(text):
    t=unicodedata.normalize('NFKC',text).lower().replace('’',"'").replace('−','-')
    return re.findall(r'[a-z]+|[0-9]+|[^\s\w]',t)


def chunks(element):
    if element.tag==M+'oMath':
        yield 'math',math_text(element)
    elif element.tag==W+'t':
        yield 'prose',element.text or ''
    else:
        for child in element:yield from chunks(child)


def inspect(word, pdf):
    with ZipFile(word) as z: xml=ET.fromstring(z.read('word/document.xml'))
    words, pages=[],[]
    bypage=[]
    nred=0
    with pymupdf.open(pdf) as doc:
        for pg in doc:
            txt=pg.get_text()
            # Remove standalone page number from either end, without touching equation tags.
            txt=re.sub(r'^'+str(pg.number+1)+r'\s*\n','',txt, count=1)
            txt=re.sub(r'\n'+str(pg.number+1)+r'\s*$','',txt)
            to=tokenize(txt)
            words.extend(to); pages.extend([pg.number+1]*len(to))
            red=[]; bad=[]
            for block in pg.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    for span in line['spans']:
                        color=span['color']; rr,gg,bb=color>>16,(color>>8)&255,color&255
                        s=span['text'].strip()
                        if s and rr>150 and rr>gg+50 and rr>bb+50: red.append((s,span['bbox']))
                        if any(c in s for c in ('¿','\ufffd','\u25a1','\u2610')):bad.append((s,span['bbox']))
            print('page',pg.number+1,'red text spans',red,'suspect glyph spans',bad) if red or bad else None
            bypage.append((len(red),len(bad)))
            nred+=len(red)+len(bad)
    # Preserve mathematical order while separating adjacent text runs only at genuine formulae.
    items=[]
    for par in xml.iter(W+'p'):
        for typ,s in chunks(par):
            if typ=='prose' and items and items[-1][0]=='prose':items[-1]=('prose',items[-1][1]+s)
            else:items.append((typ,s))
        if items and items[-1][0]=='prose':items[-1]=('prose',items[-1][1]+' ')
    index={}
    for j in range(len(words)-2):index.setdefault(tuple(words[j:j+3]),[]).append(j)
    found,gaps=0,[]
    for j,(typ,txt) in enumerate(items):
        if typ!='math' or j==0 or j+1==len(items):continue
        ltype,l=items[j-1];rtype,r=items[j+1]
        if ltype!='prose' or rtype!='prose':continue
        left,right=tokenize(l)[-6:],tokenize(r)[:6]
        if len(left)<3 or len(right)<3:continue
        anchors=[]
        for lp in index.get(tuple(left[-3:]),[]):
            a=lp+3
            if words[a-len(left):a]!=left:continue
            for rp in index.get(tuple(right[:3]),[]):
                if a<=rp<=a+140 and words[rp:rp+len(right)]==right:anchors.append((a,rp))
        if len(anchors)!=1:continue
        found+=1
        a,b=anchors[0]
        if a==b:
            # Single Greek characters are lost by the ascii-token lexer. Report whole invisible
            # multi-token expressions, and all ASCII letters, which would otherwise be visible.
            if not tokenize(txt):continue
            gaps.append((pages[a],txt,l[-48:],r[:48]))
    print('all-page red/replacement counts:',list(enumerate(bypage,1)))
    print('distinct math spans bracketed by local prose:',found,'/',sum(t=='math' for t,_ in items))
    for e in gaps:print('MISSING-GAP',e)
    print('total possible whole-math omissions',len(gaps))
    return nred, gaps


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--word-dir',type=Path,default=BASE/'work/review_candidate');ap.add_argument('--render-dir',type=Path,default=BASE/'qa/review_render');args=ap.parse_args()
    for stem in ('01_Main_Manuscript','02_Supplementary_Material'):
        print('\n',stem);inspect(args.word_dir/(stem+'.docx'),args.render_dir/stem/(stem+'.pdf'))
