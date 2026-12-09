"""Audit raw and transformed TeX against delivered OMML, without editing the documents."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
NS = {'m':'http://schemas.openxmlformats.org/officeDocument/2006/math',
      'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
M = '{' + NS['m'] + '}'
W = '{' + NS['w'] + '}'
FORMULA = re.compile(r'\\\((.*?)\\\)|\\\[(.*?)\\\]|(?<!\\)\$(.+?)(?<!\\)\$|'
                     r'\\begin\{(equation\*?|align\*?)\}(.*?)\\end\{\4\}', re.S)
NUM = re.compile(r'\\label\{([^}]+)\}')


def key(element):
    # Ignore only Word typography/style inherited from the paragraph. Preserve OMML
    # script and operator kind, dimensions, child order, character and sub/sup structure.
    if element.tag == W+'rPr' or element.tag == M+'ctrlPr':
        return None
    attrs = tuple(sorted((k,v) for k,v in element.attrib.items()
                         if k.startswith(M) or k == W+'val'))
    kids = tuple(v for x in element for v in [key(x)] if v is not None)
    return str(element.tag).split('}')[-1], attrs, (element.text or '').strip(), kids


def signature(element):
    return sha256(repr(key(element)).encode()).hexdigest()


def math_text(e):
    return ''.join(x.text or '' for x in e.iter(M+'t'))


def physical_checks(stem,xml):
    if stem=='main':
        table=next(xml.iter(W+'tbl'))
        numbers = [[ ''.join(x.text or '' for x in c.iter(W+'t')) for c in row.findall(W+'tc')][-2:]
                   for row in table.findall(W+'tr')[1:]]
        assert numbers==[['0.77777778','2.13312469'],['1.86010026','3.25916369'],
                        ['1.48901496','2.87306291']], numbers
        text=' '.join(x.text or '' for x in xml.iter(W+'t'))
        assert 'Now average over the random branching times and ordered pairs.' in text
        print('reactive-marginal to averaged-pair transition and finite-state table rows present')
    else:
        matrix=next(xml.iter(M+'m'))
        cases=[[math_text(c) for c in row.findall(M+'e')] for row in matrix.findall(M+'mr')]
        assert cases==[['Θ(1),','γ>1,'],['Θ(logL),','γ=1,'],['Θ(L1−γ),','0<γ<1.']],cases
        ds=[e for p in xml.iter(M+'oMathPara') for e in p.iter(M+'oMath')]
        rare=next(e for e in ds if 'Sa,c(η−Qp,a(u))' in math_text(e))
        frac=next(rare.iter(M+'f'))
        assert math_text(frac.find(M+'den'))=='w(1−w)'
        num=frac.find(M+'num')
        assert 'Sa,c(η−Qp,a(u))−w' in math_text(num)
        assert any(math_text(x)=='2' for x in num.iter(M+'sup'))
        cov=next(e for e in ds if math_text(e).startswith('Cov(r2K'))
        assert any(math_text(x)=='2K' for x in cov.iter(M+'sup'))
        conditional=next(e for e in ds if math_text(e).startswith('Var(w∣K=k)'))
        assert any(math_text(x)=='w(1−w)' for x in conditional.iter(M+'den'))
        print('S5 case matrix:',cases,'; conditional variance, uncentered covariance and rare-integrand fraction verified')


def modern_fonts(s):
    # The source uses three old TeX font declarations. Each declaration lasts to its
    # group's end. Transcribe the formatting without reusing the Word preprocessing code.
    # A mixed font/math condition in the extinction display requires upright words only.
    s = s.replace(r'P_{\rm miss\mid E_{\rm pre}}', r'P_{\mathrm{miss}\mid E_{\mathrm{pre}}}')
    for match in reversed(list(re.finditer(r'\{\\(rm|bf|cal)(?![A-Za-z])\s*',s))):
        a, b = match.span()
        d, j = 1, b
        while d:
            if s[j] == '{' and s[j-1] != '\\': d += 1
            if s[j] == '}' and s[j-1] != '\\': d -= 1
            j += 1
        m = {'rm':'mathrm','bf':'mathbf','cal':'mathcal'}[match.group(1)]
        s = s[:a]+'{\\'+m+'{'+s[b:j-1]+'}}'+s[j:]
    return s


def read_tex(path, raw=False, prefix=''):
    src = path.read_text(encoding='utf-8').split(r'\begin{document}',1)[-1]
    # Preserve line numbers relative to begin{document}, excluding escaped percent signs.
    src = re.sub(r'(?<!\\)%[^\r\n]*','',src)
    out, number = [], 0
    for m in FORMULA.finditer(src):
        line = src.count('\n',0,m.start())+1
        i, ds, dollar, env, body = m.groups()
        if env:
            if env == 'align*':
                out.append((line, True, r'\begin{aligned}'+body+r'\end{aligned}'))
                continue
            parts = re.split(r'\\\\',body) if env == 'align' else [body]
            for part in parts:
                if env in ('equation','align'):
                    number += 1
                    assert NUM.search(part), f'Unlabeled numbered {line}'
                    part = NUM.sub('',part).strip()+r'\qquad\mathrm{('+prefix+str(number)+')}'
                if env == 'align': part = part.replace('&','')
                out.append((line,True,part))
        else:
            out.append((line,ds is not None,i if i is not None else ds if ds is not None else dollar))
    if raw:
        out = [(ln,disp,modern_fonts(x)) for ln,disp,x in out]
    return out


def aligned_rows(entries):
    # A valid layout-only repair splits a displayed align block into native paragraphs.
    out=[]
    for ln,display,expr in entries:
        m=re.fullmatch(r'\s*\\begin\{aligned\}(.*?)\\end\{aligned\}\s*',expr,re.S)
        if display and m:
            out.extend((ln,True,row.replace('&','').strip()) for row in re.split(r'\\\\',m[1]))
        else:out.append((ln,display,expr))
    return out


def read_xml(blob):
    with ZipFile(BytesIO(blob)) as f:
        return ET.fromstring(f.read('word/document.xml'))


def independent_conversion(pandoc, entries):
    # Rebuild every mathematical span in a separate, indexed paragraph. Thus the
    # independently counted spans cannot disappear in a figure/table/paragraph filter.
    pieces = [r'\documentclass{article}',r'\usepackage{amsmath,amssymb}',r'\begin{document}']
    for j, (_,display,expr) in enumerate(entries):
        op,cl = (r'\[',r'\]') if display else (r'\(',r'\)')
        pieces.extend(['',f'KMARK{j:05d}',op+expr+cl,''])
    pieces.append(r'\end{document}')
    cmd = subprocess.run([pandoc,'-f','latex','-t','docx','-o','-'],
                         input='\n'.join(pieces).encode(),capture_output=True,check=True)
    xml = read_xml(cmd.stdout)
    result = {}
    last = None
    for para in xml.iter(W+'p'):
        text = ''.join(t.text or '' for t in para.iter(W+'t'))
        idx = re.search(r'KMARK(\d+)',text)
        if idx: last = int(idx.group(1))
        for eq in para.iter(M+'oMath'):
            assert last is not None and last not in result
            result[last] = signature(eq)
    return result, cmd.stderr.decode(errors='replace')


def audit(pandoc, stem, word_path):
    tex = BASE/'work/word_source'
    raws = read_tex(tex/(stem+'.tex'),True,'S' if stem=='supplement' else '')
    cleaned = read_tex(tex/(stem+'_word.tex'))
    if len(aligned_rows(raws)) == len(cleaned) and len(raws) != len(cleaned):
        print(stem,'normalizing two multirow source displays into their separate mathematical rows')
        raws=aligned_rows(raws)
    elif any(r'\begin{gathered}' in v[2] for v in cleaned) and not any(r'\begin{gathered}' in v[2] for v in raws):
        print(stem,'normalizing alignment anchors in the two multirow source displays; every source row retained')
        raws=[(ln,d,v.replace('{aligned}','{gathered}').replace('&','') if r'\begin{aligned}' in v else v) for ln,d,v in raws]
    direct, raw_warn = independent_conversion(pandoc,raws)
    indexed, clean_warn = independent_conversion(pandoc,cleaned)
    blob = word_path.read_bytes()
    xml = read_xml(blob)
    oms = list(xml.iter(M+'oMath'))
    stray = [t.text for e in oms for t in e.iter(M+'t') if t.text and '&' in t.text]
    actual = Counter(signature(e) for e in oms)
    counter_raw = Counter(direct.values()); counter_clean = Counter(indexed.values())
    print('\n',stem,word_path.name,'sha256',sha256(blob).hexdigest())
    print('raw inline / display:',sum(not r[1] for r in raws),sum(r[1] for r in raws),
          '; conversion input inline / display:',sum(not r[1] for r in cleaned),sum(r[1] for r in cleaned),
          '; native math:',len(oms),'; native display parents:',len(list(xml.iter(M+'oMathPara'))))
    omissions = []
    for label,entries,ref,counts in [('raw',raws,direct,counter_raw),('prepared',cleaned,indexed,counter_clean)]:
        diff = counts-actual
        extra = actual-counts
        print(label,'missing/added/source-fallback counts:',sum(diff.values()),sum(extra.values()),len(entries)-len(ref))
        for j,entry in enumerate(entries):
            if j not in ref or ref[j] in diff:
                print(' DIFFERENCE',label,j,entry[0],re.sub(r'\s+',' ',entry[2])[:220])
                omissions.append(j)
    if raw_warn or clean_warn: print('WARNINGS',raw_warn[:800],clean_warn[:800])
    prepared_seq = [indexed.get(j) for j in range(len(cleaned))]
    actual_seq = [signature(e) for e in oms]
    print('transformed-source order exactly matches document XML:', prepared_seq == actual_seq)
    if prepared_seq != actual_seq:
        from difflib import SequenceMatcher
        print('structural reorder blocks', [v for v in SequenceMatcher(None,prepared_seq,actual_seq,autojunk=False).get_opcodes() if v[0]!='equal'][:20])
    bytag = []; structural = defaultdict(int)
    for e in oms:
        t = ''.join(x.text or '' for x in e.iter(M+'t'))
        found = re.search(r'\((S?\d+)\)\s*$',t)
        if found and (found[1].startswith('S') == (stem=='supplement')): bytag.append(found[1])
        for x in e.iter():
            if x.tag in {M+s for s in ('f','sSub','sSup','sSubSup','limLow','nary','eqArr','m','rad','acc')}:
                structural[x.tag.rsplit('}',1)[-1]] += 1
    print('independently identified terminal numbers',bytag)
    print('native OMML structures:',dict(sorted(structural.items())))
    print('literal alignment markers in mathematical text:',stray)
    physical_checks(stem,xml)
    total_tags=13 if stem=='main' else 10
    assert bytag==[('' if stem=='main' else 'S')+str(i) for i in range(1,total_tags+1)]
    return (not omissions and not stray and counter_raw==actual and counter_clean==actual and prepared_seq==actual_seq and not raw_warn and not clean_warn)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--word-dir',type=Path,default=BASE/'work/draft_word')
    args=ap.parse_args()
    exe=shutil.which('pandoc') or 'C:/Users/Administrator/AppData/Local/Programs/Python/Python312/Lib/site-packages/pypandoc/files/pandoc.exe'
    status=[audit(exe,s,args.word_dir/n) for s,n in [('main','01_Main_Manuscript.docx'),('supplement','02_Supplementary_Material.docx')]]
    raise SystemExit(0 if all(status) else 1)
