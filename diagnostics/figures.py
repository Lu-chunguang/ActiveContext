"""Regenerate the two paper figures from the archived CSVs."""
import csv
from argparse import ArgumentParser
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def rows(name):
    with (root/name).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
contrasts=rows('passive_match/results/comparison.csv')[:4]
gates=rows('diagnostics/event_means.csv')
import math
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas
from pathlib import Path
ink='#121B23';accent='#1B5275';second='#586370';grid='#CBD3D9';light='#EFF3F6'
def draw(c,kind,x0,bottom,width):
    w=492
    c.saveState(); c.translate(x0,bottom); c.scale(width/w,width/w)
    def t(x,y,s,fs=10,col=ink,align='l',bf=0):
        c.setFillColor(HexColor(col));c.setFont('Helvetica-Bold' if bf else 'Helvetica',fs)
        {'l':c.drawString,'c':c.drawCentredString,'r':c.drawRightString}[align](x,y,str(s))
    def line(x,y,X,Y,col=grid,sw=.45,dash=None):
        c.setLineWidth(sw);c.setStrokeColor(HexColor(col))
        c.setDash(dash or []);c.line(x,y,X,Y);c.setDash()
    def dot(x,y,r,col,square=False):
        c.setFillColor(HexColor(col))
        if square:c.rect(x-r,y-r,2*r,2*r,stroke=0,fill=1)
        else:c.circle(x,y,r,stroke=0,fill=1)
    if kind=='matched':
        X=lambda a:240+114*a
        t(1,132,'Condition',10,second,'l',1)
        t(240,132,'Change in MAE (ms)',10,second,'c',1)
        t(490,132,'Estimate and 95% interval',10,second,'r',1)
        for a in [-.8,-.4,0,.4,.8]:
            line(X(a),30,X(a),123,grid if a else second,.45 if a else .95)
            t(X(a),18,f'{a:g}'.replace('-','−'),9,second,'c')
        for j,(r,label) in enumerate(zip(contrasts,['All forecasts','Shared delays','Independent delays','First four after loss'])):
            Y=111-j*23
            u,a,b=[float(r[k]) for k in ['delta','ci_lo','ci_hi']];co=accent if u>0 else second
            t(1,Y-3,label,10.8,ink,'l',j==0);line(X(a),Y,X(b),Y,co,1.7)
            for p in (a,b):line(X(p),Y-3,X(p),Y+3,co,1.2)
            dot(X(u),Y,3.35,co,u<0)
            t(490,Y-3,(f'{u:+.3f}   [{a:.3f}, {b:.3f}]').replace('-','−'),10.2,ink,'r',j==0)
        t(234,1,'Probes hurt',9.1,second,'r');t(246,1,'Probes help',9.1,accent,'l',1)
    else:
        X=lambda a:34+36.8*(a+4)
        Y=lambda b:29+125*b
        for v in [0,.2,.4,.6,.8,1]:
            line(34,Y(v),476,Y(v));t(26,Y(v)-3,f'{v:g}',9.6,second,'r')
        for v in range(-4,9):t(X(v),16,str(v).replace('-','−'),9.6,second,'c',v==0)
        line(X(0),Y(0),X(0),Y(1),second,.9,[3,2])
        t(6,165,'Mean probe weight',10,ink,'l',1)
        t(255,1,'Round relative to the change in delay sharing',10,second,'c')
        for j,(k,lab,co,lx) in enumerate([('loss','Sharing ends',accent,235),('return','Sharing resumes',second,360)]):
            line(lx,168,lx+20,168,co,1.7,[4,2] if j else None);dot(lx+10,168,2.7,co,j);t(lx+26,165,lab,10.4,co,'l',1)
            xy=[(X(int(u['offset'])),Y(float(u['gate']))) for u in gates if u['event']==k]
            for p,q in zip(xy,xy[1:]):line(*p,*q,co,1.65,[4,2] if j else None)
            for p in xy:dot(*p,2.7,co,j==1)
        t(X(0)+7,Y(.759)+5,'0.759',9.8,accent,'l',1)
        t(X(3),Y(.278)-14,'0.278',9.8,accent,'c',1)
    c.restoreState()
G={'matched':(145,'Figure 1.  Change in mean absolute error when the same GRU receives probe measurements.','Positive values favor probes. Intervals resample 16 paired libraries. The last row covers 192 forecasts within the independent period. This is a post hoc comparison.'),'event':(178,'Figure 2.  A probe can lose relevance before the learned weight declines.','Each point averages the three models’ weights across 48 events from the same 16 libraries. Round zero marks the first request under the new condition. Event alignment is retrospective.')}

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=root/'runs/figures')
    output=cli.parse_args().output
    output.mkdir(parents=True,exist_ok=False)
    for n,k in enumerate(G,1):
        h,title,desc=G[k]
        c=Canvas(str(output/f'figure_{n}.pdf'),pagesize=(516,h+23))
        c.setTitle(title)
        draw(c,k,12,11,492)
        c.showPage()
        c.save()
        print(title,desc)
