"""Two-page research report, based on v3's visual design. No diagnostic claims.

All tiers, decisions, conclusion and rule trace come from reasoning.py.
"""
from io import BytesIO
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from .reasoning import BAND_NOTE, OPERATING_POINT, STRONG_BAND

W, H = A4
M = 36
CW = W - 2*M
NAVY = colors.HexColor('#103B55')
GRAY = colors.HexColor('#405364')
PALE = colors.HexColor('#F0F5F8')
TIER_COLORS = {'AI-flagged': colors.HexColor('#BB4055'),
               'Requires review': colors.HexColor('#A86B13'),
               'Not flagged': colors.HexColor('#287C71')}


def create_pdf(result, clinical_info=None):
    r = result['report']
    q = result['reasoning']
    if q['request_new_image']:
        raise ValueError('No analysis report for an invalid or unconfirmed image.')
    clinical_info = clinical_info or {}
    buf = BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.setTitle('MedVision AI - research imaging analysis')

    def text(x, y, value, size=9, bold=False, color=NAVY):
        c.setFillColor(color)
        c.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
        c.drawString(x, y, str(value))

    def paragraph(value, x, top, width, size=9, color=GRAY, draw=True):
        # Escape untrusted filename/clinical text before ReportLab markup parsing.
        p = Paragraph(escape(str(value)), ParagraphStyle('p', fontSize=size,
                      leading=size*1.23, textColor=color, fontName='Helvetica'))
        _, h = p.wrap(width, H)
        if draw:
            p.drawOn(c, x, top-h)
        return h

    def box(x, y, width, height, fill=PALE):
        c.setFillColor(fill)
        c.roundRect(x, y, width, height, 6, stroke=0, fill=1)

    def heading(value, top):
        text(M, top-11, value, 11, True)
        return top-21

    def header(page, subtitle):
        c.setFillColor(NAVY)
        c.rect(0, H-70, W, 70, stroke=0, fill=1)
        text(M, H-29, 'MedVision AI', 21, True, colors.white)
        text(M, H-49, subtitle, 10, False, colors.white)
        paragraph('PAGE '+str(page)+' / 2 | '+r['filename'][:75]+' | '+r['timestamp'],
                  W-220, H-19, 184, 8, colors.white)
        c.setStrokeColor(colors.HexColor('#CBD5DF'))
        c.line(M, 35, W-M, 35)
        text(M, 22, 'Educational research prototype | Not clinically validated | Not a diagnosis', 7, False, GRAY)
        text(W-M-32, 22, f'{page} / 2', 7, False, GRAY)
        return H-84

    y = header(1, 'Chest X-ray analysis - summary')
    warning = ('Research prototype. Scores are not probabilities or confidence values. '
               'Do not use for medical decisions. '+BAND_NOTE)
    h = paragraph(warning, M+8, y-6, CW-16, 8, draw=False)+12
    box(M, y-h, CW, h, colors.HexColor('#FFF3D9'))
    paragraph(warning, M+8, y-6, CW-16, 8)
    y -= h+12
    card_w = (CW-16)/3
    descriptions = [('AI-flagged', len(q['strong']), f'{STRONG_BAND:.2f}+ experimental band'),
                    ('Requires review',len(q['borderline']), '0.50 to below 0.60'),
                    ('Not flagged',len(q['below']), 'Below 0.50; not normality')]
    for i,(name,count,note) in enumerate(descriptions):
        x = M+i*(card_w+8)
        box(x,y-46,card_w,46)
        text(x+8,y-20,count,18,True,TIER_COLORS[name])
        text(x+34,y-17,name,9,True)
        paragraph(note,x+34,y-22,card_w-40,7.5)
    y -= 57
    text(M,y,f"{len(q['strong'])+len(q['borderline'])} findings at/above the 0.50 operating point.",8,False,GRAY)
    y -= 13
    y = heading('IMAGING EVIDENCE',y)
    images = [('Model input (224 x 224)',result['image'].model_view)]
    images += [('Grad-CAM: '+n.replace('_',' '), img) for n,img in q['heatmaps'].items()]
    cell = CW/len(images)
    size = min(150,cell-12)
    for i,(label,img) in enumerate(images):
        x = M+i*cell+(cell-size)/2
        c.drawImage(ImageReader(img),x,y-size,size,size,mask='auto')
        paragraph(label,x,y-size-4,size,7.7)
    y -= size+27
    y -= paragraph('Grad-CAM shows model influence, not validated lesion location. '
                   + ('No heatmap selected or available. ' if not q['heatmaps'] else '')
                   + ('Unavailable: '+', '.join(q['failed'])+'. ' if q['failed'] else '')
                   + ('Cap skipped: '+', '.join(q['skipped'])+'.' if q['skipped'] else ''),M,y,CW,8)+6
    y = heading('STRUCTURED AI IMPRESSION',y)
    for tier in TIER_COLORS:
        text(M,y-9,tier,8.5,True,TIER_COLORS[tier])
        # Compact, wrapped tier chips; exact scores are retained on page 2.
        x = M+105
        row_y = y
        entries = [(n.replace('_',' '),s) for n,s,t in q['tiers'] if t==tier]
        if not entries:
            text(x,row_y-9,'None',8,False,GRAY)
        for n,s in entries:
            label = f'{n} {s:.4f}'
            width = c.stringWidth(label,'Helvetica',7.5)+12
            if x+width > W-M:
                x = M+105
                row_y -= 15
            c.setStrokeColor(TIER_COLORS[tier])
            c.setFillColor(PALE)
            c.roundRect(x,row_y-12,width,12,5,stroke=1,fill=1)
            text(x+6,row_y-8.5,label,7.5,False,GRAY)
            x += width+5
        y = row_y-19
    y = heading('CONCLUSION',y)
    y -= paragraph(q['conclusion'],M,y,CW,9)+9
    # Metadata is supplied by the user and does not feed the reasoning engine.
    half=(CW-8)/2
    clinical=' | '.join(label+': '+str(clinical_info.get(key) or 'Not provided')[:120]
                        for key,label in [('indication','Indication'),('history','History'),('prior_studies','Prior studies')])
    review='AI-only analysis. Not reviewed by a radiologist. Clinical interpretation requires qualified review.'
    h=max(paragraph(clinical,M+8,y-24,half-16,8,draw=False),
          paragraph(review,M+half+16,y-24,half-16,8,draw=False))+30
    for x,label,value in [(M,'CLINICAL INFORMATION (OPTIONAL)',clinical),(M+half+8,'REVIEW STATUS',review)]:
        box(x,y-h,half,h)
        text(x+8,y-14,label,8,True)
        paragraph(value,x+8,y-22,half-16,8)
    if y-h < 40:
        raise ValueError('Summary content exceeds page layout.')
    c.showPage()

    y = header(2,'Chest X-ray analysis - technical evidence')
    y = heading('ALL FINDINGS, RANKED BY MODEL SCORE',y)
    y -= paragraph('Dashed line = checkpoint operating point 0.50. The 0.60 split is an experimental display band.',M,y,CW,8)+5
    row_h = 14
    bar_x=M+123; bar_w=200
    box(M,y-16,CW,16,NAVY)
    for x,label in [(M+5,'FINDING'),(bar_x,'MODEL SCORE'),(M+333,'SCORE'),(M+395,'STATUS')]:
        text(x,y-11,label,7.7,True,colors.white)
    y -= 16
    bar_top=y
    for i,(n,s,tier) in enumerate(q['tiers']):
        if i%2==0:
            c.setFillColor(PALE); c.rect(M,y-row_h,CW,row_h,stroke=0,fill=1)
        text(M+5,y-10,n.replace('_',' '),8)
        c.setFillColor(colors.HexColor('#D9E3EC'));c.roundRect(bar_x,y-10,bar_w,5,2,stroke=0,fill=1)
        if s>0:
            c.setFillColor(TIER_COLORS[tier]);c.roundRect(bar_x,y-10,max(.2,s*bar_w),5,1,stroke=0,fill=1)
        text(M+333,y-10,f'{s:.4f}',8,True)
        text(M+395,y-10,tier,8,True,TIER_COLORS[tier])
        y -= row_h
    c.setStrokeColor(NAVY); c.setDash(2,2)
    threshold_x=bar_x+OPERATING_POINT*bar_w
    c.line(threshold_x,bar_top,threshold_x,y);c.setDash()
    y -= 5
    y = heading('HOW TO READ THESE NUMBERS',y)
    y -= paragraph('Scores are neither probabilities nor confidence values. Distance from 0.50 is not validated as reliability. '
                   'The 0.60 band and count rule are experimental. A low score does not exclude disease. '
                   'Grad-CAM is attribution, not lesion localization.',M,y,CW,8)+7
    y = heading('REASONING TRACE - FORWARD CHAINING',y)
    # Two columns retain the full ordered trace. Reading order: left, then right.
    events=q['trace']; split=(len(events)+1)//2; columns=[events[:split],events[split:]]
    col=(CW-24)/2
    def trace_height(lines, size):
        return sum(paragraph(f'{i}. {line}',0,0,col,size,draw=False)+2 for i,line in enumerate(lines,1))
    size=7.5
    available=y-112
    while max(trace_height(lines,size) for lines in columns)+14 > available and size>6:
        size-=.25
    h=max(trace_height(lines,size) for lines in columns)+14
    if h>available:
        raise ValueError('Reasoning trace exceeds the two-page layout.')
    box(M,y-h,CW,h)
    offset=0
    for j,lines in enumerate(columns):
        x=M+8+j*(col+8); top=y-7
        for i,line in enumerate(lines,offset+1):
            top-=paragraph(f'{i}. {line}',x,top,col,size)+2
        offset+=len(lines)
    y -= h+6
    y = heading('METHOD AND PROVENANCE',y)
    paragraph('TorchXRayVision DenseNet121, densenet121-res224-nih; pretrained NIH weights reused, not trained here. '
              '224 x 224 grayscale normalized input. Grad-CAM on raw class logits. '
              'Knowledge-based, goal-based agent: propositional rules and forward chaining. '
              'AI-only; not reviewed by a radiologist.',M,y,CW,8)
    c.showPage(); c.save()
    return buf.getvalue()
