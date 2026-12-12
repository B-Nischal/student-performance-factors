from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'Student_Academic_Performance_Presentation.pptx'
W,H = 12192000,6858000
EMU=914400
slides=[]

def shape(id_, x,y,w,h, text='', size=1800, color='18324B', bold=False, fill=None, radius=False, align='l'):
    x,y,w,h=[int(v*EMU) for v in (x,y,w,h)]
    geom='roundRect' if radius else 'rect'
    sp=f'<p:sp><p:nvSpPr><p:cNvPr id="{id_}" name="Shape {id_}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm><a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>'
    sp+=f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else '<a:noFill/>'
    sp+='<a:ln><a:noFill/></a:ln></p:spPr>'
    if text:
        paras=[]
        for line in text.split('\n'):
            paras.append(f'<a:p><a:pPr algn="{ {"l":"l","c":"ctr","r":"r"}[align] }"/><a:r><a:rPr lang="en-US" sz="{size}" b="{1 if bold else 0}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="Aptos"/></a:rPr><a:t>{escape(line)}</a:t></a:r><a:endParaRPr lang="en-US"/></a:p>')
        sp+='<p:txBody><a:bodyPr wrap="square" lIns="100000" tIns="60000"/><a:lstStyle/>'+''.join(paras)+'</p:txBody>'
    return sp+'</p:sp>'

def slide(title, subtitle=None, bg='F5F7FA'):
    s=[shape(1,0,0,13.333,7.5,fill=bg)]
    s.append(shape(2,.65,.35,12,.55,title,2600,'18324B',True))
    s.append(shape(3,.65,1.04,12,.03,fill='2A9D8F'))
    if subtitle: s.append(shape(4,.65,1.15,12,.42,subtitle,1300,'607386'))
    slides.append(s); return s

# Cover
s=[shape(1,0,0,13.333,7.5,fill='102A43'), shape(2,.85,1.2,11.5,1.3,'STUDENT ACADEMIC\nPERFORMANCE',3400,'FFFFFF',True), shape(3,.9,3.0,10.8,.8,'How sleep, study time, attendance, and student context relate to exam scores',2000,'D8E6EF'), shape(4,.9,5.2,10,.5,'CSC 457  |  Data Analysis, Decision-Making and Data Visualization',1400,'75D2C4'), shape(5,.9,5.8,10,.45,'University of South Dakota  •  Fall 2026',1300,'C3D3DF'), shape(6,10.8,6.35,1.7,.55,'RESEARCH\nBRIEF',1150,'FFFFFF',True,'2A9D8F',True,'c')]; slides.append(s)

s=slide('The question','Do attendance and study time matter when other recorded factors are considered?')
s.append(shape(10,.8,2.0,5.55,2.05,'01  Predict\nHow accurately can recorded student factors predict exam scores?',1900,'18324B',True,'FFFFFF',True))
s.append(shape(11,6.95,2.0,5.55,2.05,'02  Interpret\nWhich factors does the fitted model rely on, and how do sleep, study, and attendance relate jointly?',1800,'18324B',True,'FFFFFF',True))
s.append(shape(12,.9,4.65,11.5,.8,'Dataset: 6,607 records  •  19 predictors  •  Exam scores 55–101',1800,'2A9D8F',True))
s.append(shape(13,.9,5.55,11.5,.65,'The dataset’s sampling process and record provenance were not independently verified.',1350,'607386'))

s=slide('Study design','A held-out test set evaluates prediction; focused OLS models describe associations.')
items=[('DATA','6,607 rows\n19 predictors'),('SPLIT','80% train\n20% test'),('PREPROCESS','Training medians/modes\nOne-hot + standardize'),('EVALUATE','MAE • RMSE • R²\nSeed 42')]
for i,(h,t) in enumerate(items):
    x=.75+i*3.15
    s.append(shape(20+i*2,x,2.3,2.7,.6,h,1500,'FFFFFF',True,'18324B',True,'c'))
    s.append(shape(21+i*2,x,3.05,2.7,1.35,t,1650,'18324B',False,'FFFFFF',True,'c'))
s.append(shape(30,.9,5.15,11.6,.75,'Target handling: the single score of 101 was clipped to 100; this choice was not tested for sensitivity.',1400,'9B5C21',True,'FFF2DD',True))

s=slide('Finding 1  |  Attendance and study time lead','Grouped permutation importance: test-set R² drop when one original predictor is shuffled.')
bars=[('Attendance',.753),('Study hours',.449),('Access to resources',.069),('Previous scores',.069),('Parental involvement',.067),('Tutoring sessions',.048),('Sleep hours',0.0)]
for i,(lab,val) in enumerate(bars):
    y=1.8+i*.57
    s.append(shape(40+i*3,.9,y,2.2,.38,lab,1300,'18324B'))
    s.append(shape(41+i*3,3.15,y+.04,7.5*val/.753,.28,fill='2A9D8F' if i<2 else '83BDB5'))
    s.append(shape(42+i*3,10.9,y,1.2,.35,f'{val:.3f}',1300,'18324B',True))
s.append(shape(70,.9,6.05,11.6,.55,'Sleep’s importance was effectively zero. Importance reflects model reliance, not a causal effect.',1350,'607386'))

s=slide('Finding 2  |  Study and attendance remain positive','Joint OLS with sleep, study hours, and attendance; coefficients are score points.')
for i,(lab,val,desc) in enumerate([('Study hours','+0.289','per additional recorded hour'),('Attendance','+0.198','per percentage point'),('Sleep hours','−0.047','95% CI [−0.101, 0.006]; p = 0.084')]):
    x=.85+i*4.05
    s.append(shape(80+i*3,x,2.05,3.55,.55,lab,1550,'607386',True))
    s.append(shape(81+i*3,x,2.75,3.55,.85,val,3000,'2A9D8F' if i<2 else '9B5C21',True))
    s.append(shape(82+i*3,x,3.75,3.55,1.15,desc,1450,'18324B',False,'FFFFFF',True,'c'))
s.append(shape(90,.95,5.35,11.3,.65,'A 10-point attendance difference corresponds to about 1.98 predicted score points in this model.',1550,'18324B',True,'E5F4F1',True))
s.append(shape(91,.95,6.12,11.3,.42,'These models adjust for the other two focal predictors, not the remaining 16 predictors.',1250,'607386'))

s=slide('Prediction  |  The best model is only marginally better','Held-out test metrics. Lower MAE/RMSE and higher R² indicate better prediction.')
for i,(lab,mae,rmse,r2) in enumerate([('Linear regression','0.4523','1.8044','0.7697'),('Constrained ensemble','0.4479','1.8025','0.7701'),('Published paper ensemble*','0.4430','1.7981','0.7716')]):
    y=2.05+i*1.12
    s.append(shape(100+i*4,.9,y,4.0,.72,lab,1550,'18324B',True,'FFFFFF',True))
    s.append(shape(101+i*4,5.05,y,2.1,.72,'MAE  '+mae,1400,'18324B',False,'FFFFFF',True))
    s.append(shape(102+i*4,7.25,y,2.35,.72,'RMSE  '+rmse,1400,'18324B',False,'FFFFFF',True))
    s.append(shape(103+i*4,9.7,y,2.25,.72,'R²  '+r2,1400,'18324B',False,'E5F4F1',True))
s.append(shape(120,.95,5.85,11.4,.62,'*Published benchmark uses a different evaluation setup; treat it as context, not a like-for-like comparison.',1300,'607386'))

s=slide('Takeaways and limits','What this analysis supports—and what it cannot establish.')
s.append(shape(130,.9,1.8,5.5,.58,'WHAT WE FOUND',1500,'FFFFFF',True,'18324B',True,'c'))
s.append(shape(131,1.0,2.55,5.45,2.4,'• Attendance and study time had the highest permutation importance.\n• Both showed positive adjusted associations in the focused model.\n• Sleep’s adjusted association was uncertain.',1550,'18324B',False,'FFFFFF',True))
s.append(shape(132,6.85,1.8,5.5,.58,'READ WITH CAUTION',1500,'FFFFFF',True,'9B5C21',True,'c'))
s.append(shape(133,6.95,2.55,5.45,2.4,'• One random split; results may vary.\n• Score clipping and dataset provenance need validation.\n• Predictive importance and association are not causal effects.',1550,'18324B',False,'FFF7E9',True))
s.append(shape(134,.95,5.55,11.4,.68,'Next: repeated validation, robustness to the 101 score, richer covariate adjustment, and external validation.',1450,'2A9D8F',True))

def xml_slide(shapes):
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'+
    '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="0" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'+''.join(shapes)+'</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')

OUT.parent.mkdir(parents=True, exist_ok=True)
with ZipFile(OUT,'w',ZIP_DEFLATED) as z:
    z.writestr('[Content_Types].xml','<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'+''.join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' for i in range(1,len(slides)+1))+'</Types>')
    z.writestr('_rels/.rels','<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/></Relationships>')
    z.writestr('ppt/presentation.xml','<?xml version="1.0" encoding="UTF-8"?><p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst><p:sldIdLst>'+''.join(f'<p:sldId id="{255+i}" r:id="rId{i+2}"/>' for i in range(len(slides)))+'</p:sldIdLst><p:sldSz cx="12192000" cy="6858000" type="wide"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
    z.writestr('ppt/_rels/presentation.xml.rels','<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'+''.join(f'<Relationship Id="rId{i+2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i+1}.xml"/>' for i in range(len(slides)))+'</Relationships>')
    z.writestr('ppt/slideMasters/slideMaster1.xml','<?xml version="1.0" encoding="UTF-8"?><p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="0" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMap accent1="2A9D8F" accent2="18324B" accent3="607386" accent4="83BDB5" accent5="9B5C21" accent6="E5F4F1" bg1="FFFFFF" bg2="F5F7FA" tx1="18324B" tx2="607386" hlink="0000FF" folHlink="800080"/><p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst></p:sldMaster>')
    z.writestr('ppt/slideMasters/_rels/slideMaster1.xml.rels','<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>')
    z.writestr('ppt/slideLayouts/slideLayout1.xml','<?xml version="1.0" encoding="UTF-8"?><p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="0" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
    z.writestr('ppt/slideLayouts/_rels/slideLayout1.xml.rels','<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/></Relationships>')
    for i,s in enumerate(slides,1):
        z.writestr(f'ppt/slides/slide{i}.xml',xml_slide(s))
        z.writestr(f'ppt/slides/_rels/slide{i}.xml.rels','<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/></Relationships>')
print(OUT)
