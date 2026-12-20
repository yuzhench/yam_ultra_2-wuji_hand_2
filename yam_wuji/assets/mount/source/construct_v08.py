from pathlib import Path
import cadquery as cq
import numpy as np
import math,json
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'generated';OUT.mkdir(exist_ok=True)
def cyl(r,z,h,x=0,y=0):return cq.Solid.makeCylinder(r,h,cq.Vector(x,y,z))
def block(z,h):return cq.Workplane('XY').workplane(offset=z).rect(80,80).extrude(h).edges('|Z').fillet(8).val()
def nut(x,y,z,af,h,hole):return cq.Workplane('XY').workplane(offset=z).center(x,y).polygon(6,af/math.cos(math.pi/6)).extrude(h).val().cut(cyl(hole,z-.1,h+.2,x,y))
def nut_entry(x,y,z,af):
 return cq.Workplane('XY').workplane(offset=z-.01).center(x,y).polygon(6,(af+1.02)/math.cos(math.pi/6)).workplane(offset=.51).polygon(6,af/math.cos(math.pi/6)).loft().val()
def slot(x,y,z,af,h):
 s=1 if x>0 else -1
 return cq.Workplane('XY').workplane(offset=z).center(x+s*15,y).rect(30,af).extrude(h).val()
def prism(w,z,h):return cq.Solid.extrudeLinear(w.translate((0,0,z)),[],cq.Vector(0,0,h))
p=cq.importers.importStep(str(ROOT/'wuji-hand2-description-adapter-flange_hand2_2_step.STEP')).val();b=p.BoundingBox()
p=p.translate((-(b.xmin+b.xmax)/2,-(b.ymin+b.ymax)/2,-b.zmin))
w=max(cq.Workplane('XY').add(p).section(2.5).wires().vals(),key=lambda a:a.Length()).translate((0,0,-2.5))
seat=19.8;X=p.translate((0,0,seat))
ad=cq.importers.importStep(str(ROOT/'Wuji_right_adapter_aligned_reference.step')).val().translate((0,0,10))
base=block(0,9).fuse(cyl(32,-10,10).cut(cyl(28.8,-10.1,10.2))).cut(cyl(18,-11,21))
cap=block(9,16).cut(prism(w.offset2D(.3,'arc')[0],seat,12))
cap=cap.cut(cq.Workplane('XY').workplane(offset=8.9).rect(16,28).extrude(25).edges('|Z').fillet(3).val())
# Six axial housing holes: candidate DM-J4310-2EC V1.1 drawing, PCD 50.
mount=[];join=[];hand=[];nuts=[];checks=[]
for a in [30,90,150,210,270,330]:
 x,y=25*math.cos(math.radians(a)),25*math.sin(math.radians(a))
 base=base.cut(cyl(1.7,-.1,9.2,x,y)).cut(cyl(2.9,3.8,5.3,x,y))
 mount.append(cyl(1.5,-4.2,8,x,y).fuse(cyl(2.75,3.8,3,x,y)))
# Four outer connecting bolts, installed after the two subassemblies are ready.
for x in [-32,32]:
 for y in [-32,32]:
  base=base.cut(cyl(2.75,-.1,9.2,x,y)).cut(nut(x,y,-.1,8.8,5.3,0.01)).cut(nut_entry(x,y,0,8.8))
  cap=cap.cut(cyl(2.75,8.9,16.2,x,y)).cut(cyl(4.55,20,5.1,x,y))
  join.append(cyl(2.5,0,20,x,y).fuse(cyl(4.25,20,5,x,y)))
  nuts.append(nut(x,y,1.2,8,4,2.55))
# M6 nuts load from cap underside on the bench; lower base clears nut and bolt tip.
for x in [-20.152543,20.152543]:
 for y in [-20.152467,20.152467]:
  cap=cap.cut(cyl(3.3,8.9,17,x,y)).cut(nut(x,y,8.9,11,6.3,.01)).cut(nut_entry(x,y,9,11))
  base=base.cut(cyl(6.7,8,1.1,x,y)).cut(cyl(3.4,5.2,3.9,x,y))
  hand.append(cyl(3,5.8,16,x,y).fuse(cyl(5,21.8,6,x,y)))
  nuts.append(nut(x,y,10.2,10,5,3.05))

# v0.8: four integrated standoffs raise the cap, leaving a real 5 mm interface gap.
STANDOFF_HEIGHT=5.0
for x in [-32,32]:
 for y in [-32,32]:
  # Slightly wider tapered root; overlaps the original base by 0.1 mm.
  post=cq.Solid.makeCone(7.5,7,1.1,cq.Vector(x,y,8.9)).fuse(cyl(7,10,4,x,y))
  base=base.fuse(post).cut(cyl(2.75,5.2,9,x,y))
cap=cap.translate((0,0,STANDOFF_HEIGHT))
X=X.translate((0,0,STANDOFF_HEIGHT))
ad=ad.translate((0,0,STANDOFF_HEIGHT))
hand=[s.translate((0,0,STANDOFF_HEIGHT)) for s in hand]
nuts=nuts[:4]+[s.translate((0,0,STANDOFF_HEIGHT)) for s in nuts[4:]]
join=[]
for x in [-32,32]:
 for y in [-32,32]:
  join.append(cyl(2.5,0,25,x,y).fuse(cyl(4.25,25,5,x,y)))
