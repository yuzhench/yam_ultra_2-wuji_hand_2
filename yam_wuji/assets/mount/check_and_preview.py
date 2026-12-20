from pathlib import Path
import cadquery as cq, numpy as np, json, math
root=Path(__file__).resolve().parent
src=root/'source/construct_v08.py';ns={'__file__':str(src)}
exec(compile(src.read_text(),str(src),'exec'),ns)
base,cap,X,ad=(ns[k] for k in ['base','cap','X','ad'])
mount,join,hand,nuts=(ns[k] for k in ['mount','join','hand','nuts'])
cyl=ns['cyl'];checks=[]
def test(name,a,b):checks.append({'name':name,'overlap_mm3':max(0,a.intersect(b).Volume())})
housing=cyl(28.5,-11,11).cut(cyl(17.5,-11.1,11.2))
rotor=cyl(18,-.1,2.6)
for name,a,b in [('base/cap',base,cap),('cap/X',cap,X),('base/housing',base,housing),('base/rotor',base,rotor),('cap/rotor',cap,rotor)]:test(name,a,b)
for label,group in [('M3',mount),('M5',join),('M6',hand),('nut',nuts)]:
 for i,s in enumerate(group):
  for name,t in [('base',base),('cap',cap),('X',X),('adapter',ad)]:test(f'{label}{i}/{name}',s,t)
for i,s in enumerate(mount+join+hand):
 for j,t in enumerate((mount+join+hand)[i+1:],i+1):test(f'bolt pair {i}/{j}',s,t)
 for j,t in enumerate(nuts):test(f'bolt{i}/nut{j}',s,t)
# Check the assembly order explicitly: M6 insertion is on the bench before base is present.
for i,n in enumerate(nuts):
 x,y=n.Center().x,n.Center().y;bb=n.BoundingBox();af=8 if i<4 else 10
 start=-15 if i<4 else -6
 sweep=cq.Workplane('XY').workplane(offset=start).center(x,y).polygon(6,af/math.cos(math.pi/6)).extrude(bb.zmax-start).val()
 if i<4:
  for name,t in [('base',base),('motor envelope',housing)]:test(f'M5 nut{i} rear insertion/{name}',sweep,t)
 else:
  for name,t in [('cap',cap),('X',X),('adapter',ad)]:test(f'M6 nut{i-4} bench underside insertion/{name}',sweep,t)
for label,group,r,z,objs in [('M3',mount,2.75,3.8,[('base',base)]),('M5',join,4.25,25,[('cap',cap),('X',X),('adapter',ad)]),('M6',hand,5,26.8,[('cap',cap),('X',X),('adapter',ad)])]:
 for i,s in enumerate(group):
  feed=cyl(r,z,60,s.Center().x,s.Center().y)
  for name,t in objs:test(f'{label}{i} head insertion/{name}',feed,t)
# Oversized nut envelopes: these are fit-test targets, not universal compatibility claims.
oversize=[]
for i,n in enumerate(nuts):
 x,y=n.Center().x,n.Center().y
 af,h,top,hole=(8.4,4.8,5.2,2.55) if i<4 else (10.6,5.8,20.2,3.05)
 big=ns['nut'](x,y,top-h,af,h,hole)
 for name,t in [('base',base),('cap',cap),('X',X)]:test(f'oversize nut{i}/{name}',big,t)
 for j,t in enumerate(mount+join+hand):test(f'oversize nut{i}/bolt{j}',big,t)
 start=-15 if i<4 else -6
 sweep=cq.Workplane('XY').workplane(offset=start).center(x,y).polygon(6,af/math.cos(math.pi/6)).extrude(top-start).val()
 for name,t in ([('base',base),('motor',housing)] if i<4 else [('cap',cap),('X',X),('adapter',ad)]):test(f'oversize nut{i} insertion/{name}',sweep,t)
 # Small end of ordinary-nut nominal tolerance; it must hit a hex wall before 30 degrees.
 small_af=7.78 if i<4 else 9.78
 small=ns['nut'](x,y,top-(4 if i<4 else 5),small_af,4 if i<4 else 5,hole)
 rotated=small.rotate((x,y,0),(x,y,1),30)
 blocking=rotated.intersect(base if i<4 else cap).Volume()
 assert blocking>1e-5
 oversize.append({'index':i,'fit_target_AF_mm':af,'fit_target_thickness_mm':h,'30deg_rotation_blocking_mm3':blocking})
assert abs(cap.BoundingBox().zmin-14)<1e-5
assert abs(base.BoundingBox().zmax-14)<1e-5
report={'oversized_nut_checks':oversize,'version':'0.8','checks':checks,'clearance_mm':{'M6_nut_bottom_to_base_relief_floor':7.2,'cap_to_main_base_face':5.0,'M6_bolt_tip_above_main_base_face':1.8,'M6_bolt_tip_to_base_relief_floor':5.6,'M6_pocket_roof_to_X_seat':4.6,'M5_pocket_roof_to_post_top':8.8},'assembly_order':'M6 nuts installed with cap separate. M3 base screws secured before cap. M5 nuts inserted from rear outside motor envelope.','limits':'Nominal hardware geometry only. Complete hand, tool handles, actual motor fittings, print tolerances and strength not verified.'}
(root/'Assembly_checks.json').write_text(json.dumps(report,indent=2))
bad=[x for x in checks if x['overlap_mm3']>1e-5]
print(json.dumps({'checks':len(checks),'failures':bad},indent=2),flush=True)
assert not bad
