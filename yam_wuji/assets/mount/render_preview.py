from pathlib import Path
import trimesh,numpy as np,cadquery as cq
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
root=Path(__file__).resolve().parent
base=trimesh.load_mesh(root/'YAM_Base_v08_5mm_Posts.stl');base.apply_translation((0,0,-10))
cap=trimesh.load_mesh(root/'Wuji_Cap_v08_M5.stl');cap.apply_translation((0,0,14))
plate=cq.importers.importStep(str(root/'source/wuji-hand2-description-adapter-flange_hand2_2_step.STEP')).val()
b=plate.BoundingBox();plate=plate.translate((-(b.xmin+b.xmax)/2,-(b.ymin+b.ymax)/2,24.8-b.zmin))
v,t=plate.tessellate(.15,.15);X=trimesh.Trimesh(vertices=[p.toTuple() for p in v],faces=t,process=False)
def draw(ax,mesh,col):
 tri=mesh.triangles;n=mesh.face_normals
 L=np.array([-.3,-.4,-.85 if ax.underneath else .85]);L/=np.linalg.norm(L)
 shade=.48+.52*np.maximum(n@L,0)
 ax.mesh_triangles.extend(tri);ax.mesh_colors.extend(np.array(to_rgb(col))[None,:]*shade[:,None])
fig=plt.figure(figsize=(17,7),facecolor='#f5f7fa')
fig.text(.035,.93,'v0.8 | Four raised posts + underside nut pockets',fontsize=23,weight='bold',color='#153144')
specs=[(.01,'Assembled: 5 mm gap',12),(.34,'Lower base: four 5 mm posts',30),(.67,'Upper cap underside: four M6 pockets',-38)]
for i,(left,title,elev) in enumerate(specs):
 ax=fig.add_axes([left,.22,.32,.6],projection='3d',facecolor='#f5f7fa')
 ax.mesh_triangles=[];ax.mesh_colors=[];ax.underneath=(i==2)
 if i<2:draw(ax,base,'#357b9e')
 if i==0:draw(ax,cap,'#38a6a6');draw(ax,X,'#c4c8cf')
 if i==2:draw(ax,cap,'#38a6a6')
 ax.add_collection3d(Poly3DCollection(ax.mesh_triangles,facecolors=ax.mesh_colors,edgecolors='none',antialiased=False))
 ax.set(xlim=(-44,44),ylim=(-44,44),zlim=(-12,36));ax.set_box_aspect((88,88,48));ax.view_init(elev,-55);ax.axis('off');ax.set_title(title,fontsize=13,color='#153144')
fig.text(.035,.16,'Four outer screws: M5 x 25  |  X-plate screws: M6 x 16',fontsize=15,color='#153144')
fig.text(.035,.105,'M6 pockets retained: 11.0 mm across flats x 6.2 mm deep, with entry chamfers.',fontsize=13,color='#355468')
fig.text(.035,.055,'Nominal geometry checked; actual motor fit, tool clearance and structural capacity remain unverified.',fontsize=11,color='#a44c2e')
fig.savefig(root/'Wrist_v08_Posts_and_Nut_Pockets.png',dpi=150)
