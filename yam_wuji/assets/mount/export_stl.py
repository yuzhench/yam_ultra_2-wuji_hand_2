"""Reconstruct v0.8 solids and export printable meshes; repair only tiny tessellation defects."""
from pathlib import Path
import cadquery as cq
import trimesh
import numpy as np
import json

root=Path(__file__).resolve().parent
construction=root/'source/construct_v08.py'
namespace={'__file__':str(construction)}
exec(compile(construction.read_text(),str(construction),'exec'),namespace)
jobs=[('base','YAM_Base_v08_5mm_Posts.stl',False),
      ('cap','Wuji_Cap_v08_M5.stl',False)]
reports=[]
for source,target,flip in jobs:
    solid=namespace[source]
    assert solid.isValid() and len(solid.Solids())==1
    if flip:
        solid=solid.rotate((0,0,0),(1,0,0),180)
    solid=solid.translate((0,0,-solid.BoundingBox().zmin))
    # Read the analytic bounds before tessellation adds conservative mesh padding.
    bbox=solid.BoundingBox()
    expected=np.array([bbox.xlen,bbox.ylen,bbox.zlen])
    cq.exporters.export(solid,str(root/target),tolerance=0.02,angularTolerance=0.08)
    mesh=trimesh.load_mesh(root/target,process=True)
    # Floating-point tessellation can collapse microscopic X-slot edges.
    # Do not fill functional openings or discard positive-area components.
    initial_volume=mesh.volume
    degenerate=~mesh.nondegenerate_faces()
    assert mesh.area_faces[degenerate].sum()<1e-5
    removed_degenerate=int(degenerate.sum())
    mesh.update_faces(~degenerate)
    unique=mesh.unique_faces()
    assert mesh.area_faces[~unique].sum()<1e-5
    removed_duplicates=int((~unique).sum())
    mesh.update_faces(unique);mesh.remove_unreferenced_vertices()
    boundary=mesh.edges_unique[np.bincount(mesh.edges_unique_inverse)!=2]
    filled_hole_area=0.0
    if len(boundary):
        assert len(boundary)==3
        points=mesh.vertices[np.unique(boundary)]
        assert len(points)==3
        filled_hole_area=float(np.linalg.norm(np.cross(points[1]-points[0],points[2]-points[0]))/2)
        assert filled_hole_area<1e-5
        assert mesh.fill_holes()
    assert abs(mesh.volume-initial_volume)<1e-5
    components=len(mesh.split(only_watertight=False,repair=False))
    error=abs(mesh.volume-solid.Volume())/solid.Volume()
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.is_volume
    assert components==1 and np.all(mesh.area_faces>1e-12)
    assert np.allclose(mesh.extents,expected,atol=.03), (target,mesh.extents.tolist(),expected.tolist())
    assert abs(mesh.bounds[0,2])<1e-5 and error<.001
    mesh.export(root/target,file_type='stl')
    reread=trimesh.load_mesh(root/target,process=True)
    assert reread.is_watertight and reread.is_volume
    reports.append(dict(file=target,units='mm (select millimeters on STL import)',
        dimensions_mm=mesh.extents.tolist(),triangles=len(mesh.faces),
        watertight=bool(mesh.is_watertight),consistent_winding=bool(mesh.is_winding_consistent),
        single_component=components==1,volume_error_fraction=float(error),
        removed_degenerate_faces=removed_degenerate,removed_duplicate_faces=removed_duplicates,
        filled_tiny_triangle_area_mm2=filled_hole_area,
        orientation=('Collar down, four posts upwards; support required under plate' if source=='base' else 'Underside nut pockets down, X recess upwards'),
        limitations='Mesh validity only; fit, cable clearance and load capacity remain unverified.'))
(root/'STL_checks.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
print(json.dumps(reports,ensure_ascii=False,indent=2))
