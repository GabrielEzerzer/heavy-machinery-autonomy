"""The convex pieces the clearance checks use must enclose the whole boom mesh."""

import mujoco
import numpy as np

from hma.machine.collision import link_pieces, link_triangles


def _hull_planes(model, geom):
    mesh = model.geom_dataid[geom]
    adr = model.mesh_graphadr[mesh]
    nvert, nface = model.mesh_graph[adr : adr + 2]
    start = adr + 2 + 3 * nvert + 3 * nface
    faces = model.mesh_graph[start : start + 3 * nface].reshape(-1, 3)
    first = model.mesh_vertadr[mesh]
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.geom_quat[geom])
    verts = (
        model.mesh_vert[first : first + model.mesh_vertnum[mesh]] @ rot.reshape(3, 3).T
        + model.geom_pos[geom]
    )
    tri = verts[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    offset = np.einsum("ij,ij->i", normal, tri[:, 0])
    inward = normal @ verts.mean(axis=0) > offset
    normal[inward], offset[inward] = -normal[inward], -offset[inward]
    support = (verts @ normal.T - offset).max(axis=0) < 1e-6
    return normal[support], offset[support]


def test_every_boom_vertex_lies_inside_a_piece():
    spec = mujoco.MjSpec()
    for name, points in link_pieces("boom").items():
        spec.add_mesh(name=name, uservert=points.ravel().tolist())
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name)
    model = spec.compile()
    verts = np.unique(link_triangles("boom").reshape(-1, 3), axis=0)
    outside = np.full(len(verts), np.inf)
    for geom in range(model.ngeom):
        normal, offset = _hull_planes(model, geom)
        outside = np.minimum(outside, (verts @ normal.T - offset).max(axis=1))
    assert outside.max() < 0.01
