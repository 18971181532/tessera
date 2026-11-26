"""Cameras, materials, lights, and the handful of scenes this project ships.

The camera is the contract between the two renderers.  The tracer turns a pixel
into a ray with ``Camera.ray``; the rasteriser projects triangles with
``Camera.view_projection``.  Both are derived from the same basis and the same
field of view, and ``test_scene.py`` checks that a point projected to a pixel
lies on the ray that pixel generates -- if that ever stops being true, every
comparison in the README is meaningless.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from . import geom
from .vec import EPS, Mat4, Vec2, Vec3


@dataclass(frozen=True, slots=True)
class Camera:
    eye: Vec3 = Vec3(3.0, 2.0, 4.0)
    target: Vec3 = Vec3(0.0, 0.8, 0.0)
    up: Vec3 = Vec3(0.0, 1.0, 0.0)
    fov_y: float = 40.0
    near: float = 0.05
    far: float = 100.0

    @property
    def forward(self) -> Vec3:
        return (self.target - self.eye).normalized()

    @property
    def right(self) -> Vec3:
        basis = self.forward.cross(self.up).normalized()
        if basis.length < EPS:
            basis = self.forward.cross(Vec3(1.0, 0.0, 0.0)).normalized()
        return basis

    @property
    def true_up(self) -> Vec3:
        return self.right.cross(self.forward)

    def view_projection_for(self, width: int, height: int) -> Mat4:
        if width <= 0 or height <= 0:
            raise ValueError("the viewport needs a positive size")
        return Mat4.perspective(self.fov_y, width / height, self.near, self.far) @ \
            Mat4.look_at(self.eye, self.target, self.up)

    def ray(self, x: float, y: float, width: int, height: int) -> Tuple[Vec3, Vec3]:
        """A ray through the point ``(x, y)`` in pixels, origin at the eye.

        ``(0, 0)`` is the top-left corner of the image, ``(width, height)`` the
        bottom-right, so the centre of the first pixel is ``(0.5, 0.5)``.  The
        same convention is used by the rasteriser's sample grid.
        """
        aspect = width / height
        half_h = math.tan(math.radians(self.fov_y) / 2.0)
        half_w = half_h * aspect
        ndc_x = 2.0 * (x / width) - 1.0
        ndc_y = 1.0 - 2.0 * (y / height)
        direction = (self.forward
                     + self.right * (ndc_x * half_w)
                     + self.true_up * (ndc_y * half_h)).normalized()
        return self.eye, direction

    def pixel_ray(self, px: int, py: int, width: int, height: int,
                  sx: float = 0.5, sy: float = 0.5) -> Tuple[Vec3, Vec3]:
        return self.ray(px + sx, py + sy, width, height)


@dataclass(frozen=True, slots=True)
class Material:
    albedo: Vec3 = Vec3(0.8, 0.8, 0.8)
    specular: float = 0.25
    shininess: float = 40.0
    texture: str = "none"          # "none" | "checker" | "stripes"
    second: Vec3 = Vec3(0.08, 0.08, 0.09)


@dataclass(frozen=True, slots=True)
class Light:
    """A directional light: no distance falloff, no shadows.

    Both restrictions are deliberate.  A rasteriser without shadow maps cannot
    reproduce shadow rays, and a point light would make the two paths disagree
    about distance attenuation for free.  ``trace.py`` has an optional shadow
    mode for the pictures that are *not* part of the comparison.
    """

    direction: Vec3 = Vec3(-0.5, -1.0, -0.4)
    color: Vec3 = Vec3(1.0, 0.96, 0.9)
    intensity: float = 1.0

    @property
    def towards_light(self) -> Vec3:
        return (-self.direction).normalized()


DEFAULT_MATERIALS: Dict[str, Material] = {
    "default": Material(Vec3(0.72, 0.72, 0.72)),
    "flat": Material(Vec3(0.78, 0.24, 0.22), specular=0.12, shininess=16.0),
    "glossy": Material(Vec3(0.86, 0.87, 0.9), specular=0.55, shininess=110.0),
    "copper": Material(Vec3(0.86, 0.55, 0.32), specular=0.75, shininess=140.0),
    "checker": Material(Vec3(0.70, 0.71, 0.74), specular=0.05, shininess=8.0,
                        texture="checker", second=Vec3(0.16, 0.17, 0.20)),
    "jade": Material(Vec3(0.24, 0.6, 0.52), specular=0.4, shininess=70.0),
    "ink": Material(Vec3(0.12, 0.13, 0.16), specular=0.5, shininess=90.0),
}


@dataclass
class Scene:
    camera: Camera = field(default_factory=Camera)
    meshes: List[geom.Mesh] = field(default_factory=list)
    materials: Dict[str, Material] = field(default_factory=lambda: dict(DEFAULT_MATERIALS))
    lights: List[Light] = field(default_factory=lambda: [
        Light(Vec3(-0.45, -0.85, -0.35), Vec3(1.0, 0.95, 0.88), 0.72),
        Light(Vec3(0.75, -0.35, 0.55), Vec3(0.55, 0.68, 1.0), 0.26),
        Light(Vec3(-0.1, -0.25, 0.95), Vec3(1.0, 0.82, 0.66), 0.18),
    ])
    ambient: float = 0.07
    sky_top: Vec3 = Vec3(0.07, 0.10, 0.18)
    sky_bottom: Vec3 = Vec3(0.30, 0.35, 0.46)
    name: str = "scene"

    _triangles: List[geom.Triangle] = field(default_factory=list, init=False, repr=False)
    _owners: List[str] = field(default_factory=list, init=False, repr=False)
    _mesh_of: List[int] = field(default_factory=list, init=False, repr=False)
    _bvh: Optional[geom.BVH] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.build()

    # -- assembly --------------------------------------------------------
    def add(self, mesh: geom.Mesh) -> "Scene":
        self.meshes.append(mesh)
        self.build()
        return self

    def build(self) -> None:
        triangles: List[geom.Triangle] = []
        owners: List[str] = []
        mesh_of: List[int] = []
        for position, mesh in enumerate(self.meshes):
            material = mesh.material
            if material not in self.materials:
                raise KeyError(f"mesh {mesh.name!r} asks for unknown material {material!r}")
            for tri in mesh.triangles:
                triangles.append(tri)
                owners.append(material)
                mesh_of.append(position)
        self._triangles = triangles
        self._owners = owners
        self._mesh_of = mesh_of
        self._bvh = geom.BVH(triangles) if triangles else None

    @property
    def triangles(self) -> List[geom.Triangle]:
        return self._triangles

    @property
    def bvh(self) -> Optional[geom.BVH]:
        return self._bvh

    def owner(self, index: int) -> str:
        return self._owners[index]

    def mesh_of(self, index: int) -> int:
        """Which mesh a flattened triangle came from, for the edge mask."""
        return self._mesh_of[index]

    def material(self, name: str) -> Material:
        return self.materials[name]

    def bounds(self) -> geom.AABB:
        box = geom.AABB.empty()
        for mesh in self.meshes:
            box = box.union(mesh.bounds())
        return box

    # -- queries ---------------------------------------------------------
    def intersect(self, origin: Vec3, direction: Vec3, t_max: float = math.inf):
        """``(point, normal, uv, material, distance)`` or ``None``."""
        if self._bvh is None:
            return None
        hit = self._bvh.closest_hit(origin, direction, t_max)
        if hit is None:
            return None
        index, t, u, v = hit
        tri = self._triangles[index]
        point, normal, uv = tri.interpolate(u, v)
        if normal.length_squared < 1e-18:
            normal = tri.normal
        normal = normal.normalized()
        if normal.dot(direction) > 0.0:
            normal = -normal
        return (point, normal, uv, self.materials[self._owners[index]], t)

    def sky(self, y: float, height: int) -> Vec3:
        """Vertical gradient.  A function of the pixel row, not of the ray, so
        both renderers can produce it without sharing ray code."""
        t = min(max(y / max(height - 1, 1), 0.0), 1.0)
        return self.sky_top + (self.sky_bottom - self.sky_top) * t


# -- the scenes ----------------------------------------------------------
def spheres(name: str = "spheres") -> Scene:
    """The hero scene: two spheres, a torus and a cube on a checkered floor."""
    scene = Scene(
        camera=Camera(eye=Vec3(2.7, 2.35, 4.0), target=Vec3(0.0, 0.58, 0.05), fov_y=40.0),
        name=name,
    )
    scene.meshes = [
        geom.plane(y=0.0, size=14.0, tiles=6.0),
        geom.uv_sphere(Vec3(-0.45, 1.0, 0.0), 1.0, segments=48, rings=24).with_material("glossy"),
        geom.uv_sphere(Vec3(-1.75, 0.45, 0.85), 0.45, segments=32, rings=16).with_material("copper"),
        geom.torus(Vec3(1.45, 0.66, -0.45), 0.62, 0.22, 56, 28).with_material("jade"),
        geom.cube(Vec3(1.05, 0.36, 1.22), 0.72).with_material("flat"),
    ]
    scene.build()
    return scene


def studio(name: str = "studio") -> Scene:
    """A single sphere, a floor, and enough room for the shadowed version."""
    scene = Scene(
        camera=Camera(eye=Vec3(2.4, 1.6, 3.2), target=Vec3(0.0, 0.75, 0.0), fov_y=36.0),
        name=name,
        ambient=0.08,
    )
    scene.meshes = [
        geom.plane(y=0.0, size=16.0, tiles=8.0),
        geom.uv_sphere(Vec3(0.0, 0.9, 0.0), 0.9, segments=64, rings=32).with_material("glossy"),
        geom.uv_sphere(Vec3(-1.2, 0.35, 0.9), 0.35, segments=32, rings=16).with_material("ink"),
    ]
    scene.build()
    return scene


def closeup(name: str = "closeup") -> Scene:
    """Camera almost touching a cube: every visible triangle needs clipping."""
    scene = Scene(
        camera=Camera(eye=Vec3(0.0, 0.55, 1.35), target=Vec3(0.0, 0.5, 0.0), fov_y=52.0),
        name=name,
    )
    scene.meshes = [
        geom.cube(Vec3(0.0, 0.5, 0.0), 1.2).with_material("jade"),
        geom.plane(y=0.0, size=12.0, tiles=6.0),
    ]
    scene.build()
    return scene


def room(name: str = "room") -> Scene:
    """The camera is *inside* a closed box: every wall straddles the near plane.

    This is the scene that proves the clipper is load-bearing.  With clipping
    switched off the walls fold across the frame; with it on, the result has to
    match the tracer, which never needed a clipper in the first place.
    """
    scene = Scene(
        camera=Camera(eye=Vec3(0.2, 1.45, 1.9), target=Vec3(-0.35, 1.05, -2.2), fov_y=62.0),
        ambient=0.16,
        name=name,
    )
    scene.meshes = [
        geom.cube(Vec3(0.0, 1.5, 0.0), 6.4, tiles=4.0).with_material("checker"),
        geom.uv_sphere(Vec3(-0.55, 0.62, -1.5), 0.62, segments=40, rings=20).with_material("copper"),
        geom.cube(Vec3(1.55, 0.42, -1.1), 0.84).with_material("jade"),
        geom.uv_sphere(Vec3(1.9, 2.4, 0.4), 0.4, segments=24, rings=12).with_material("glossy"),
    ]
    scene.build()
    return scene


def grid(name: str = "grid") -> Scene:
    """Forty-nine spheres: the BVH has something to do."""
    scene = Scene(
        camera=Camera(eye=Vec3(0.0, 5.2, 8.4), target=Vec3(0.0, 0.2, 0.4), fov_y=45.0),
        name=name,
    )
    meshes = [geom.plane(y=0.0, size=20.0, tiles=10.0)]
    palette = ("glossy", "copper", "jade", "flat", "ink")
    for i in range(7):
        for j in range(7):
            x = (i - 3) * 1.3
            z = (j - 3) * 1.3
            height = 0.32 + 0.06 * ((i * 7 + j) % 5)
            material = palette[(i + j) % len(palette)]
            meshes.append(geom.uv_sphere(Vec3(x, height, z), height, segments=16, rings=8)
                          .with_material(material))
    scene.meshes = meshes
    scene.build()
    return scene


def cover(name: str = "cover") -> Scene:
    """A black triangle in front of a white wall, with no lights at all.

    Every pixel has an exact value here: the fraction of its area that the
    triangle covers, which is a plane-geometry problem with a closed-form
    answer.  Nothing else in the project can be checked against the truth
    rather than against another renderer, and that makes this the only scene
    where the *rate* at which antialiasing converges can be measured instead of
    asserted.
    """
    scene = Scene(
        camera=Camera(eye=Vec3(0.0, 0.0, 3.0), target=Vec3(0.0, 0.0, 0.0), fov_y=45.0),
        ambient=1.0,
        lights=[],
        sky_top=Vec3(1.0, 1.0, 1.0),
        sky_bottom=Vec3(1.0, 1.0, 1.0),
        name=name,
    )
    scene.materials["white"] = Material(albedo=Vec3(1.0, 1.0, 1.0), specular=0.0)
    scene.materials["black"] = Material(albedo=Vec3(0.0, 0.0, 0.0), specular=0.0)
    wall = geom.quad(Vec3(-20.0, -20.0, -1.0), Vec3(20.0, -20.0, -1.0),
                     Vec3(20.0, 20.0, -1.0), Vec3(-20.0, 20.0, -1.0))
    corners = (Vec3(-1.85, -1.55, 0.0), Vec3(1.35, -0.95, 0.0), Vec3(0.55, 1.62, 0.0))
    front = Vec3(0.0, 0.0, 1.0)
    wedge = [geom.Triangle(*corners, front, front, front,
                           Vec2(0.0, 0.0), Vec2(0.0, 0.0), Vec2(0.0, 0.0))]
    scene.meshes = [geom.Mesh(wall, "white", "wall"), geom.Mesh(wedge, "black", "wedge")]
    scene.build()
    return scene


SCENES = {
    "spheres": spheres,
    "room": room,
    "studio": studio,
    "closeup": closeup,
    "grid": grid,
    "cover": cover,
}


def make(name: str) -> Scene:
    try:
        builder = SCENES[name]
    except KeyError:
        raise KeyError(f"unknown scene {name!r}; try one of {', '.join(sorted(SCENES))}")
    return builder(name)
