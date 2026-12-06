"""The mouse and the arena, authored as USD files.

Both are built from primitive shapes in code, so there are no binary assets to download.

The mouse is a differential-drive robot with +x pointing forward and its origin on the wheel axle::

              left pad
             ______/
        ____|______ \\
       |    [wheel]  |  centre pad   -> +x
       |____[wheel]__|
            |______ /
                   \\
              right pad

The arena is a floor plus a fixed number of identical wall boxes. The environment moves and resizes
those boxes at every reset, which is how each episode gets its own labyrinth.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ASSET_DIR = Path(__file__).resolve().parents[2] / "build" / "assets"

TOUCH_NAMES = ("touch_left", "touch_center", "touch_right")
WALL_MARGIN = 0.004
"""Contact margin of the walls [m]: they push back this far outside their collision box.

The boxes are made smaller by the same amount, so a wall still ends where it should. This keeps the mouse
from ever overlapping the box itself. Newton measures the distance between separate shapes exactly, but
for overlapping ones it can return a wildly wrong depth and direction if a shape is long and thin.
"""
WHEEL_JOINTS = ("left_wheel_joint", "right_wheel_joint")


@dataclass(frozen=True)
class MouseGeometry:
    """Dimensions [m] and masses [kg] of the mouse."""

    body_length: float = 0.088
    body_width: float = 0.060
    body_height: float = 0.016
    wheel_radius: float = 0.016
    wheel_width: float = 0.008
    track: float = 0.048
    """Distance between the two wheels."""
    caster_offset: float = 0.034
    """Distance from the axle to the front and rear skids."""
    caster_radius: float = 0.005
    caster_clearance: float = 0.0005
    pad_thickness: float = 0.004
    pad_height: float = 0.012
    pad_front: float = 0.050
    """Distance from the axle to the centre pad."""
    body_mass: float = 0.10
    mass_offset: float = -0.006
    """Height of the body's centre of mass relative to the axle. The battery sits at the bottom."""
    wheel_mass: float = 0.01

    @property
    def pads(self) -> dict[str, tuple[float, float, float, float]]:
        """Touch pads as ``name: (x, y, yaw in degrees, width)``.

        The side pads sit diagonally on the front corners and stick out 4 mm past the body, so they
        also feel a wall that the mouse slides along.
        """
        return {
            "touch_left": (0.0405, 0.0235, 45.0, 0.028),
            "touch_center": (self.pad_front, 0.0, 0.0, 0.026),
            "touch_right": (0.0405, -0.0235, -45.0, 0.028),
        }


def build_mouse(path: Path, geometry: MouseGeometry = MouseGeometry()) -> Path:
    """Write the mouse USD file and return its path."""
    g = geometry
    stage = _new_stage(path, "Mouse")
    rubber = _rubber(stage, "/Mouse/rubber")

    chassis = UsdGeom.Xform.Define(stage, "/Mouse/chassis").GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(chassis)
    inertia = _box_inertia(g.body_mass, g.body_length, g.body_width, g.body_height)
    _rigid_body(chassis, g.body_mass, inertia, g.mass_offset)
    _box(stage, "/Mouse/chassis/body", (g.body_length, g.body_width, g.body_height), (0, 0, 0), (0.15, 0.25, 0.4))
    caster_z = g.caster_radius + g.caster_clearance - g.wheel_radius
    for name, x in (("skid_front", g.caster_offset), ("skid_rear", -g.caster_offset)):
        _sphere(stage, f"/Mouse/chassis/{name}", g.caster_radius, (x, 0, caster_z))
    for name, (x, y, yaw, width) in g.pads.items():
        size = (g.pad_thickness, width, g.pad_height)
        _box(stage, f"/Mouse/chassis/{name}", size, (x, y, 0), (0.9, 0.4, 0.1), yaw)

    roll = g.wheel_mass * g.wheel_radius**2 / 2
    tilt = g.wheel_mass * (3 * g.wheel_radius**2 + g.wheel_width**2) / 12
    for side, y in (("left", g.track / 2), ("right", -g.track / 2)):
        wheel = UsdGeom.Xform.Define(stage, f"/Mouse/{side}_wheel")
        wheel.AddTranslateOp().Set(Gf.Vec3d(0, y, 0))
        _rigid_body(wheel.GetPrim(), g.wheel_mass, (tilt, roll, tilt))
        # The tyre must stay inside the outline of the body. A wheel that can touch a wall climbs it.
        tyre = UsdGeom.Cylinder.Define(stage, f"/Mouse/{side}_wheel/tyre")
        tyre.CreateAxisAttr("Y")
        tyre.CreateRadiusAttr(g.wheel_radius)
        tyre.CreateHeightAttr(g.wheel_width)
        tyre.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.05)])
        UsdPhysics.CollisionAPI.Apply(tyre.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(tyre.GetPrim()).Bind(
            rubber, UsdShade.Tokens.weakerThanDescendants, materialPurpose="physics"
        )

        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Mouse/{side}_wheel_joint")
        joint.CreateBody0Rel().SetTargets(["/Mouse/chassis"])
        joint.CreateBody1Rel().SetTargets([f"/Mouse/{side}_wheel"])
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(0, y, 0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)
    stage.GetRootLayer().Save()
    return path


def build_arena(path: Path, side: float, num_walls: int, wall_height: float = 0.05) -> Path:
    """Write the arena USD file (floor and ``num_walls`` wall boxes) and return its path."""
    stage = _new_stage(path, "Arena")
    thickness = 0.02
    floor = side + 0.1
    _box(stage, "/Arena/floor", (floor, floor, thickness), (0, 0, -thickness / 2), (0.1, 0.1, 0.1))
    for index in range(num_walls):
        # Spread out below the floor; the environment places them before the first step.
        position = (0.0, 0.0, -1.0 - 2 * wall_height * index)
        size = (0.18, 0.012, wall_height)
        wall = _box(stage, f"/Arena/{wall_name(index)}", size, position, (0.85, 0.85, 0.85))
        wall.CreateAttribute("newton:contactMargin", Sdf.ValueTypeNames.Float).Set(WALL_MARGIN)
    stage.GetRootLayer().Save()
    return path


def wall_name(index: int) -> str:
    return f"wall_{index:02d}"


def _new_stage(path: Path, root: str) -> Usd.Stage:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, f"/{root}").GetPrim())
    return stage


def _rubber(stage: Usd.Stage, path: str) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(1.0)
    api.CreateDynamicFrictionAttr(1.0)
    api.CreateRestitutionAttr(0.0)
    return material


def _rigid_body(prim: Usd.Prim, mass: float, inertia: tuple[float, float, float], mass_offset: float = 0.0) -> None:
    UsdPhysics.RigidBodyAPI.Apply(prim)
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, mass_offset))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    api.CreatePrincipalAxesAttr(Gf.Quatf(1, 0, 0, 0))


def _box_inertia(mass: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    return (mass * (y * y + z * z) / 12, mass * (x * x + z * z) / 12, mass * (x * x + y * y) / 12)


def _box(stage, path, size, position, color, yaw: float = 0.0) -> Usd.Prim:
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    cube.AddTranslateOp().Set(Gf.Vec3d(*position))
    cube.AddRotateZOp().Set(yaw)
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    _frictionless_collider(cube.GetPrim())
    return cube.GetPrim()


def _sphere(stage, path, radius, position) -> None:
    sphere = UsdGeom.Sphere.Define(stage, path)
    sphere.CreateRadiusAttr(radius)
    sphere.AddTranslateOp().Set(Gf.Vec3d(*position))
    _frictionless_collider(sphere.GetPrim())


def _frictionless_collider(prim: Usd.Prim) -> None:
    """Make a shape that only pushes, like everything on the mouse and in the arena but the tyres.

    Contacts get a friction cone if either side asks for one, so tyres still grip the floor. A tiny
    friction coefficient is not a substitute: nearly flat friction cones make the solver produce NaNs.
    """
    UsdPhysics.CollisionAPI.Apply(prim)
    prim.CreateAttribute("mjc:condim", Sdf.ValueTypeNames.Int).Set(1)
