"""Translate XODE scene files into MuJoCo's MJCF format.

XODE (http://tanksoftware.com/xode/) was the scene format PyBrain's physics
environments were written in. Its parser, the `xode` package, is no longer
distributed anywhere, and so is the ODE engine it fed. Both are replaced here:
XODE and MJCF are both declarative XML describing bodies, joints and geoms, so
the scenes survive as data and only the translation has to be written.

Two structural differences do the real work:

* XODE lists bodies flat and relates them through a joint's <link1>/<link2>.
  MJCF wants a tree. `_buildTree` derives one, rooted at whatever the file
  affixes to the environment.
* XODE positions are absolute, MJCF body positions are relative to the parent.

Masses are computed here rather than left to MuJoCo's `density` attribute: a
XODE body may declare a <mass_shape> that differs from its collision <geom>
-- models/acrobot.xode does exactly that -- and deriving the inertia from the
geom instead would silently change the physics.
"""

__author__ = 'Marcus Grum'
import math
import xml.etree.ElementTree as ET
from collections import defaultdict, deque


class ConversionError(Exception):
    """Raised when a XODE file cannot be expressed as MJCF."""


# --------------------------------------------------------------------------
# mass properties
# --------------------------------------------------------------------------

def _boxInertia(density, lx, ly, lz):
    mass = density * lx * ly * lz
    factor = mass / 12.0
    return mass, (factor * (ly * ly + lz * lz),
                  factor * (lx * lx + lz * lz),
                  factor * (lx * lx + ly * ly))


def _sphereInertia(density, radius):
    mass = density * 4.0 / 3.0 * math.pi * radius ** 3
    i = 0.4 * mass * radius * radius
    return mass, (i, i, i)


def _cylinderInertia(density, radius, length):
    """Solid cylinder along z."""
    mass = density * math.pi * radius * radius * length
    iAxis = 0.5 * mass * radius * radius
    iPerp = mass * (3.0 * radius * radius + length * length) / 12.0
    return mass, (iPerp, iPerp, iAxis)


def _capsuleInertia(density, radius, length):
    """Cylinder of `length` along z capped by two hemispheres of `radius`.

    Mirrors ODE's dMassSetCapsule: the cylinder and the two caps contribute
    separately, the caps offset by the parallel axis theorem.
    """
    cylMass = density * math.pi * radius * radius * length
    capMass = density * 2.0 / 3.0 * math.pi * radius ** 3   # one hemisphere

    # cylinder about its own centre
    iAxis = 0.5 * cylMass * radius * radius
    iPerp = cylMass * (3.0 * radius * radius + length * length) / 12.0

    # hemispheres: 2/5 m r^2 about the centre of a full sphere, then shifted
    iAxis += 2.0 * (0.4 * capMass * radius * radius)
    shift = length / 2.0 + 3.0 * radius / 8.0
    iPerp += 2.0 * (0.4 * capMass * radius * radius + capMass * shift * shift)

    return cylMass + 2.0 * capMass, (iPerp, iPerp, iAxis)


def _shapeMass(shape, density):
    """Return (mass, diagonal inertia) for a XODE shape element."""
    tag = shape.tag
    if tag == 'box':
        return _boxInertia(density,
                           float(shape.get('sizex')),
                           float(shape.get('sizey')),
                           float(shape.get('sizez')))
    if tag == 'sphere':
        return _sphereInertia(density, float(shape.get('radius')))
    if tag == 'cappedCylinder':
        return _capsuleInertia(density,
                               float(shape.get('radius')),
                               float(shape.get('length')))
    if tag == 'cylinder':
        return _cylinderInertia(density,
                                float(shape.get('radius')),
                                float(shape.get('length')))
    raise ConversionError("cannot compute mass for shape <%s>" % tag)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def _geomAttributes(shape):
    """Return the MJCF type and size for a XODE shape element.

    MuJoCo sizes are half-extents for boxes and (radius, half-length) for
    capsules and cylinders, where the half-length excludes the caps -- the
    same convention ODE uses for a capped cylinder's `length`.
    """
    tag = shape.tag
    if tag == 'box':
        return 'box', (float(shape.get('sizex')) / 2.0,
                       float(shape.get('sizey')) / 2.0,
                       float(shape.get('sizez')) / 2.0)
    if tag == 'sphere':
        return 'sphere', (float(shape.get('radius')),)
    if tag == 'cappedCylinder':
        return 'capsule', (float(shape.get('radius')),
                           float(shape.get('length')) / 2.0)
    if tag == 'cylinder':
        return 'cylinder', (float(shape.get('radius')),
                            float(shape.get('length')) / 2.0)
    raise ConversionError("unsupported geom shape <%s>" % tag)


_SHAPE_TAGS = ('box', 'sphere', 'cappedCylinder', 'cylinder', 'plane')


def _findShape(node):
    for tag in _SHAPE_TAGS:
        shape = node.find(tag)
        if shape is not None:
            return shape
    return None


# --------------------------------------------------------------------------
# transforms
# --------------------------------------------------------------------------

def _eulerToQuaternion(rx, ry, rz):
    """XYZ euler angles in degrees to a (w, x, y, z) quaternion."""
    rx, ry, rz = (math.radians(a) for a in (rx, ry, rz))
    cx, sx = math.cos(rx / 2), math.sin(rx / 2)
    cy, sy = math.cos(ry / 2), math.sin(ry / 2)
    cz, sz = math.cos(rz / 2), math.sin(rz / 2)
    return (cx * cy * cz + sx * sy * sz,
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz)


def _readTransform(node):
    """Return (position, quaternion) from a XODE <transform> child."""
    position, quaternion = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    transform = node.find('transform')
    if transform is None:
        return position, quaternion

    pos = transform.find('position')
    if pos is not None:
        position = tuple(float(pos.get(a, 0)) for a in 'xyz')

    rot = transform.find('rotation')
    if rot is not None:
        euler = rot.find('euler')
        if euler is not None:
            angles = [float(euler.get(a, 0)) for a in 'xyz']
            if euler.get('aformat', 'degrees') != 'degrees':
                angles = [math.degrees(a) for a in angles]
            quaternion = _eulerToQuaternion(*angles)
    return position, quaternion


def _fmt(values):
    # + 0.0 turns -0.0 into 0.0, which keeps the emitted XML readable
    return ' '.join('%.10g' % (v + 0.0) for v in values)


# --------------------------------------------------------------------------
# reading a XODE document
# --------------------------------------------------------------------------

class _Body(object):
    def __init__(self, name, position, quaternion):
        self.name = name
        self.position = position
        self.quaternion = quaternion
        self.mass = None            # (mass, (ixx, iyy, izz)) or None
        self.geoms = []             # (type, size, position, quaternion, name)


class _Joint(object):
    def __init__(self, name, kind, link1, link2, node):
        self.name = name
        self.kind = kind            # 'hinge' | 'slider' | 'fixed'
        self.link1 = link1
        self.link2 = link2
        self.node = node


def _readBodies(space):
    bodies = []
    for node in space.findall('body'):
        position, quaternion = _readTransform(node)
        body = _Body(node.get('name'), position, quaternion)

        massNode = node.find('mass')
        if massNode is not None:
            shapeNode = massNode.find('mass_shape')
            if shapeNode is not None:
                shape = _findShape(shapeNode)
                if shape is not None:
                    body.mass = _shapeMass(shape, float(shapeNode.get('density')))

        for geomNode in node.findall('geom'):
            shape = _findShape(geomNode)
            if shape is None or shape.tag == 'plane':
                continue
            kind, size = _geomAttributes(shape)
            gp, gq = _readTransform(geomNode)
            body.geoms.append((kind, size, gp, gq, geomNode.get('name')))

        bodies.append(body)
    return bodies


_JOINT_TAGS = ('hinge', 'slider', 'fixed', 'ball', 'universal')


def _readJoints(space):
    """Read <joint> elements, giving unnamed ones a stable name.

    models/sphere-walker.xode and two others leave joints unnamed. MJCF needs
    unique names to attach actuators to, and sensors address joints by name,
    so one is derived from the bodies the joint links.
    """
    joints, taken = [], set()
    for index, node in enumerate(space.findall('joint')):
        kind = next((t for t in _JOINT_TAGS if node.find(t) is not None), None)
        if kind is None:
            raise ConversionError("joint %r has no recognised type" % node.get('name'))
        link1 = node.find('link1')
        link2 = node.find('link2')
        body1 = link1.get('body') if link1 is not None else None
        body2 = link2.get('body') if link2 is not None else None

        name = node.get('name')
        if not name:
            name = '_'.join(p for p in (body1, body2) if p) or 'joint'
        candidate, suffix = name, 2
        while candidate in taken:
            candidate, suffix = '%s_%d' % (name, suffix), suffix + 1
        taken.add(candidate)

        joints.append(_Joint(candidate, kind, body1, body2, node.find(kind)))
    return joints


def _readWorldGeoms(space):
    """Geoms sitting directly in <space> rather than in a body -- the ground."""
    geoms = []
    for node in space.findall('geom'):
        shape = _findShape(node)
        if shape is None:
            continue
        if shape.tag == 'plane':
            # ax + by + cz = d, with (a, b, c) the unit normal
            normal = tuple(float(shape.get(k, 0)) for k in 'abc')
            geoms.append(('plane', normal, float(shape.get('d', 0)), node.get('name')))
        else:
            kind, size = _geomAttributes(shape)
            position, quaternion = _readTransform(node)
            geoms.append((kind, size, position, quaternion, node.get('name')))
    return geoms


def readConfigSection(text):
    """Return the <!--odeenvironment parameters ...--> block as a dict.

    Same format ODEEnvironment.loadConfig read through ConfigGrabber: a tag in
    angle brackets on its own line, followed by its values until the next tag.
    """
    config, current = defaultdict(list), None
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith('<!--odeenvironment parameters'):
            inside = True
            continue
        if not inside:
            continue
        if stripped in ('<end>', '-->'):
            break
        if stripped.startswith('<') and stripped.endswith('>'):
            current = stripped[1:-1]
        elif stripped and current:
            config[current].append(stripped)
    return dict(config)


# --------------------------------------------------------------------------
# quaternion helpers
# --------------------------------------------------------------------------

def _quatMultiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw)


def _quatConjugate(q):
    w, x, y, z = q
    return (w, -x, -y, -z)


def _quatRotate(q, v):
    """Rotate vector v by quaternion q."""
    w, x, y, z = q
    vx, vy, vz = v
    # t = 2 * (q_vec x v);  v' = v + w * t + q_vec x t
    tx = 2.0 * (y * vz - z * vy)
    ty = 2.0 * (z * vx - x * vz)
    tz = 2.0 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty),
            vy + w * ty + (z * tx - x * tz),
            vz + w * tz + (x * ty - y * tx))


def _toParentFrame(parentPos, parentQuat, childPos, childQuat):
    """Express a child's world pose relative to its parent."""
    inverse = _quatConjugate(parentQuat)
    delta = tuple(c - p for c, p in zip(childPos, parentPos))
    return _quatRotate(inverse, delta), _quatMultiply(inverse, childQuat)


def _quatFromZTo(normal):
    """Quaternion rotating +z onto `normal`. MuJoCo planes face their +z."""
    length = math.sqrt(sum(n * n for n in normal))
    if length == 0:
        raise ConversionError("plane with zero normal")
    nx, ny, nz = (n / length for n in normal)
    dot = nz                                    # (0,0,1) . n
    if dot > 1 - 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -1 + 1e-12:
        return (0.0, 1.0, 0.0, 0.0)             # 180 degrees about x
    axis = (-ny, nx, 0.0)                       # (0,0,1) x n
    axisLength = math.sqrt(axis[0] ** 2 + axis[1] ** 2)
    angle = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(angle / 2) / axisLength
    return (math.cos(angle / 2), axis[0] * s, axis[1] * s, 0.0)


# --------------------------------------------------------------------------
# building the body tree
# --------------------------------------------------------------------------

def _buildTree(bodies, joints, affixed):
    """Derive an MJCF body tree from XODE's flat bodies plus joint links.

    Returns (children, jointOf, roots, extraJoints) where `children` maps a
    body name to its child names, `jointOf` maps a child to the joint that
    attaches it to its parent, `roots` are the bodies hanging off the world,
    and `extraJoints` are the joints left over once the tree is cut -- closed
    kinematic chains, which MJCF can only express as equality constraints.
    """
    byName = {b.name: b for b in bodies}

    # A body is welded to the world if the file affixes it, or affixes a joint
    # whose first link is that body. ODEEnvironment.loadConfig re-attached such
    # a joint with joint.attach(joint.getBody(0), ode.environment), so it stops
    # relating two bodies -- it must not become a tree edge here either.
    worldFixed, consumed = set(), set()
    for name in affixed:
        if name in byName:
            worldFixed.add(name)
        else:
            for joint in joints:
                if joint.name == name and joint.link1:
                    worldFixed.add(joint.link1)
                    consumed.add(joint)

    adjacency = defaultdict(list)
    for joint in joints:
        if joint.link1 and joint.link2 and joint not in consumed:
            adjacency[joint.link1].append((joint.link2, joint))
            adjacency[joint.link2].append((joint.link1, joint))

    children, jointOf, roots, used = defaultdict(list), {}, [], set()
    seen = set()

    def growFrom(root):
        roots.append(root)
        seen.add(root)
        queue = deque([root])
        while queue:
            current = queue.popleft()
            for other, joint in adjacency[current]:
                if joint in used or other in seen:
                    continue
                used.add(joint)
                seen.add(other)
                children[current].append(other)
                jointOf[other] = joint
                queue.append(other)

    for name in worldFixed:
        if name not in seen:
            growFrom(name)
    # anything not reachable from a fixed body floats freely; the first body of
    # each remaining component becomes a root and gets a free joint
    for body in bodies:
        if body.name not in seen:
            growFrom(body.name)

    extraJoints = [j for j in joints
                   if j.link1 and j.link2 and j not in used and j not in consumed]
    return children, jointOf, roots, worldFixed, extraJoints


# --------------------------------------------------------------------------
# emitting MJCF
# --------------------------------------------------------------------------

def _unique(name, taken):
    """Make a name unique. ODE tolerated duplicates, MJCF does not.

    The first use keeps the original spelling, so the names CCRL's contact
    counting matches on survive untouched.
    """
    candidate, suffix = name, 2
    while candidate in taken:
        candidate, suffix = '%s_%d' % (name, suffix), suffix + 1
    taken.add(candidate)
    return candidate


def _jointElement(joint, body, parent):
    """Build the MJCF <joint> for the edge attaching `body` to `parent`.

    A XODE fixed joint becomes no element at all: in MJCF a body without a
    joint is rigidly attached to its parent, which is exactly that semantics.
    """
    if joint.kind == 'fixed':
        return None
    if joint.kind not in ('hinge', 'slider'):
        raise ConversionError("joint type %r is not supported" % joint.kind)

    element = ET.Element('joint', {
        'name': joint.name or '',
        'type': 'hinge' if joint.kind == 'hinge' else 'slide',
    })

    axisNode = joint.node.find('axis')
    if axisNode is not None:
        axis = tuple(float(axisNode.get(a, 0)) for a in 'xyz')
        if any(axis):
            # the axis is given in world coordinates; MJCF wants it in the
            # body frame
            element.set('axis', _fmt(_quatRotate(_quatConjugate(body.quaternion), axis)))
        low, high = axisNode.get('LowStop'), axisNode.get('HiStop')
        if low is not None and high is not None:
            element.set('range', _fmt((math.degrees(float(low)),
                                       math.degrees(float(high)))))
            element.set('limited', 'true')

    anchorNode = joint.node.find('anchor')
    if anchorNode is not None:
        anchor = tuple(float(anchorNode.get(a, 0)) for a in 'xyz')
        if anchorNode.get('absolute', 'true') == 'false':
            # relative to the first linked body's frame
            anchor = tuple(a + p for a, p in zip(
                _quatRotate(parent.quaternion, anchor), parent.position))
        offset, _ = _toParentFrame(body.position, body.quaternion,
                                   anchor, (1.0, 0.0, 0.0, 0.0))
        element.set('pos', _fmt(offset))
    return element


def _bodyElement(body, parent, joint, isRoot, worldFixed, usedNames):
    if parent is None:
        position, quaternion = body.position, body.quaternion
    else:
        position, quaternion = _toParentFrame(parent.position, parent.quaternion,
                                              body.position, body.quaternion)

    element = ET.Element('body', {'name': body.name, 'pos': _fmt(position)})
    if quaternion != (1.0, 0.0, 0.0, 0.0):
        element.set('quat', _fmt(quaternion))

    if isRoot and body.name not in worldFixed:
        # not anchored anywhere: six degrees of freedom against the world
        ET.SubElement(element, 'freejoint', {'name': body.name + '_free'})
    elif joint is not None:
        jointElement = _jointElement(joint, body, parent)
        if jointElement is not None:
            element.append(jointElement)

    if body.mass is not None:
        mass, inertia = body.mass
        ET.SubElement(element, 'inertial', {
            'pos': '0 0 0',
            'mass': '%.10g' % mass,
            'diaginertia': _fmt(inertia),
        })

    for index, (kind, size, geomPos, geomQuat, geomName) in enumerate(body.geoms):
        # ODEEnvironment._parseBodies gave a geom its body's name when it had
        # none of its own, and CCRL's contact counting matches on exactly that
        name = geomName or (body.name if index == 0 else '%s_%d' % (body.name, index))
        attributes = {'name': _unique(name, usedNames),
                      'type': kind,
                      'size': _fmt(size),
                      'pos': _fmt(geomPos)}
        if geomQuat != (1.0, 0.0, 0.0, 0.0):
            attributes['quat'] = _fmt(geomQuat)
        ET.SubElement(element, 'geom', attributes)
    return element


def _indent(element, level=0):
    """In-place pretty printing; ElementTree gained this only in 3.9."""
    padding = '\n' + '  ' * level
    if len(element):
        if not (element.text or '').strip():
            element.text = padding + '  '
        for child in element:
            _indent(child, level + 1)
            if not (child.tail or '').strip():
                child.tail = padding + '  '
        if not (element[-1].tail or '').strip():
            element[-1].tail = padding
    if level and not (element.tail or '').strip():
        element.tail = padding


def convert(text, name='xode', timestep=0.01, gravity=(0.0, -9.81, 0.0)):
    """Convert the contents of a XODE file into an MJCF document.

    Gravity keeps ODE's negative-y convention rather than rotating everything
    into MuJoCo's negative-z world, so the numbers stay comparable to the
    original .xode files.

    Returns (mjcf, info) where info records what was found, for verification.
    """
    root = ET.fromstring(text[:text.rindex('</xode>') + len('</xode>')])
    space = root.find('world/space')
    if space is None:
        raise ConversionError("no <world><space> in document")

    bodies = _readBodies(space)
    joints = _readJoints(space)
    worldGeoms = _readWorldGeoms(space)
    config = readConfigSection(text)

    byName = {b.name: b for b in bodies}
    children, jointOf, roots, worldFixed, extraJoints = _buildTree(
        bodies, joints, config.get('affixToEnvironment', []))

    mujoco = ET.Element('mujoco', {'model': name})
    ET.SubElement(mujoco, 'option', {'timestep': '%.10g' % timestep,
                                     'gravity': _fmt(gravity)})
    ET.SubElement(mujoco, 'compiler', {'angle': 'degree', 'coordinate': 'local'})
    worldbody = ET.SubElement(mujoco, 'worldbody')
    usedNames = set()

    for entry in worldGeoms:
        if entry[0] == 'plane':
            _, normal, distance, geomName = entry
            position = tuple(n * distance for n in normal)
            ET.SubElement(worldbody, 'geom', {
                'name': _unique(geomName or 'plane', usedNames),
                'type': 'plane',
                'pos': _fmt(position),
                'quat': _fmt(_quatFromZTo(normal)),
                'size': '100 100 0.1',
            })
        else:
            kind, size, position, quaternion, geomName = entry
            ET.SubElement(worldbody, 'geom', {
                'name': _unique(geomName or kind, usedNames), 'type': kind,
                'size': _fmt(size), 'pos': _fmt(position),
                'quat': _fmt(quaternion)})

    def emit(name_, parentElement, parentBody):
        body = byName[name_]
        element = _bodyElement(body, parentBody, jointOf.get(name_),
                               name_ in roots, worldFixed, usedNames)
        parentElement.append(element)
        for childName in children[name_]:
            emit(childName, element, body)

    for rootName in roots:
        emit(rootName, worldbody, None)

    # one motor per controllable joint, in tree order so the flat action
    # vector matches the order the sensors report
    actuated = [jointOf[n] for n in sorted(jointOf) if jointOf[n].kind in ('hinge', 'slider')]
    if actuated:
        actuatorSection = ET.SubElement(mujoco, 'actuator')
        for joint in actuated:
            attributes = {'name': (joint.name or '') + '_motor', 'joint': joint.name or ''}
            # deliberately no forcerange from the axis's FMax: in ODE that caps
            # the joint *motor* (dParamFMax), while pybrain's JointActuator
            # drove the joint with addTorque, which FMax never limited. Mapping
            # it onto MuJoCo's actuator would clamp torques the original let
            # through -- on the acrobot it left the arm unable to swing at all.
            ET.SubElement(actuatorSection, 'motor', attributes)

    excludes = []
    for group in config.get('passpairs', []):
        names = [n for n in eval(group) if n in byName]           # noqa: S307
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                excludes.append((first, second))
    if excludes:
        contact = ET.SubElement(mujoco, 'contact')
        for index, (first, second) in enumerate(excludes):
            ET.SubElement(contact, 'exclude', {
                'name': 'pass%d' % index, 'body1': first, 'body2': second})

    _indent(mujoco)
    info = {
        'bodies': len(bodies),
        'joints': len(joints),
        'geoms': sum(len(b.geoms) for b in bodies) + len(worldGeoms),
        'roots': list(roots),
        'worldFixed': sorted(worldFixed),
        'actuated': [j.name for j in actuated],
        'unsupportedLoops': [j.name for j in extraJoints],
        'totalMass': sum(b.mass[0] for b in bodies if b.mass),
        'config': config,
    }
    return ET.tostring(mujoco, encoding='unicode'), info


def convertFile(path, **kwargs):
    """Convert a .xode file on disk; returns (mjcf, info)."""
    import os
    with open(path) as handle:
        text = handle.read()
    return convert(text, name=os.path.splitext(os.path.basename(path))[0], **kwargs)
