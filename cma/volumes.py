"""
Closing each part's volume (paper Sec. 4.2).

Follows the reference implementation (github.com/zLyrikz/Coordinate-MotionAssembly,
src/Modeling/ContactModel.cpp: UpdateContactPolylines_DefaultOffsetDirection,
OffsetPolylines, BuildPartContacts, BuildPartMeshes_Closed), on the unit reference sphere.

1. Contact polylines. Every boundary arc gamma_ij becomes a polyline that runs from the
   junction at one end of the arc, through the center segment (p0 -> p1 along t_ij) of each
   of its contact faces in arc order, to the junction at the other end:

       J_start, a_1, b_1, a_2, b_2, ..., a_n, b_n, J_end

   Edges (a_k, b_k) are the contact faces; the others are connecting faces. The polyline
   runs counterclockwise around part_i's region (seen from outside), so part_i lies on its
   left; part_j sees the same polyline reversed. A contact face is traversed p0 -> p1 when
   its offset direction d points inward (cos(angle) >= 0), else p1 -> p0, which keeps its
   normal t_ij x d pointing into P_i. A closed arc (no junctions) gets one pseudo-junction
   in the widest gap between its faces.

2. Offset directions. Contact edges use the face's inward offset direction (d, flipped to
   point inward); connecting edges point from their midpoint (end edges: from their
   junction) toward C_ref. Each edge and its direction span a plane; a vertex is offset
   along the intersection line of its two edge planes, so every strip stays planar.

3. Offsets. Each vertex is pushed inward ("down", toward C_ref) and outward ("up") along
   its direction, as far as the neighbouring vertex lines allow (where they cross) and at
   most a cap. Contact strips keep their outer edges parallel to the face segment.
   Junctions take the smallest offset of the polylines that share them. The cap is
   bisected per polyline, between min_offset and max_offset, until no two non-adjacent
   strips around any part intersect and no end strip folds over its junction line. If
   that never succeeds, the contact segments are shortened (bisection on their length) as
   in the reference.

   The reference caps the outward offset at a large constant for up to 6 parts and at the
   bisected cap beyond that. The large constant lets tilted vertex lines run far out and
   cross other strips of the part however small the inward offset gets, so here the
   outward offset always uses the bisected cap; the radial push in step 4 still carries
   the volume past the mesh.

4. Output. Around each part the strips form a closed band. The inner ring is joined to
   C_ref (core faces); the outer ring is pushed radially outward by `reach`, past the
   whole mesh (outer faces). Together these faces split all of the shape between the parts.

   The reference also closes each band far outside with a fan from one point along t_i.
   That fan folds over itself whenever the outer ring is not star-shaped from that point,
   which the contact segments (they run along t_ij, across the boundary) often cause, so
   the band is left open at its far end: it lies outside the mesh, and closing it belongs
   to the boolean step.
"""

from dataclasses import dataclass, field

import numpy as np

from .contacts import EXTENT_BACK, EXTENT_FRONT, PARAMETERS_PER_FACE, POSITION, ContactFace, face_frames


EPSILON = 1e-12
OFFSET_BACKOFF = 1e-3              # keep offsets this far short of where vertex lines cross
LINE_HIT_TOLERANCE = 1e-6          # vertex lines closer than this are taken to cross


@dataclass
class ConstructionSettings:
    """Lengths in units of the reference sphere radius R."""

    max_offset: float = 0.4               # start of the offset cap bisection
    min_offset: float = 0.15              # lower bound of the offset cap bisection
    thin_edge_threshold: float = 0.03     # end strip vs. its junction-to-C_ref line
    offset_iterations: int = 30
    offset_tolerance: float = 1e-3        # stop bisecting once every bracket is this narrow
    key_shrink_iterations: int = 10
    min_key_length: float = 1e-3
    reach: float = 10.0                   # radial push of the outer ring; must clear the mesh


@dataclass
class Polyline:
    """Contact polyline of one arc, ordered counterclockwise around part_i's region."""

    arc_index: int
    part_i: int
    part_j: int
    points: np.ndarray            # (V, 3)
    edge_offsets: np.ndarray      # (E, 3) inward offset direction of each edge, E = V - 1
    edge_faces: np.ndarray        # (E,) global face index of contact edges, -1 for connecting
    vertex_directions: np.ndarray = None   # (V, 3)
    start_junction: int = -1
    end_junction: int = -1

    @property
    def is_contact_edge(self):
        return self.edge_faces >= 0

    def faces_next_to_edge(self, edge):
        """Contact faces that edge `edge` belongs to or touches."""
        neighbors = self.edge_faces[max(edge - 1, 0):edge + 2]
        return [int(face) for face in neighbors if face >= 0]


@dataclass
class Offsets:
    down: np.ndarray              # (V,) inward offset of each vertex
    up: np.ndarray                # (V,) outward offset of each vertex


@dataclass
class PartVolume:
    """
    The boundary of one part's volume (normalized or mesh coordinates): C_ref, then three
    rings of N points running counterclockwise around the part's region seen from outside.
    The surface is open at the extended ring, which lies past the whole mesh.
    """

    part: int
    center: np.ndarray            # C_ref
    inner: np.ndarray             # (N, 3) strips offset inward, joined to C_ref
    outer: np.ndarray             # (N, 3) strips offset outward
    extended: np.ndarray          # (N, 3) outer ring pushed radially past the mesh

    def mesh(self):
        """
        Vertices (3N + 1, 3) and polygons (lists of indices) of the boundary surface: core
        triangles, strips and outer quads, wound so their normals point out of the part.
        """
        n = len(self.inner)
        vertices = np.vstack([self.center[None], self.inner, self.outer, self.extended])
        inner, outer, extended = 1, 1 + n, 1 + 2 * n

        polygons = []
        for a in range(n):
            b = (a + 1) % n
            polygons.append([0, inner + b, inner + a])
            polygons.append([inner + a, inner + b, outer + b, outer + a])
            polygons.append([outer + a, outer + b, extended + b, extended + a])

        return vertices, polygons

    def transformed(self, center, radius):
        def map_points(points):
            return center + radius * points

        return PartVolume(self.part, map_points(self.center), map_points(self.inner),
                          map_points(self.outer), map_points(self.extended))


@dataclass
class PartBoundaries:
    """Result of the construction, in normalized coordinates."""

    parameters: np.ndarray                 # (F, 4) face parameters, extents possibly shortened
    polylines: list                        # Polyline per arc
    offsets: list                          # Offsets per polyline
    chains: dict                           # part -> [(polyline index, forward)]
    faces: list = field(default_factory=list)      # ContactFace (all kinds)
    face_sources: list = field(default_factory=list)   # (polyline index, edge) of each face
    volumes: list = field(default_factory=list)    # PartVolume per part

    def strip(self, polyline_index, edge):
        """Strip quad [down_a, down_b, up_b, up_a] of one polyline edge, polyline order."""
        down, up = strip_rings(self.polylines[polyline_index], self.offsets[polyline_index])
        return np.array([down[edge], down[edge + 1], up[edge + 1], up[edge]])

    def chain_strips(self, part):
        """
        The strips around `part` in counterclockwise order: list of (polyline index, edge,
        quad), where the quad is [down_a, down_b, up_b, up_a] along the chain.
        """
        strips = []
        for index, forward in self.chains[part]:
            polyline = self.polylines[index]
            num_edges = len(polyline.edge_faces)
            down, up = strip_rings(polyline, self.offsets[index])

            edges = range(num_edges) if forward else reversed(range(num_edges))
            for edge in edges:
                a, b = (edge, edge + 1) if forward else (edge + 1, edge)
                strips.append((index, edge, np.array([down[a], down[b], up[b], up[a]])))

        return strips


# ----------------------------------------------------------------------------------------
# 1. Contact polylines
# ----------------------------------------------------------------------------------------

def build_polylines(arcs, face_counts, parameters):
    centers, slide_axes, offsets, extent_back, extent_front = face_frames(arcs, face_counts, parameters)
    positions = parameters.reshape(-1, PARAMETERS_PER_FACE)[:, POSITION]
    first_face = np.concatenate([[0], np.cumsum(face_counts)[:-1]])

    polylines = []
    for arc_index, (arc, count) in enumerate(zip(arcs, face_counts)):
        faces = first_face[arc_index] + np.arange(count)

        # Samples run counterclockwise around part_i's region if (x x dx) . t_ij > 0.
        heading = np.cross(arc.samples[0], arc.samples[1] - arc.samples[0])
        counterclockwise = heading @ arc.slide_axis > 0.0

        order = faces[np.argsort(positions[faces], kind="stable")]
        if arc.is_closed:
            start, order = pseudo_junction(arc, order, positions)
            end = start
        else:
            start, end = arc.start_junction, arc.end_junction

        if not counterclockwise:
            order = order[::-1]
            start, end = end, start

        points, edge_offsets, edge_faces = [start], [], []
        for face in order:
            inward = offsets[face] if offsets[face] @ -centers[face] >= 0.0 else -offsets[face]
            back = centers[face] - extent_back[face] * slide_axes[face]
            front = centers[face] + extent_front[face] * slide_axes[face]
            first, second = (back, front) if offsets[face] @ inward > 0.0 else (front, back)

            edge_offsets.append(None)                      # connecting edge, filled below
            edge_faces.append(-1)
            points += [first, second]
            edge_offsets.append(inward)
            edge_faces.append(face)

        points.append(end)
        edge_offsets.append(None)
        edge_faces.append(-1)

        points = np.array(points)
        for edge, direction in enumerate(edge_offsets):
            if direction is None:
                edge_offsets[edge] = connecting_offset(points, edge)

        polyline = Polyline(arc_index, arc.part_i, arc.part_j, points,
                            np.array(edge_offsets), np.array(edge_faces))
        polyline.vertex_directions = vertex_directions(polyline)
        polylines.append(polyline)

    assign_junctions(polylines)
    return polylines


def pseudo_junction(arc, ordered_faces, positions):
    """
    For an arc that is a full circle: a junction in the widest gap between its faces, and
    the faces reordered to start right after it.
    """
    ordered_positions = positions[ordered_faces]
    gaps = np.diff(np.append(ordered_positions, ordered_positions[0] + 1.0))
    widest = int(np.argmax(gaps))

    junction_position = (ordered_positions[widest] + gaps[widest] / 2.0) % 1.0
    return arc.point_at(junction_position), np.roll(ordered_faces, -(widest + 1))


def connecting_offset(points, edge):
    """Connecting edges point at C_ref (the origin): end edges from their junction."""
    if edge == 0:
        anchor = points[0]
    elif edge == len(points) - 2:
        anchor = points[-1]
    else:
        anchor = (points[edge] + points[edge + 1]) / 2.0

    return -anchor / max(np.linalg.norm(anchor), EPSILON)


def vertex_directions(polyline):
    """
    End vertices use their edge's direction. Inner vertices use the line where the planes
    of their two edges meet (plane of edge e: spanned by the edge and its offset direction),
    oriented along the adjacent contact face's offset direction.
    """
    points, edge_offsets = polyline.points, polyline.edge_offsets
    edge_vectors = np.diff(points, axis=0)

    plane_normals = np.cross(edge_offsets, edge_vectors)
    lengths = np.linalg.norm(plane_normals, axis=1)
    plane_normals /= np.maximum(lengths, EPSILON)[:, None]

    directions = np.empty_like(points)
    directions[0], directions[-1] = edge_offsets[0], edge_offsets[-1]

    for vertex in range(1, len(points) - 1):
        contact_offset = edge_offsets[2 * ((vertex - 1) // 2) + 1]
        line = np.cross(plane_normals[vertex - 1], plane_normals[vertex])
        norm = np.linalg.norm(line)

        if norm < 1e-9 or lengths[vertex - 1] < 1e-9 or lengths[vertex] < 1e-9:
            directions[vertex] = contact_offset
            continue

        line /= norm
        directions[vertex] = line if line @ contact_offset >= 0.0 else -line

    return directions


def assign_junctions(polylines, tolerance=1e-6):
    """Give polyline ends that meet at the same junction the same id."""
    junctions = []

    def junction_id(point):
        for index, known in enumerate(junctions):
            if np.linalg.norm(known - point) < tolerance:
                return index
        junctions.append(point)
        return len(junctions) - 1

    for polyline in polylines:
        if np.linalg.norm(polyline.points[0] - polyline.points[-1]) < tolerance:
            polyline.start_junction = polyline.end_junction = len(junctions)
            junctions.append(polyline.points[0])     # pseudo-junction of a closed arc
        else:
            polyline.start_junction = junction_id(polyline.points[0])
            polyline.end_junction = junction_id(polyline.points[-1])


def part_chains(polylines, num_parts):
    """
    For every part, its polylines in counterclockwise order: [(polyline index, forward)].
    part_i follows a polyline forward, part_j backward.
    """
    chains = {}
    for part in range(num_parts):
        pieces = [(index, polyline.part_i == part) for index, polyline in enumerate(polylines)
                  if part in (polyline.part_i, polyline.part_j)]
        if not pieces:
            continue

        def ends(piece):
            polyline = polylines[piece[0]]
            junctions = (polyline.start_junction, polyline.end_junction)
            return junctions if piece[1] else junctions[::-1]

        chain = [pieces.pop(0)]
        while pieces:
            current_end = ends(chain[-1])[1]
            following = [piece for piece in pieces if ends(piece)[0] == current_end]
            if not following:
                raise RuntimeError(f"boundary of part {part} does not form a closed loop")
            chain.append(following[0])
            pieces.remove(following[0])

        if ends(chain[-1])[1] != ends(chain[0])[0]:
            raise RuntimeError(f"boundary of part {part} does not form a closed loop")
        chains[part] = chain

    return chains


# ----------------------------------------------------------------------------------------
# 2-3. Offsets
# ----------------------------------------------------------------------------------------

def line_crossing(point_a, direction_a, point_b, direction_b):
    """
    Parameter s along line a (point_a + s direction_a) where it crosses line b, or None if
    the lines are parallel or miss each other.
    """
    system = np.stack([direction_a, -direction_b], axis=1)
    (s, t), *_ = np.linalg.lstsq(system, point_b - point_a, rcond=None)

    gap = np.linalg.norm(point_a + s * direction_a - (point_b + t * direction_b))
    if gap > LINE_HIT_TOLERANCE or abs(np.cross(direction_a, direction_b)).max() < 1e-9:
        return None

    return s


def offset_polyline(polyline, max_down, max_up):
    """
    Inward and outward offset of each vertex (OffsetPolylines in the reference): as far as
    the neighbouring vertex lines allow, capped by max_down / max_up. Contact strips then
    get their outer edges parallel to the face segment.
    """
    points, directions = polyline.points, polyline.vertex_directions
    num_points = len(points)
    down = np.full(num_points, max_down)
    up = np.full(num_points, max_up)

    for vertex in range(num_points):
        for neighbor in (vertex - 1, vertex + 1):
            if not 0 <= neighbor < num_points:
                continue

            s = line_crossing(points[vertex], directions[vertex], points[neighbor], directions[neighbor])
            if s is None or abs(s) <= EPSILON:
                continue

            limit = max(0.0, abs(s) - OFFSET_BACKOFF)
            if s > 0.0:
                down[vertex] = min(down[vertex], limit)
            else:
                up[vertex] = min(up[vertex], limit)

    for edge in np.flatnonzero(polyline.is_contact_edge):
        a, b = edge, edge + 1
        along = points[b] - points[a]
        along /= max(np.linalg.norm(along), EPSILON)

        reach_a = np.linalg.norm(directions[a] - (directions[a] @ along) * along)
        reach_b = np.linalg.norm(directions[b] - (directions[b] @ along) * along)
        if reach_a < EPSILON or reach_b < EPSILON:
            continue

        ratio = reach_a / reach_b              # parallel edge: offset_b / offset_a == ratio
        for offset in (down, up):
            if offset[a] < EPSILON:
                offset[b] = 0.0
            elif offset[b] / offset[a] > ratio:
                offset[b] = offset[a] * ratio
            else:
                offset[a] = offset[b] / ratio

    return Offsets(down, up)


def match_junction_offsets(polylines, offsets):
    """Polylines that share a junction all take the smallest offset there."""
    ends = {}
    for index, polyline in enumerate(polylines):
        ends.setdefault(polyline.start_junction, []).append((index, 0))
        ends.setdefault(polyline.end_junction, []).append((index, len(polyline.points) - 1))

    for members in ends.values():
        down = min(offsets[index].down[vertex] for index, vertex in members)
        up = min(offsets[index].up[vertex] for index, vertex in members)
        for index, vertex in members:
            offsets[index].down[vertex] = down
            offsets[index].up[vertex] = up


def strip_rings(polyline, offsets):
    """Inner (down) and outer (up) points of every polyline vertex."""
    directions = polyline.vertex_directions
    return (polyline.points + offsets.down[:, None] * directions,
            polyline.points - offsets.up[:, None] * directions)


# ----------------------------------------------------------------------------------------
# Intersection tests
# ----------------------------------------------------------------------------------------

def segments_cross_triangles(starts, ends, triangles, tolerance=1e-9):
    """Vectorized Moller-Trumbore: does segment k pass through the interior of triangle k?"""
    direction = ends - starts
    edge1 = triangles[:, 1] - triangles[:, 0]
    edge2 = triangles[:, 2] - triangles[:, 0]

    h = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, h)
    valid = np.abs(determinant) > tolerance
    inverse = np.where(valid, 1.0 / np.where(valid, determinant, 1.0), 0.0)

    s = starts - triangles[:, 0]
    u = inverse * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, edge1)
    v = inverse * np.einsum("ij,ij->i", direction, q)
    t = inverse * np.einsum("ij,ij->i", edge2, q)

    return (valid & (u > tolerance) & (v > tolerance) & (u + v < 1.0 - tolerance)
            & (t > tolerance) & (t < 1.0 - tolerance))


def triangles_intersect(first, second):
    """Element-wise intersection test of two (P, 3, 3) triangle arrays."""
    hits = np.zeros(len(first), dtype=bool)
    for a, b in ((first, second), (second, first)):
        for corner in range(3):
            hits |= segments_cross_triangles(a[:, corner], a[:, (corner + 1) % 3], b)
    return hits


def quads_intersect(first, second):
    """Element-wise intersection test of two (P, 4, 3) arrays of planar quads."""
    halves = lambda quads: (quads[:, [0, 1, 2]], quads[:, [0, 2, 3]])
    hits = np.zeros(len(first), dtype=bool)
    for a in halves(first):
        for b in halves(second):
            hits |= triangles_intersect(a, b)
    return hits


def non_adjacent_pairs(count):
    """Index pairs (a, b), a < b, of strips that do not share an edge in a closed band."""
    a, b = np.triu_indices(count, k=2)
    keep = ~((a == 0) & (b == count - 1))
    return a[keep], b[keep]


def ray_crosses_segment(origin, direction, start, end):
    """Does the ray origin + x direction (x >= 0) cross the segment (start, end)?"""
    segment = end - start
    system = np.stack([direction, -segment], axis=1)
    (x, y), *_ = np.linalg.lstsq(system, start - origin, rcond=None)

    gap = np.linalg.norm(origin + x * direction - (start + y * segment))
    return gap <= LINE_HIT_TOLERANCE and x >= 0.0 and 0.0 <= y <= 1.0


def point_segment_distance(point, start, end):
    segment = end - start
    t = np.clip((point - start) @ segment / max(segment @ segment, EPSILON), 0.0, 1.0)
    return np.linalg.norm(point - (start + t * segment))


# ----------------------------------------------------------------------------------------
# Construction loop
# ----------------------------------------------------------------------------------------

def evaluate_offsets(polylines, chains, caps, settings):
    """
    Offsets for the given per-polyline caps, and the problems they cause. Returns the offsets,
    the set of (polyline, edge) strips that intersect a non-adjacent strip of the same part,
    and the polylines whose end strips fold over their junction line.
    """
    offsets = [offset_polyline(polyline, cap, cap) for polyline, cap in zip(polylines, caps)]
    match_junction_offsets(polylines, offsets)

    boundaries = PartBoundaries(None, polylines, offsets, chains)
    colliding = set()
    for part in chains:
        strips = boundaries.chain_strips(part)
        a, b = non_adjacent_pairs(len(strips))
        if len(a) == 0:
            continue

        quads = np.array([quad for _, _, quad in strips])
        for k in np.flatnonzero(quads_intersect(quads[a], quads[b])):
            colliding.add(strips[a[k]][:2])
            colliding.add(strips[b[k]][:2])

    folded = set()
    for index, (polyline, offset) in enumerate(zip(polylines, offsets)):
        points, directions = polyline.points, polyline.vertex_directions
        last = len(points) - 1
        if last < 2:
            continue

        for inner, junction in ((1, 0), (last - 1, last)):
            inner_down = points[inner] + offset.down[inner] * directions[inner]
            if (point_segment_distance(inner_down, points[junction], np.zeros(3)) < settings.thin_edge_threshold
                    or ray_crosses_segment(points[junction], directions[junction], points[inner], inner_down)):
                folded.add(index)

    return offsets, colliding, folded


def offset_bisection(polylines, chains, settings):
    """
    Bisect each polyline's offset cap (uniformly over its vertices) between min_offset and
    max_offset: polylines with a problem shrink, the others grow. Returns the offsets of the
    last problem-free round, or None, plus the last round's problems.
    """
    count = len(polylines)
    lower = np.full(count, settings.min_offset)
    upper = np.full(count, settings.max_offset)
    current = upper.copy()
    best = None

    for _ in range(settings.offset_iterations):
        offsets, colliding, folded = evaluate_offsets(polylines, chains, current, settings)

        needs_shrink = np.zeros(count, dtype=bool)
        needs_shrink[list(folded)] = True
        needs_shrink[[index for index, _ in colliding]] = True

        if not needs_shrink.any():
            best = offsets
            if np.all(current >= settings.max_offset - 1e-9):
                break

        upper = np.where(needs_shrink, current, upper)
        lower = np.where(needs_shrink, lower, current)
        current = (lower + upper) / 2.0

        if np.all(upper - lower < settings.offset_tolerance) and best is not None:
            break

    return best, current, colliding, folded


def build_part_boundaries(arcs, face_counts, parameters, num_parts, settings):
    """
    Construct every part's band of contact and connecting strips and close it into a
    volume. Returns PartBoundaries (normalized coordinates) or None if the strips around
    some part cannot be made free of intersections.
    """
    parameters = parameters.reshape(-1, PARAMETERS_PER_FACE).copy()
    polylines = build_polylines(arcs, face_counts, parameters)
    chains = part_chains(polylines, num_parts)

    offsets, caps, colliding, folded = offset_bisection(polylines, chains, settings)

    # Fallback of the reference: shorten the contact segments that take part in a problem.
    if offsets is None:
        lengths = parameters[:, EXTENT_BACK] + parameters[:, EXTENT_FRONT]
        lower = np.full(len(parameters), settings.min_key_length)
        upper = lengths.copy()

        for _ in range(settings.key_shrink_iterations):
            involved = set()
            for index, edge in colliding:
                involved.update(polylines[index].faces_next_to_edge(edge))
            for index in folded:
                edge_faces = polylines[index].edge_faces
                involved.update([int(edge_faces[1]), int(edge_faces[-2])])

            shrink = np.zeros(len(parameters), dtype=bool)
            shrink[list(involved)] = True
            upper = np.where(shrink, lengths, upper)
            lower = np.where(shrink, lower, lengths)
            new_lengths = (lower + upper) / 2.0

            scale = new_lengths / np.maximum(lengths, EPSILON)
            parameters[:, EXTENT_BACK] *= scale
            parameters[:, EXTENT_FRONT] *= scale
            lengths = new_lengths

            polylines = build_polylines(arcs, face_counts, parameters)
            chains = part_chains(polylines, num_parts)
            candidate, colliding, folded = evaluate_offsets(polylines, chains, caps, settings)
            if not colliding and not folded:
                offsets = candidate
                break

    if offsets is None:
        return None

    boundaries = PartBoundaries(parameters, polylines, offsets, chains)
    boundaries.faces, boundaries.face_sources = interface_faces(boundaries, settings.reach)
    boundaries.volumes = [part_volume(boundaries, part, settings.reach) for part in sorted(chains)]
    return boundaries


# ----------------------------------------------------------------------------------------
# 4. Output: interface faces and closed part volumes
# ----------------------------------------------------------------------------------------

def push_outward(points, reach):
    """Push points radially away from C_ref (the origin) by `reach`."""
    radial = points / np.maximum(np.linalg.norm(points, axis=-1, keepdims=True), EPSILON)
    return points + reach * radial


def unit(vector):
    return vector / max(np.linalg.norm(vector), EPSILON)


def polygon_normal(corners):
    """Unit normal of a planar polygon (Newell's method), or None if it is degenerate."""
    following = np.roll(corners, -1, axis=0)
    normal = np.sum(np.cross(corners, following), axis=0)
    norm = np.linalg.norm(normal)
    return normal / norm if norm > 1e-12 else None


def interface_faces(boundaries, reach):
    """
    Every face between two parts, normal pointing from P_j into P_i: per polyline edge, the
    strip ("contact" or "connecting"), the triangle joining its inner edge to C_ref ("core")
    and the quad pushing its outer edge past the mesh ("outer"). Also returns the
    (polyline index, edge) each face comes from.
    """
    faces, sources = [], []
    for index, (polyline, offsets) in enumerate(zip(boundaries.polylines, boundaries.offsets)):
        down, up = strip_rings(polyline, offsets)
        extended = push_outward(up, reach)

        for edge, face in enumerate(polyline.edge_faces):
            a, b = edge, edge + 1
            along = polyline.points[b] - polyline.points[a]
            into_part_i = np.cross(along, polyline.edge_offsets[edge])   # part_i is on the left
            kind = "contact" if face >= 0 else "connecting"

            pieces = [
                (kind, np.array([down[a], down[b], up[b], up[a]])),
                ("core", np.array([down[a], down[b], np.zeros(3)])),
                ("outer", np.array([up[a], up[b], extended[b], extended[a]])),
            ]
            for piece_kind, corners in pieces:
                normal = polygon_normal(corners)
                if np.linalg.norm(corners[1] - corners[0]) < 1e-9 or normal is None:
                    continue                      # collapsed edge
                if normal @ into_part_i < 0.0:
                    normal = -normal
                faces.append(ContactFace(polyline.part_i, polyline.part_j, corners, normal, piece_kind))
                sources.append((index, edge))

    return faces, sources


def part_volume(boundaries, part, reach):
    inner, outer = [], []
    for index, forward in boundaries.chains[part]:
        down, up = strip_rings(boundaries.polylines[index], boundaries.offsets[index])
        if not forward:
            down, up = down[::-1], up[::-1]
        inner.append(down[:-1])                   # the last point starts the next polyline
        outer.append(up[:-1])

    inner, outer = np.vstack(inner), np.vstack(outer)
    return PartVolume(part, np.zeros(3), inner, outer, push_outward(outer, reach))
