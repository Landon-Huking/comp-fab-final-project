"""
Top-level pipeline: bmesh + part directions -> final interface faces and part volumes.

    1. Fit the reference sphere and normalize the shape to the unit sphere   (sphere.py)
    2. Partition the sphere into boundary arcs between parts                 (contacts.py)
    3. Kinematic design: differential evolution on E_kinematic               (search_kinematic_designs)
    4. Close each candidate into part volumes: connecting faces, inner edges
       joined to C_ref, outer edges pushed past the mesh                     (volumes.py)
    5. Geometry realization on those faces + Algorithm 1                     (realization.py)
    6. If no candidate survives, shrink l_max and repeat from step 3
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .contacts import (ANGLE, EXTENT_BACK, EXTENT_FRONT, PARAMETERS_PER_FACE, POSITION, ContactFace,
                       contact_face_geometry, face_contacts, parameter_bounds, sample_boundary_arcs)
from .volumes import ConstructionSettings
from .evolution import differential_evolution
from .kinematics import (ZERO_TOLERANCE, contact_matrix, is_full_rank, kinematic_energy, orthogonal_complement,
                         target_motion)
from .realization import realize_candidate


@dataclass
class DesignSettings:
    """All lengths are in units of the reference sphere radius R."""

    arc_resolution_degrees: float = 1.0
    arc_end_margin: float = 0.1                # fraction of each arc kept free at its ends
    offset_widths: tuple = (-0.1, 0.3)         # w0, w1
    max_extent: float = 0.4                    # l_max
    min_faces_per_pair: int = 2                # n_ij starts here (1 face per pair never locked)
    max_faces_per_pair: int = 5                # M

    population_size: int = 40
    generations: int = 300
    mutation: float = 0.6                      # F
    crossover: float = 0.9                     # CR
    seeds: tuple = (0, 1, 2)
    target_candidates: int = 15                # stop searching once this many members are valid
                                               # (most fail to close into part volumes)
    patience: int = 60                         # stop a DE run after this many stagnant generations

    min_thickness: float = 0.12                # tau_d, in units of R (independent of the mesh's
                                               # extent, so a small reference sphere is not penalized)
    min_dihedral_degrees: float = 25.0         # tau_a
    max_repair_steps: int = 10
    repair_shrink: float = 0.75                # extent scale per step for colliding faces
    repair_shift: float = 0.05                 # arc-position shift per step for fragile faces
    extent_shrink_factor: float = 0.75         # l_max <- factor * l_max when realization fails
    max_extent_retries: int = 4

    # Closing the part volumes (volumes.py)
    construction_max_offset: float = 0.4       # strip offset (inward and outward), bisected
    construction_min_offset: float = 0.15      # down to this when strips collide
    thin_edge_threshold: float = 0.03          # end strip vs. its junction-to-C_ref line
    outer_reach_factor: float = 2.0            # outer ring pushed out by this x bbox diagonal
    contact_clip_radius: float = 1.1           # without a mesh, Algorithm 1 keeps contacts in
                                               # this ball (the proxies reach |w0| = 0.1 out)

    def construction(self, reach):
        return ConstructionSettings(max_offset=self.construction_max_offset,
                                    min_offset=self.construction_min_offset,
                                    thin_edge_threshold=self.thin_edge_threshold,
                                    reach=reach)


@dataclass
class AssemblyDesign:
    """
    Result in the input mesh's coordinates.

    faces holds every face between two parts after the volumes are closed, tagged by kind:
    "contact" (the designed sliding faces), "connecting", "core" (joined to C_ref) and
    "outer" (pushed past the mesh). volumes holds each part's boundary (PartVolume).
    """

    sphere_center: np.ndarray
    sphere_radius: float
    directions: np.ndarray                     # (K, 3) unit disassembly directions
    faces: list                                # ContactFace list; corners in mesh coordinates
    volumes: list                              # PartVolume per part; mesh coordinates
    face_counts: dict                          # (i, j) -> n_ij
    parameters: np.ndarray                     # (F, 4) final face parameters (normalized)

    def faces_of_kind(self, *kinds):
        return [face for face in self.faces if face.kind in kinds]


# ----------------------------------------------------------------------------------------
# Kinematic design
# ----------------------------------------------------------------------------------------

def initial_population(face_counts, population_size, max_extent, rng):
    """
    Contact centers evenly spaced along their arcs (jittered within their slot so the
    members differ), random angles in [-pi, pi) and random extents in [0, l_max].
    """
    slot_index = np.concatenate([np.arange(count) for count in face_counts])
    slot_count = np.repeat(face_counts, face_counts)
    shape = (population_size, len(slot_index))

    population = np.empty(shape + (PARAMETERS_PER_FACE,))
    population[..., POSITION] = (slot_index + rng.random(shape)) / slot_count
    population[..., ANGLE] = rng.uniform(-np.pi, np.pi, shape)
    population[..., EXTENT_BACK] = rng.uniform(0.0, max_extent, shape)
    population[..., EXTENT_FRONT] = rng.uniform(0.0, max_extent, shape)

    return population.reshape(population_size, -1)


def search_kinematic_designs(arcs, complement_basis, num_parts, max_extent, settings, progress=None,
                             initial_counts=None):
    """
    Run differential evolution for a fixed set of face counts n_ij (all starting at
    settings.min_faces_per_pair),
    with several seeds. If no member is valid (E_kinematic = 0 and B~ full rank), randomly
    increase some n_ij (up to M) and try again. Returns the face counts and the valid
    parameter vectors. initial_counts (default all min_faces_per_pair) is where n_ij starts.

    progress(fraction, message), if given, is called every DE generation with the fraction
    of the worst-case search done; it may raise to abort the search.
    """
    rng = np.random.default_rng(settings.seeds[0])
    first_count = min(settings.min_faces_per_pair, settings.max_faces_per_pair)
    face_counts = (np.full(len(arcs), first_count, dtype=int) if initial_counts is None
                   else np.array(initial_counts, dtype=int))
    num_free_motions = complement_basis.shape[1]
    max_rounds = len(arcs) * (settings.max_faces_per_pair - first_count) + 1    # each round grows some n_ij
    search_round = 0

    while True:
        # A planar face blocks at most 3 motion DOFs, so B~ cannot have full rank before
        # 3 sum(n_ij) >= 6(K-1) - 1. Such face counts are skipped without optimizing.
        valid_members = []
        if 3 * face_counts.sum() >= num_free_motions:
            on_generation = None
            if progress:
                def on_generation(seed_index, generation, best, done=search_round):
                    run = (seed_index + generation / settings.generations) / len(settings.seeds)
                    progress((done + run) / max_rounds,
                             f"faces per pair {face_counts.tolist()}, seed {seed_index + 1}/"
                             f"{len(settings.seeds)}, generation {generation}, best E {best + 0.0:.3g}")

            valid_members = optimize_face_parameters(
                arcs, face_counts, complement_basis, num_parts, max_extent, settings, on_generation)
        search_round += 1

        if valid_members:
            return face_counts, valid_members

        can_grow = np.flatnonzero(face_counts < settings.max_faces_per_pair)
        if len(can_grow) == 0:
            return face_counts, []

        grow = can_grow[rng.random(len(can_grow)) < 0.5]
        face_counts[grow if len(grow) else rng.choice(can_grow, 1)] += 1


def optimize_face_parameters(arcs, face_counts, complement_basis, num_parts, max_extent, settings,
                             on_generation=None):
    """
    Differential evolution over the face parameters for fixed n_ij, one run per seed.
    A member is valid when E_kinematic = 0 (B~ in deadlock) and B~ has full column rank.
    on_generation(seed index, generation, best E_kinematic) is called every generation.
    """
    def sliding_rows(parameters):
        geometry = contact_face_geometry(arcs, face_counts, parameters, settings.offset_widths)
        return contact_matrix(*face_contacts(*geometry), num_parts)

    def fitness(parameters):
        return kinematic_energy(sliding_rows(parameters), complement_basis)

    bounds = parameter_bounds(face_counts.sum(), max_extent)
    valid_members = []

    for seed_index, seed in enumerate(settings.seeds):
        rng = np.random.default_rng(seed)
        population = initial_population(face_counts, settings.population_size, max_extent, rng)

        callback = None
        if on_generation:
            def callback(generation, scores):
                on_generation(seed_index, generation, float(scores.min()))

        population, scores = differential_evolution(
            fitness, population, bounds, rng, settings.generations,
            settings.mutation, settings.crossover, ZERO_TOLERANCE,
            settings.target_candidates, settings.patience, callback)

        valid_members += [member for member in population[scores <= ZERO_TOLERANCE]
                          if is_full_rank(sliding_rows(member), complement_basis)]
        if len(valid_members) >= settings.target_candidates:
            break

    return unique_rows(valid_members) if valid_members else []


def unique_rows(members):
    return list(np.unique(np.round(np.array(members), 9), axis=0))


# ----------------------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------------------

def design_assembly(bm, directions, settings=None, progress=None, accept=None):
    """Design a coordinate-motion assembly for a closed bmesh. Returns AssemblyDesign or None."""
    from .sphere import bounding_box_diagonal, center_of_mass_sphere, inside_test

    center, radius = center_of_mass_sphere(bm)
    return design_from_sphere(center, radius, directions, bounding_box_diagonal(bm), settings,
                              is_inside=inside_test(bm, center, radius), progress=progress,
                              accept=accept)


# Share of the progress bar given to the kinematic search in each l_max attempt; the rest
# goes to realizing its candidates.
SEARCH_SHARE = 0.85


def design_from_sphere(center, radius, directions, bounding_diagonal, settings=None, is_inside=None,
                       progress=None, accept=None, stats=None):
    """
    The design pipeline once the reference sphere is known. Everything is computed on the
    unit sphere (x = (x_world - C_ref) / R) and mapped back to mesh coordinates at the end.

    is_inside(points) -> bool mask tells which normalized points lie inside the shape; the
    parts only touch there. Without it, the ball of radius contact_clip_radius is used.

    progress(fraction in [0, 1], message), if given, is called regularly with a worst-case
    estimate of the work done. It may raise to abort the design (the exception propagates).

    accept(design) -> bool, if given, is the connectivity check (paper Sec. 5.3), which
    needs the booleaned parts: it gets each candidate that passed realization and Algorithm 1
    as an AssemblyDesign (mesh coordinates); a candidate it rejects is skipped.

    stats, a collections.Counter if given, collects why the design failed: the candidates
    the kinematic search found and how many each check rejected (see rejection_summary).
    """
    settings = settings or DesignSettings()
    if stats is None:
        stats = Counter()
    center = np.asarray(center, dtype=float)
    if is_inside is None:
        clip = settings.contact_clip_radius
        is_inside = lambda points: np.linalg.norm(points, axis=1) <= clip

    directions = np.array(directions, dtype=float)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    num_parts = len(directions)

    arcs = sample_boundary_arcs(directions, settings.arc_resolution_degrees, settings.arc_end_margin,
                                is_inside)
    complement_basis = orthogonal_complement(target_motion(directions))
    construction = settings.construction(settings.outer_reach_factor * bounding_diagonal / radius)

    attempts = settings.max_extent_retries + 1
    max_extent = settings.max_extent
    face_counts = None
    for attempt in range(attempts):
        def report(fraction, message, attempt=attempt):
            if progress:
                progress((attempt + fraction) / attempts, f"l_max try {attempt + 1}/{attempts}: {message}")

        # A retry resumes from the n_ij that gave the last kinematic candidates instead of
        # searching the smaller n_ij (which had no valid member) again.
        face_counts, candidates = search_kinematic_designs(
            arcs, complement_basis, num_parts, max_extent, settings,
            lambda fraction, message: report(SEARCH_SHARE * fraction, message), face_counts)

        if not candidates:
            stats[f"kinematic search: no valid candidate with up to {settings.max_faces_per_pair} "
                  f"faces per pair (l_max {max_extent:.3g})"] += 1
            return None
        stats["candidates"] += len(candidates)
        stats["l_max tries"] += 1

        for index, parameters in enumerate(candidates):
            report(SEARCH_SHARE + (1 - SEARCH_SHARE) * index / len(candidates),
                   f"building part volumes for candidate {index + 1}/{len(candidates)}")
            boundaries = realize_candidate(arcs, face_counts, parameters, num_parts,
                                           settings, construction, settings.min_thickness, is_inside, stats)
            if boundaries is not None:
                world_faces = [ContactFace(face.part_i, face.part_j, center + radius * face.corners,
                                           face.normal, face.kind)
                               for face in boundaries.faces]
                world_volumes = [volume.transformed(center, radius) for volume in boundaries.volumes]
                counts = {(arc.part_i, arc.part_j): int(count) for arc, count in zip(arcs, face_counts)}
                design = AssemblyDesign(center, radius, directions, world_faces, world_volumes,
                                        counts, boundaries.parameters)
                if accept is None:
                    return design
                report(SEARCH_SHARE + (1 - SEARCH_SHARE) * (index + 0.5) / len(candidates),
                       f"checking connectivity of candidate {index + 1}/{len(candidates)}")
                if accept(design):
                    return design
                stats["connectivity: Boolean cut gave the wrong number of large pieces"] += 1

        max_extent *= settings.extent_shrink_factor

    return None


def rejection_summary(stats):
    """One line describing why design_from_sphere found no design, from its stats."""
    candidates, tries = stats.get("candidates", 0), stats.get("l_max tries", 0)
    reasons = [f"{count} {reason}" if not reason.startswith("kinematic") else reason
               for reason, count in stats.most_common() if reason not in ("candidates", "l_max tries")]
    head = f"{candidates} candidate(s) over {tries} l_max tr{'y' if tries == 1 else 'ies'}" if tries else ""
    return "; ".join(filter(None, [head] + reasons)) or "no candidates"
