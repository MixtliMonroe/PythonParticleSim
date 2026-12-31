import numpy as np
import numpy.typing as npt
from typing import TypeAlias

Numeric: TypeAlias = int | float | np.integer | np.floating


# Define some numeric check
def isnumeric(value):
    """Return whether a value is one of the supported numeric scalar types.

    Parameters:
        value (object): Value to check.

    Returns:
        bool: Whether value is numeric.
    """
    return isinstance(value, Numeric)


# Define some valid vector check method
def _valid_3d_vector(vector):
    """Validate and copy a numeric 3D vector.

    Parameters:
        vector (array-like): Vector to validate; must have shape (3,).

    Returns:
        np.ndarray: Copy of the validated vector.
    """
    try:
        vector = np.asarray(vector)
    except:
        raise TypeError(
            f"Invalid type to be interpreted as 3D vector, got {type(vector)}."
        )

    if vector.shape != (3,):
        raise ValueError(f"Expected 1D vector with shape (3,), got {vector.shape}.")

    if not issubclass(vector.dtype.type, Numeric):
        raise TypeError(f"Expected a numeric vector, got {vector.dtype}.")

    return vector.copy()


class Particle:
    """
    A spherical particle with position, velocity, mass, and radius.

    Attributes:
        position (np.ndarray): Numeric position vector with shape (3,).
        velocity (np.ndarray): Numeric velocity vector with shape (3,).
        mass (numeric): Non-negative particle mass.
        radius (numeric): Non-negative particle radius.
    """

    default_position: np.ndarray = np.array([0.0, 0.0, 0.0])
    default_velocity: np.ndarray = np.array([0.0, 0.0, 0.0])
    default_mass: Numeric = 1.0
    defualt_radius: Numeric = 1.0

    def __init__(
        self,
        position: npt.ArrayLike | None = None,
        velocity: npt.ArrayLike | None = None,
        mass: Numeric | None = None,
        radius: Numeric | None = None,
    ):
        """
        Initialise a particle.

        Parameters:
            position (array-like or None): Initial numeric position with shape (3,). Defaults to [0.0, 0.0, 0.0].
            velocity (array-like or None): Initial numeric velocity with shape (3,). Defaults to [0.0, 0.0, 0.0].
            mass (numeric or None): Non-negative particle mass. Defaults to 1.0.
            radius (numeric or None): Non-negative particle radius. Defaults to 1.0.
        """
        if position is None:
            position = Particle.default_position.copy()
        self.set_position(position)

        if velocity is None:
            velocity = Particle.default_velocity.copy()
        self.set_velocity(velocity)

        if mass is None:
            mass = Particle.default_mass
        self.set_mass(mass)

        if radius is None:
            radius = Particle.defualt_radius
        self.set_radius(radius)

    def __str__(self):
        """Return a readable description of the particle.

        Returns:
            str: Particle position, velocity, mass, and radius.
        """
        string = (
            f"position: {self.position}\n"
            + f"velocity: {self.velocity}\n"
            + f"mass: {self.mass}\n"
            + f"radius: {self.radius}\n"
        )
        return string

    def set_position(self, x):
        """
        Set the particle's position.

        Parameters:
            x (array-like): New numeric position; must have shape (3,).
        """
        self.position = _valid_3d_vector(x)

    def change_position(self, dx):
        """Displace the particle by a 3D vector.

        Parameters:
            dx (array-like): Numeric displacement vector with shape (3,).
        """
        self.position += _valid_3d_vector(dx)

    def set_velocity(self, v):
        """Set the particle's velocity.

        Parameters:
            v (array-like): New numeric velocity vector with shape (3,).
        """
        self.velocity = _valid_3d_vector(v)

    def change_velocity(self, dv):
        """Change the particle's velocity by a 3D vector.

        Parameters:
            dv (array-like): Numeric velocity change with shape (3,).
        """
        self.velocity += _valid_3d_vector(dv)

    def set_mass(self, mass):
        """Set the particle's non-negative mass.

        Parameters:
            mass (numeric): New particle mass.
        """
        if not isnumeric(mass):
            raise TypeError(f"Expected numeric mass, got {type(mass)}.")

        if mass < 0:
            raise ValueError("Unphysical negative mass.")

        self.mass = mass

    def set_radius(self, radius):
        """Set the particle's non-negative radius.

        Parameters:
            radius (numeric): New particle radius.
        """
        if not isnumeric(radius):
            raise TypeError(f"Expected numeric radius, got {type(radius)}.")

        if radius < 0:
            raise ValueError("Unphysical negative radius.")

        self.radius = radius


class OctTree:
    """Represent a node in an octree.

    Attributes:
        min_size (float): Minimum size of a region before subdivision stops.
        max_lifespan (int): Maximum lifespan configured for the node.
        life_countdown (int): Remaining lifespan; initialized to -1.
        region (object or None): Region represented by this node.
        parent (OctTree or None): Parent node, if any.
        children (list): Eight child-node slots.
        objects (list): Objects stored in this node.
    """

    def __init__(self, min_size=1.0, max_lifespan=8):
        """Initialize an empty octree node.

        Parameters:
            min_size (float): Minimum region size. Defaults to 1.0.
            max_lifespan (int): Maximum configured lifespan. Defaults to 8.
        """
        self.min_size = min_size
        self.max_lifespan = max_lifespan
        self.life_countdown = -1
        self.region = None
        self.parent = None
        self.children = [None for _ in range(8)]
        self.objects = []


class ParticleSim:
    """
    Simulate particles moving under gravity and colliding with each other and boundaries.

    Attributes:
        particles (list): Particles in the simulation.
        gravity (np.ndarray): Numeric gravity vector with shape (3,).
        cor (numeric): Coefficient of restitution, between 0 and 1.
        dims (np.ndarray): Non-negative boundary dimensions with shape (3,).
        time (float): Elapsed simulation time.
    """

    default_gravity: np.ndarray = np.array([0.0, 0.0, 0.0])
    default_cor: Numeric = 1.0
    default_dims: np.ndarray = np.array([10.0, 10.0, 10.0])

    def __init__(
        self,
        particles: npt.ArrayLike | None = None,
        gravity: npt.ArrayLike | None = None,
        cor: Numeric | None = None,
        dims: npt.ArrayLike | None = None,
    ):
        """Initialize a particle simulation.

        Parameters:
            particles (array-like or None): Initial particles. Defaults to no particles.
            gravity (array-like or None): Numeric gravity vector with shape (3,). Defaults to [0.0, 0.0, 0.0].
            cor (numeric or None): Coefficient of restitution from 0 to 1. Defaults to 1.0.
            dims (array-like or None): Non-negative boundary dimensions with shape (3,). Defaults to [10.0, 10.0, 10.0].
        """
        self.particles = []
        if particles is not None:
            self.add_particles(particles)

        if cor is None:
            cor = ParticleSim.default_cor
        self.set_cor(cor)

        if dims is None:
            dims = ParticleSim.default_dims
        dims = _valid_3d_vector(dims)
        self.set_boundaries(dims[0], dims[1], dims[2])

        if gravity is None:
            gravity = ParticleSim.default_gravity
        self.set_gravity(gravity)

        self.time = 0.0

    def _check_valid_array_of_particles(self, arr):
        """Validate a one-dimensional collection of particles.

        Parameters:
            arr (array-like): Collection containing only Particle instances.

        Returns:
            list: Validated particles as a list.
        """
        try:
            arr = np.asarray(arr)
        except:
            raise TypeError(f"Expected an array-like object, got {type(arr)}")

        if arr.ndim != 1:
            raise ValueError(f"Expected flat array, got {arr.ndim} dimensions.")

        if not all([isinstance(x, Particle) for x in arr]):
            bad_types = sorted(
                {type(x).__name__ for x in arr if not isinstance(x, Particle)}
            )
            raise TypeError(
                f"Expected array containing only Particle objects, got types {bad_types}"
            )

        return arr.tolist()

    def add_particles(self, particles):
        """Add particles and update collision and phase-space state.

        Parameters:
            particles (array-like): One-dimensional collection of Particle instances.
        """
        self._check_valid_array_of_particles(particles)

        self.particles.extend(particles)
        self._collide_particles_pairwise()

        # Get initial variance in each direction of x, y and z in position and momentum space to obtain an aspect ratio used in entropy calculation
        pos_var = np.var([P.position for P in self.particles], axis=0)

        # Using Maxwell-Boltzmann distribution to estimate the variance in momentum
        mean_mass = np.mean([P.mass for P in self.particles])
        mom_var = ((3 * np.pi - 8) / np.pi) * (
            (2 / 3)
            * mean_mass
            * self.get_total_energy(reference_0_gpe=self._point_of_lowest_gpe)
            / len(self.particles)
        ) ** 2
        mom_var *= np.ones(3)

        self._phasespace_aspect_ratio = np.sqrt(pos_var / mom_var)

    def set_gravity(self, gravity):
        """Set the simulation's gravity vector.

        Parameters:
            gravity (array-like): Numeric gravity vector with shape (3,).
        """
        gravity = _valid_3d_vector(gravity)

        self.gravity = gravity

        self._point_of_lowest_gpe = np.where(np.sign(self.gravity) == 1, self.dims, 0)

    def set_cor(self, cor):
        """Set the coefficient of restitution.

        Parameters:
            cor (numeric): Coefficient of restitution between 0 and 1, inclusive.
        """
        if not isnumeric(cor):
            raise TypeError(
                f"Expected numeric coefficient of restitution, got {type(cor)}."
            )

        if (cor < 0) or (cor > 1):
            raise ValueError(
                f"Unphysical coefficient of restitution. Expected 0 <= cor <= 1, got {cor}"
            )

        self.cor = cor

    def set_boundaries(self, width, height, depth):
        """Set the non-negative dimensions of the simulation boundaries.

        Parameters:
            width (numeric): Width of the simulation region.
            height (numeric): Height of the simulation region.
            depth (numeric): Depth of the simulation region.
        """
        # Width type checking
        if not isnumeric(width):
            raise TypeError(f"Expected numeric width, got {type(width)}.")

        if width < 0:
            raise ValueError(f"Unphysical negative width.")

        # Height type checking
        if not isnumeric(height):
            raise TypeError(f"Expected numeric height, got {type(height)}.")

        if height < 0:
            raise ValueError(f"Unphysical negative height.")

        # Height type checking
        if not isnumeric(depth):
            raise TypeError(f"Expected numeric depth, got {type(depth)}.")

        if depth < 0:
            raise ValueError(f"Unphysical negative depth.")

        self.dims = np.array([width, height, depth])

    def get_total_KE(self):
        """Calculate the total kinetic energy of the particles.

        Returns:
            numeric: Sum of the particles' kinetic energies.
        """
        return (1 / 2) * sum(
            [particle.mass * sum(particle.velocity**2) for particle in self.particles]
        )

    def get_total_GPE(self, reference_0_gpe=np.array([0.0, 0.0, 0.0])):
        """Calculate the total gravitational potential energy.

        Parameters:
            reference_0_gpe (array-like): Position at which potential energy is zero.
                Defaults to the origin.

        Returns:
            numeric: Total gravitational potential energy.
        """
        return -sum(
            [
                particle.mass
                * sum(self.gravity * (particle.position - reference_0_gpe))
                for particle in self.particles
            ]
        )

    def get_total_energy(self, reference_0_gpe=np.array([0.0, 0.0, 0.0])):
        """Calculate the total kinetic and gravitational potential energy.

        Parameters:
            reference_0_gpe (array-like): Position at which potential energy is zero.
                Defaults to the origin.

        Returns:
            numeric: Total energy.
        """
        return self.get_total_KE() + self.get_total_GPE(reference_0_gpe)

    def get_temperature(self, k_B=1.380649e-23):
        """Estimate the simulation temperature from its average kinetic energy.

        Parameters:
            k_B (numeric): Boltzmann constant. Defaults to 1.380649e-23.

        Returns:
            numeric: Estimated temperature.
        """
        average_KE = self.get_total_KE() / len(self.particles)
        return (2 * average_KE) / (3 * k_B)

    def get_entropy(self, h=6.62607015e-34, k_B=1.380649e-23):
        """Estimate entropy from the particles' phase-space distribution.

        Parameters:
            h (numeric): Planck constant. Defaults to 6.62607015e-34.
            k_B (numeric): Boltzmann constant. Defaults to 1.380649e-23.

        Returns:
            numeric: Estimated entropy.
        """
        # Use standard deviation to define the aspect ratio of each position space phase space cell
        delta_q = np.sqrt(h * self._phasespace_aspect_ratio)
        # Relate the dimensions of momentum phase space cell using the uncertainty principle dx*dp = h
        delta_p = h / delta_q

        # Scale particle positions and momenta to obtain the index of the phase space bin they exist in
        pos_bins = (np.array([P.position for P in self.particles]) / delta_q).astype(
            dtype=int
        )
        mom_bins = (
            np.floor(np.array([P.velocity * P.mass for P in self.particles]) / delta_p)
        ).astype(dtype=int)

        # Obtain the distribution of particles in bins
        phase_space_bins = {}
        for pos_bin, mom_bin in zip(pos_bins, mom_bins):
            bin_key = tuple(np.concat((pos_bin, mom_bin)))

            if bin_key in phase_space_bins:
                phase_space_bins[bin_key] += 1
            else:
                phase_space_bins[bin_key] = 1

        # Calculate Shannon entropy
        print([x for (_, x) in phase_space_bins.items()])
        shannon_entropy = 0.0
        N_total = len(self.particles)

        for count in phase_space_bins.values():
            p_i = count / N_total
            shannon_entropy -= p_i * np.log(p_i)

        # Convert to physical entropy
        S = N_total * k_B * shannon_entropy
        return S

    def update_state(self, dt=1e-3):
        """Advance the simulation by one time step.

        Parameters:
            dt (numeric): Duration of the time step. Defaults to 1e-3.
        """
        for P in self.particles:
            P.change_position(P.velocity * dt + self.gravity / 2 * dt**2)
            P.change_velocity(self.gravity * dt)
        self._boundary_conditions()
        self._collide_particles_pairwise()

        self.time += dt

    def _collide_particles_pairwise(self):
        """
        Check all particle pairs and apply collisions where needed.
        """

        for i in range(len(self.particles)):
            for j in range(i + 1, len(self.particles)):
                particle1 = self.particles[i]
                particle2 = self.particles[j]
                if (
                    sum((particle1.position - particle2.position) ** 2)
                    <= (particle1.radius + particle2.radius) ** 2
                ):
                    self._collide_pair(particle1, particle2)

    def _collide_pair(self, particle1, particle2):
        """Apply the collision response between two particles.

        Parameters:
            particle1 (Particle): First particle in the colliding pair.
            particle2 (Particle): Second particle in the colliding pair.
        """
        # Calculate the normal impulse
        reduced_mass = (
            particle1.mass * particle2.mass / (particle1.mass + particle2.mass)
        )
        collision_normal = (particle2.position - particle1.position) / np.linalg.norm(
            particle2.position - particle1.position
        )  # Normalised
        relative_velocity = particle2.velocity - particle1.velocity
        normal_impulse = (
            reduced_mass * (1 + self.cor) * np.dot(relative_velocity, collision_normal)
        )

        # Update velocities
        deltaV1 = (normal_impulse / particle1.mass) * collision_normal
        deltaV2 = -(normal_impulse / particle2.mass) * collision_normal
        particle1.change_velocity(deltaV1)
        particle2.change_velocity(deltaV2)

        # Snap particles apart so that the numerics don't cause them to clip
        # Keeping the centre of mass constant
        total_mass = particle1.mass + particle2.mass
        sum_radii = particle1.radius + particle2.radius
        centre_of_mass = (
            particle1.mass * particle1.position + particle2.mass * particle2.position
        ) / total_mass
        particle1.set_position(
            centre_of_mass - collision_normal * sum_radii * particle2.mass / total_mass
        )
        particle2.set_position(
            centre_of_mass + collision_normal * sum_radii * particle1.mass / total_mass
        )

    def _boundary_conditions(self):
        """Apply collisions with the simulation's six boundary planes."""

        for particle in self.particles:
            # Along each x,y,z axis
            for i in range(3):
                # Perpendicular kinematics
                v_perp = particle.velocity[i]
                a_perp = self.gravity[i]

                # Bounce off wall at x,y,z = 0
                if particle.position[i] - particle.radius < 0:
                    # Check if particle is resting on boundary
                    if np.abs(v_perp) < 1e-8:
                        particle.velocity[i] = 0.0
                        particle.position[i] = particle.radius

                    else:
                        # Displacement since impact
                        penetration_depth = particle.position[i] - particle.radius

                        if np.abs(a_perp) > 1e-10:
                            # Finding the impact velocity at boundary
                            v_impact_squared = (
                                v_perp**2 - 2 * a_perp * penetration_depth
                            )
                            v_impact = -np.sqrt(max(v_impact_squared, 0.0))

                            # Finding the time the particle spent across the boundary
                            penetration_time = (v_perp - v_impact) / a_perp

                        else:  # No acceleration case
                            v_impact = v_perp
                            penetration_time = (
                                penetration_depth / v_perp if v_perp != 0.0 else 0.0
                            )

                        # Velocity after impact
                        v_bounce = v_impact * -self.cor

                        # Predicted end-of-timestep position
                        pos_bounce = (
                            particle.radius
                            + v_bounce * penetration_time
                            + 0.5 * a_perp * penetration_time**2
                        )

                        # Set position and velocity at the end of the timestep
                        particle.velocity[i] = (
                            v_bounce + a_perp * penetration_time
                            if pos_bounce - particle.radius >= 0.0
                            else 0.0
                        )
                        particle.position[i] = (
                            pos_bounce
                            if pos_bounce - particle.radius >= 0.0
                            else particle.radius
                        )

                # Bounce off wall at x,y,z = width,height,depth
                elif particle.position[i] + particle.radius > self.dims[i]:
                    # Check if particle is resting on boundary
                    if np.abs(v_perp) < 1e-8:
                        particle.velocity[i] = 0.0
                        particle.position[i] = self.dims[i] - particle.radius

                    else:
                        # Displacement since impact
                        penetration_depth = particle.position[i] - (
                            self.dims[i] - particle.radius
                        )

                        if np.abs(a_perp) > 1e-10:
                            # Finding the impact velocity at boundary
                            v_impact_squared = (
                                v_perp**2 - 2 * a_perp * penetration_depth
                            )
                            v_impact = np.sqrt(max(v_impact_squared, 0.0))

                            # Finding the time the particle spent across the boundary
                            penetration_time = (v_perp - v_impact) / a_perp

                        else:  # No acceleration case
                            v_impact = v_perp
                            penetration_time = (
                                penetration_depth / v_perp if v_perp != 0 else 0
                            )

                        # Velocity after impact
                        v_bounce = v_impact * -self.cor

                        # Predicted end-of-timestep position
                        pos_bounce = (
                            (self.dims[i] - particle.radius)
                            + v_bounce * penetration_time
                            + 0.5 * a_perp * penetration_time**2
                        )

                        # Set position and velocity at the end of the timestep, accounting for negligible bounce
                        particle.velocity[i] = (
                            v_bounce + a_perp * penetration_time
                            if pos_bounce + particle.radius <= self.dims[i]
                            else 0.0
                        )
                        particle.position[i] = (
                            pos_bounce
                            if pos_bounce + particle.radius <= self.dims[i]
                            else self.dims[i] - particle.radius
                        )
