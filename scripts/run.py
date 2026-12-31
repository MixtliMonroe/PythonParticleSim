import numpy as np
import pygame
import matplotlib.pyplot as plt
from particlesim.simulation import Particle, ParticleSim


def rand_arange(min, max):
    assert max > min
    rand = np.random.rand()
    return (max - min) * rand + min


# Initialize pygame
pygame.init()

# Simulation parameters
width, height = 800, 600
FPS = 60
screen = pygame.display.set_mode((width, height))
pygame.display.set_caption("Particle Simulation")
clock = pygame.time.Clock()

# Create simulation
Simulation = ParticleSim()
Simulation.set_boundaries(width=width / 10, height=height / 10, depth=2)
Simulation.set_gravity(np.array([0.0, 10.0, 0.0]))
Simulation.set_cor(0.99)
Simulation.add_particles(
    [
        Particle(
            position=np.array(
                [rand_arange(1, width / 10 - 1), rand_arange(1, height / 10 - 1), 0.5]
            ),
            velocity=np.array([rand_arange(-10, 10), rand_arange(-10, 10), 0.0]),
            mass=1 + 2 * np.random.rand(),
            radius=1,
        )
        for _ in range(100)
    ]
)

entropy = []
running = True
while running:
    # Handle events
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    # Update simulation
    Simulation.update_state(dt=1 / FPS)

    # Print total entropy
    h = 1e4
    entropy.append(Simulation.get_entropy(h=h, k_B=1))
    print(Simulation.get_entropy(h=h, k_B=1))

    # Render
    screen.fill((255, 255, 255))

    m_max = max([P.mass for P in Simulation.particles])
    for particle in Simulation.particles:
        # Draw particle (project 3D position to 2D, using x-y plane)
        x = int(particle.position[0] * 10)
        y = int(particle.position[1] * 10)
        radius = int(particle.radius * 10)
        pygame.draw.circle(
            screen, (0, 0, (1 - particle.mass / m_max) * 255), (x, y), radius
        )

    pygame.display.flip()
    clock.tick(FPS)

pygame.quit()

plt.plot(entropy)
plt.ylabel("Entropy")
plt.xlabel("Simulation Ticks")
plt.show()
