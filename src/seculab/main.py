import seculab.constants as c
from seculab.bodies import Object, Position, System

if __name__ == "__main__":
    system = System()

    # Primary body
    system.add(
        Object(mass=1.0 * c.SOLAR_MASS, pos=c.AU * Position(x=1.0, y=0.0, z=0.0))
    )

    # Secondary body
    system.add(
        Object(mass=0.5 * c.SOLAR_MASS, pos=c.AU * Position(x=-1.0, y=0.0, z=0.0))
    )

    # Tertiary body
    system.add(
        Object(mass=0.2 * c.SOLAR_MASS, pos=c.AU * Position(x=0.0, y=5.0, z=2.0))
    )

    for i in range(len(system.objects)):
        print(f"Object {i:.0f}:")
        print(f"  mass = {system[i].mass:.2e}")
        print(f"  x = {system[i].pos.x:.2e}")
        print(f"  y = {system[i].pos.y:.2e}")
        print(f"  z = {system[i].pos.z:.2e}")
