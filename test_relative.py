
import numpy as np

from reconstruction.depthmap import relative_to_pseudo_depth

relative = np.array([
    [0.9, 0.8, 0.7],
    [0.6, 0.5, 0.4],
    [0.3, 0.2, 0.1]
], dtype=np.float32)

pseudo = relative_to_pseudo_depth(relative)

print("Relative depth:")
print(relative)

print("\nPseudo depth:")
print(pseudo)
