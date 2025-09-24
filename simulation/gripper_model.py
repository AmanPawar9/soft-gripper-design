import numpy as np
import taichi as ti
import math

def create_gripper_particles(morph_params: dict, dx: float = 0.005) -> tuple:
    """
    Procedurally generates the initial positions and properties of particles
    for a three-fingered soft gripper based on morphological parameters.
    
    Creates a realistic gripper geometry with internal pneumatic chambers
    and proper finger curvature.

    Args:
        morph_params (dict): A dictionary of morphology parameters like
                             'finger_length', 'finger_width', 'chamber_height', etc.
        dx (float): Particle spacing for discretization

    Returns:
        tuple: A tuple containing:
            - np.ndarray: An array of particle positions (N, 3).
            - np.ndarray: An array of booleans (N,) indicating which particles
                          are actuator chamber surfaces.
            - np.ndarray: Material types for each particle (0=gripper, 1=object)
    """
    print("Generating gripper particles with parameters:", morph_params)
    
    finger_length = morph_params['finger_length']
    finger_width = morph_params['finger_width'] 
    chamber_height = morph_params['chamber_height']
    chamber_wall = morph_params['chamber_wall']
    base_curvature = morph_params['base_curvature']
    
    # Create a single finger with internal chamber
    particles_per_finger = []
    actuator_flags_per_finger = []
    
    # Define finger geometry - create a curved finger with internal chamber
    num_segments = int(finger_length / dx)
    num_width = int(finger_width / dx)
    num_height = int((finger_width + chamber_height) / dx)
    
    for segment in range(num_segments):
        # Apply curvature - simple exponential curve
        t = segment / num_segments
        curve_offset = base_curvature * t * t * finger_length
        
        segment_particles = []
        segment_actuator_flags = []
        
        y_pos = t * finger_length
        
        for w in range(num_width):
            for h in range(num_height):
                x_offset = (w - num_width/2) * dx
                z_offset = (h - num_height/2) * dx + curve_offset
                
                pos = np.array([x_offset, y_pos, z_offset])
                
                # Check if this particle is inside the pneumatic chamber
                chamber_x_min = -finger_width/3
                chamber_x_max = finger_width/3  
                chamber_z_min = -chamber_height/2
                chamber_z_max = chamber_height/2
                
                is_chamber = (chamber_x_min <= x_offset <= chamber_x_max and 
                             chamber_z_min <= z_offset <= chamber_z_max and
                             segment > num_segments * 0.1)  # Chamber starts after base
                
                # Only add particle if it's part of the gripper body (not empty chamber)
                is_wall = not is_chamber
                if chamber_x_min - chamber_wall <= x_offset <= chamber_x_max + chamber_wall and \
                   chamber_z_min - chamber_wall <= z_offset <= chamber_z_max + chamber_wall:
                    # This is chamber wall region
                    if is_chamber:
                        continue  # Skip empty chamber interior
                
                segment_particles.append(pos)
                # Actuator flag: particles on chamber inner surface
                segment_actuator_flags.append(is_chamber or 
                    (abs(x_offset - chamber_x_min) < dx or abs(x_offset - chamber_x_max) < dx or
                     abs(z_offset - chamber_z_min) < dx or abs(z_offset - chamber_z_max) < dx))
        
        if segment_particles:
            particles_per_finger.append(np.array(segment_particles))
            actuator_flags_per_finger.append(np.array(segment_actuator_flags))
    
    # Combine all segments for one finger
    if particles_per_finger:
        single_finger_particles = np.vstack(particles_per_finger) 
        single_finger_actuator = np.concatenate(actuator_flags_per_finger)
    else:
        single_finger_particles = np.empty((0, 3))
        single_finger_actuator = np.empty(0, dtype=bool)
    
    # Create palm base
    palm_particles = []
    palm_actuator_flags = []
    palm_radius = finger_width * 1.5
    palm_height = chamber_wall * 2
    
    palm_num = int(palm_radius * 2 / dx)
    for i in range(palm_num):
        for j in range(palm_num):
            for k in range(int(palm_height / dx)):
                x = (i - palm_num/2) * dx
                z = (j - palm_num/2) * dx  
                y = -k * dx
                
                # Check if inside circular palm
                if x*x + z*z <= palm_radius*palm_radius:
                    palm_particles.append([x, y, z])
                    palm_actuator_flags.append(False)  # Palm doesn't actuate
    
    palm_particles = np.array(palm_particles) if palm_particles else np.empty((0, 3))
    palm_actuator_flags = np.array(palm_actuator_flags) if palm_actuator_flags else np.empty(0, dtype=bool)
    
    # Create three fingers by rotating and positioning  
    all_gripper_particles = []
    all_actuator_flags = []
    
    # Add palm first
    if len(palm_particles) > 0:
        all_gripper_particles.append(palm_particles)
        all_actuator_flags.append(palm_actuator_flags)
    
    # Add three fingers
    for i in range(3):
        angle = i * 2 * math.pi / 3  # 120 degrees apart
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        
        # Rotation matrix around Y axis
        rotation_matrix = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
        
        # Rotate finger
        rotated_finger = single_finger_particles @ rotation_matrix.T
        
        # Position at palm edge
        finger_offset = np.array([cos_a * palm_radius * 0.8, 0, sin_a * palm_radius * 0.8])
        positioned_finger = rotated_finger + finger_offset
        
        all_gripper_particles.append(positioned_finger)
        all_actuator_flags.append(single_finger_actuator)
    
    # Combine all gripper components
    if all_gripper_particles:
        final_particles = np.vstack(all_gripper_particles)
        final_actuator_flags = np.concatenate(all_actuator_flags)
    else:
        final_particles = np.empty((0, 3))
        final_actuator_flags = np.empty(0, dtype=bool)
    
    # Create material type array (all gripper particles are type 0)
    material_types = np.zeros(len(final_particles), dtype=int)
    
    print(f"Generated {len(final_particles)} gripper particles ({np.sum(final_actuator_flags)} actuator particles)")
    
    return final_particles, final_actuator_flags, material_types


def create_object_particles(mesh_path: str, target_pos: list, dx: float = 0.005) -> tuple:
    """
    Create particles for the target object by voxelizing a mesh.
    
    Args:
        mesh_path (str): Path to the object mesh file
        target_pos (list): Initial position [x, y, z] 
        dx (float): Particle spacing
        
    Returns:
        tuple: (positions, material_types) where material_types are all 1 for object
    """
    try:
        import trimesh
        mesh = trimesh.load(mesh_path)
        
        # Scale mesh to reasonable size (assuming raspberry ~3cm)
        current_size = mesh.bounds[1] - mesh.bounds[0]
        target_size = 0.03  # 3cm
        scale = target_size / max(current_size)
        mesh.apply_scale(scale)
        
        # Voxelize the mesh
        voxel_grid = mesh.voxelized(pitch=dx)
        voxel_positions = voxel_grid.points
        
        # Offset to target position
        voxel_positions += np.array(target_pos) - np.mean(voxel_positions, axis=0)
        
        # Material types (1 for object)
        material_types = np.ones(len(voxel_positions), dtype=int)
        
        print(f"Generated {len(voxel_positions)} object particles from {mesh_path}")
        return voxel_positions, material_types
        
    except ImportError:
        print("Warning: trimesh not available, creating simple cube object")
        # Fallback: create simple cube
        particles = []
        size = 0.02  # 2cm cube
        num_per_dim = int(size / dx)
        
        for i in range(num_per_dim):
            for j in range(num_per_dim):
                for k in range(num_per_dim):
                    x = target_pos[0] + (i - num_per_dim/2) * dx
                    y = target_pos[1] + (j - num_per_dim/2) * dx  
                    z = target_pos[2] + (k - num_per_dim/2) * dx
                    particles.append([x, y, z])
        
        particles = np.array(particles)
        material_types = np.ones(len(particles), dtype=int)
        
        print(f"Generated {len(particles)} cube object particles (fallback)")
        return particles, material_types
