import numpy as np
try:
    import trimesh
    from trimesh import creation, transformations
    TRIMESH_AVAILABLE = True
except ImportError:
    print("Warning: trimesh not installed. Mold generation will use fallback methods.")
    TRIMESH_AVAILABLE = False

def generate_gripper_mesh(morph_params: dict, resolution: int = 32) -> 'trimesh.Trimesh':
    """
    Generate a detailed 3D mesh of the soft gripper from morphological parameters.

    Args:
        morph_params (dict): Optimized morphological parameters
        resolution (int): Mesh resolution for curved surfaces

    Returns:
        trimesh.Trimesh: Complete gripper mesh ready for mold generation
    """
    if not TRIMESH_AVAILABLE:
        raise ImportError("trimesh is required for mold generation. Install with: pip install trimesh")

    print("Generating detailed gripper mesh...")
    print(f"Parameters: {morph_params}")
    
    finger_length = morph_params['finger_length']
    finger_width = morph_params['finger_width']
    chamber_height = morph_params['chamber_height']
    chamber_wall = morph_params['chamber_wall']
    base_curvature = morph_params['base_curvature']
    
    # Create palm base - cylindrical with mounting hole
    palm_radius = finger_width * 2.0
    palm_thickness = chamber_wall * 3.0
    
    palm = creation.cylinder(
        radius=palm_radius,
        height=palm_thickness,
        sections=resolution
    )
    
    # Add mounting hole through palm
    mounting_hole = creation.cylinder(
        radius=0.003,  # 3mm diameter hole
        height=palm_thickness * 1.1,
        sections=16
    )
    palm = palm.difference(mounting_hole)
    
    # Create single finger with internal pneumatic chamber
    finger_meshes = []
    
    for finger_idx in range(3):
        angle = finger_idx * 2 * np.pi / 3  # 120° spacing
        
        # Build finger as sequence of curved segments
        finger_segments = []
        
        num_segments = 20
        for seg_idx in range(num_segments):
            t = seg_idx / (num_segments - 1)
            
            # Apply curvature - quadratic bend
            curve_y = t * finger_length
            curve_z = base_curvature * t * t * finger_length * 0.5
            
            # Tapering - fingers get smaller towards tip
            taper_factor = 1.0 - 0.3 * t
            seg_width = finger_width * taper_factor
            seg_height = finger_width * taper_factor * 0.8
            
            # Create finger segment
            segment = creation.box([seg_width, finger_length/num_segments*1.1, seg_height])
            
            # Position segment
            segment.apply_translation([0, curve_y, curve_z])
            finger_segments.append(segment)
        
        # Union all segments to form complete finger
        finger_body = finger_segments[0]
        for seg in finger_segments[1:]:
            finger_body = finger_body.union(seg, engine='blender')
        
        # Create internal pneumatic chamber
        chamber_length = finger_length * 0.8  # Chamber doesn't go to tip
        chamber_width = finger_width * 0.6
        chamber_box = creation.box([chamber_width, chamber_length, chamber_height])
        
        # Position chamber slightly forward and up
        chamber_box.apply_translation([0, chamber_length/2 + finger_length*0.1, chamber_height/4])
        
        # Apply same curvature to chamber
        if abs(base_curvature) > 1e-6:
            # Simple approximation - bend the chamber box
            transform = np.eye(4)
            transform[2, 1] = base_curvature * chamber_length * 0.25
            chamber_box.apply_transform(transform)
        
        # Subtract chamber from finger body
        finger_with_chamber = finger_body.difference(chamber_box, engine='blender')
        
        # Add air inlet tube
        inlet_tube = creation.cylinder(
            radius=0.001,  # 1mm diameter tube
            height=finger_width,
            sections=8
        )
        # Position tube at base of finger
        inlet_tube.apply_translation([finger_width/3, finger_length*0.05, 0])
        inlet_tube = inlet_tube.apply_transform(
            transformations.rotation_matrix(np.pi/2, [1, 0, 0])
        )
        
        # Add tube to finger
        finger_with_chamber = finger_with_chamber.union(inlet_tube, engine='blender')
        
        # Position finger around palm
        finger_pos = np.array([
            np.cos(angle) * palm_radius * 0.8,
            palm_thickness/2,
            np.sin(angle) * palm_radius * 0.8
        ])
        
        # Rotate finger to point outward
        finger_transform = transformations.rotation_matrix(angle, [0, 1, 0])
        finger_transform[:3, 3] = finger_pos
        finger_with_chamber.apply_transform(finger_transform)
        
        finger_meshes.append(finger_with_chamber)
    
    # Combine palm and all fingers
    complete_gripper = palm
    for finger in finger_meshes:
        complete_gripper = complete_gripper.union(finger, engine='blender')
    
    # Ensure mesh is watertight and manifold
    complete_gripper.fill_holes()
    complete_gripper.fix_normals()
    
    print(f"Generated gripper mesh: {len(complete_gripper.vertices)} vertices, {len(complete_gripper.faces)} faces")
    return complete_gripper


def generate_two_part_mold(gripper_mesh: 'trimesh.Trimesh', split_plane: str = 'xy') -> tuple:
    """
    Generate a two-part casting mold from the gripper mesh.
    
    Args:
        gripper_mesh: The complete gripper mesh
        split_plane: Plane to split mold ('xy', 'xz', or 'yz')
        
    Returns:
        tuple: (mold_part_a, mold_part_b) as trimesh objects
    """
    print("Generating two-part casting mold...")
    
    # Center gripper at origin for easier mold generation
    gripper_centered = gripper_mesh.copy()
    gripper_centered.vertices -= gripper_centered.centroid
    
    # Create mold bounding box with padding
    bounds = gripper_centered.bounds
    padding = 0.015  # 15mm padding around gripper
    
    mold_bounds = bounds + np.array([[-padding, -padding, -padding], 
                                   [padding, padding, padding]])
    
    mold_box = creation.box(bounds=mold_bounds)
    
    # Determine split plane
    centroid = gripper_centered.centroid
    if split_plane == 'xy':
        plane_normal = [0, 0, 1]
        plane_origin = [centroid[0], centroid[1], centroid[2]]
    elif split_plane == 'xz':  
        plane_normal = [0, 1, 0]
        plane_origin = [centroid[0], centroid[1], centroid[2]]
    else:  # 'yz'
        plane_normal = [1, 0, 0]
        plane_origin = [centroid[0], centroid[1], centroid[2]]
    
    # Split mold box into two halves
    try:
        mold_upper = mold_box.slice_plane(plane_origin, plane_normal)
        mold_lower = mold_box.slice_plane(plane_origin, [-n for n in plane_normal])
    except:
        # Fallback: manual box splitting
        half_size = (mold_bounds[1] - mold_bounds[0]) / 2
        center = (mold_bounds[1] + mold_bounds[0]) / 2
        
        upper_bounds = np.array([mold_bounds[0], center + [0, 0, half_size[2]/2]])
        lower_bounds = np.array([center - [0, 0, half_size[2]/2], mold_bounds[1]])
        
        mold_upper = creation.box(bounds=upper_bounds)
        mold_lower = creation.box(bounds=lower_bounds)
    
    # Subtract gripper cavity from both halves
    print("Performing boolean operations...")
    
    try:
        cavity_upper = mold_upper.difference(gripper_centered, engine='blender')
        cavity_lower = mold_lower.difference(gripper_centered, engine='blender') 
    except:
        print("Warning: Boolean operations failed, using original boxes")
        cavity_upper = mold_upper
        cavity_lower = mold_lower
    
    return cavity_upper, cavity_lower


def add_mold_features(mold_upper: 'trimesh.Trimesh', mold_lower: 'trimesh.Trimesh') -> tuple:
    """
    Add practical manufacturing features to the mold halves.
    
    Args:
        mold_upper: Upper mold half
        mold_lower: Lower mold half
        
    Returns:
        tuple: Enhanced mold halves with registration and pouring features
    """
    print("Adding mold manufacturing features...")
    
    upper_bounds = mold_upper.bounds
    lower_bounds = mold_lower.bounds
    
    # Add registration pins/holes for alignment
    pin_radius = 0.003  # 3mm pins
    pin_height = 0.008  # 8mm long
    
    # Pin positions at corners
    pin_positions = [
        [upper_bounds[0][0] + 0.01, upper_bounds[0][1] + 0.01, upper_bounds[1][2] - pin_height/2],
        [upper_bounds[1][0] - 0.01, upper_bounds[0][1] + 0.01, upper_bounds[1][2] - pin_height/2],
        [upper_bounds[0][0] + 0.01, upper_bounds[1][1] - 0.01, upper_bounds[1][2] - pin_height/2]
    ]
    
    enhanced_upper = mold_upper
    enhanced_lower = mold_lower
    
    for pos in pin_positions:
        # Add pin to upper mold
        pin = creation.cylinder(radius=pin_radius, height=pin_height, sections=12)
        pin.apply_translation(pos)
        enhanced_upper = enhanced_upper.union(pin, engine='blender')
        
        # Add corresponding hole to lower mold  
        hole_pos = [pos[0], pos[1], lower_bounds[1][2]]
        hole = creation.cylinder(radius=pin_radius + 0.0005, height=pin_height*1.2, sections=12) 
        hole.apply_translation(hole_pos)
        enhanced_lower = enhanced_lower.difference(hole, engine='blender')
    
    # Add pour spout to upper mold
    spout_radius = 0.008  # 8mm diameter spout
    spout_height = 0.02   # 20mm tall
    
    spout_pos = [
        (upper_bounds[0][0] + upper_bounds[1][0]) / 2,
        upper_bounds[1][1] + spout_height/2,
        upper_bounds[1][2]
    ]
    
    pour_spout = creation.cylinder(radius=spout_radius, height=spout_height, sections=16)
    pour_spout.apply_translation(spout_pos)
    
    # Create funnel top
    funnel = creation.cone(radius1=spout_radius, radius2=spout_radius*1.5, height=0.01, sections=16)
    funnel.apply_translation([spout_pos[0], spout_pos[1] + spout_height/2 + 0.005, spout_pos[2]])
    
    # Subtract spout and funnel from upper mold
    enhanced_upper = enhanced_upper.difference(pour_spout, engine='blender')
    enhanced_upper = enhanced_upper.difference(funnel, engine='blender')
    
    # Add air vent holes
    vent_radius = 0.001  # 1mm vents
    vent_positions = [
        [upper_bounds[1][0] - 0.005, spout_pos[1], spout_pos[2]],
        [upper_bounds[0][0] + 0.005, spout_pos[1], spout_pos[2]]
    ]
    
    for vent_pos in vent_positions:
        vent = creation.cylinder(radius=vent_radius, height=0.01, sections=8)
        vent.apply_translation(vent_pos)
        enhanced_upper = enhanced_upper.difference(vent, engine='blender')
    
    return enhanced_upper, enhanced_lower


def generate_mold_files(morph_params: dict, file_a: str, file_b: str):
    """
    Complete mold generation pipeline from parameters to STL files.

    Args:
        morph_params (dict): Final optimized morphological parameters
        file_a (str): Output path for mold part A (upper)
        file_b (str): Output path for mold part B (lower)
    """
    print("\n" + "="*50)
    print("GENERATING FABRICATION MOLDS")
    print("="*50)
    
    if not TRIMESH_AVAILABLE:
        print("ERROR: Cannot generate molds without trimesh library")
        print("Install with: pip install trimesh[easy]")
        return
    
    try:
        # 1. Generate gripper geometry
        gripper_mesh = generate_gripper_mesh(morph_params)
        
        # 2. Create two-part mold
        mold_upper, mold_lower = generate_two_part_mold(gripper_mesh, split_plane='xy')
        
        # 3. Add manufacturing features
        final_upper, final_lower = add_mold_features(mold_upper, mold_lower)
        
        # 4. Validate meshes
        if not final_upper.is_watertight:
            print("Warning: Upper mold is not watertight, attempting repair...")
            final_upper.fill_holes()
            
        if not final_lower.is_watertight:
            print("Warning: Lower mold is not watertight, attempting repair...")
            final_lower.fill_holes()
        
        # 5. Export STL files
        print(f"Exporting mold files...")
        final_upper.export(file_a, file_type='stl')
        final_lower.export(file_b, file_type='stl')
        
        # Print statistics
        print(f"\nMold generation complete!")
        print(f"Upper mold ({file_a}):")
        print(f"  - Vertices: {len(final_upper.vertices)}")
        print(f"  - Faces: {len(final_upper.faces)}")
        print(f"  - Volume: {final_upper.volume*1e6:.1f} mm³")
        print(f"  - Watertight: {final_upper.is_watertight}")
        
        print(f"Lower mold ({file_b}):")
        print(f"  - Vertices: {len(final_lower.vertices)}")
        print(f"  - Faces: {len(final_lower.faces)}")
        print(f"  - Volume: {final_lower.volume*1e6:.1f} mm³")
        print(f"  - Watertight: {final_lower.is_watertight}")
        
    except Exception as e:
        print(f"Error during mold generation: {e}")
        print("Attempting to create simple fallback molds...")
        
        # Fallback: create simple box molds
        _create_fallback_molds(morph_params, file_a, file_b)


def _create_fallback_molds(morph_params: dict, file_a: str, file_b: str):
    """Create simple box molds as fallback when detailed generation fails."""
    if not TRIMESH_AVAILABLE:
        return
        
    # Simple box based on gripper dimensions
    length = morph_params['finger_length'] + 0.04
    width = morph_params['finger_width'] * 4 + 0.03
    height = morph_params['finger_width'] * 2 + 0.02
    
    # Create two halves
    upper_box = creation.box([length, width, height/2])
    lower_box = creation.box([length, width, height/2])
    
    upper_box.apply_translation([0, 0, height/4])
    lower_box.apply_translation([0, 0, -height/4])
    
    # Export fallback molds
    upper_box.export(file_a, file_type='stl')
    lower_box.export(file_b, file_type='stl')
    
    print(f"Fallback molds created: {file_a}, {file_b}")
    """
    Generates and exports a two-part casting mold for the gripper.
    Complete implementation with realistic mold features.

    Args:
        morph_params (dict): Final optimized morphology parameters.
        file_a (str): Filepath to save the first mold half.
        file_b (str): Filepath to save the second mold half.
    """
    generate_mold_files(morph_params, file_a, file_b)
