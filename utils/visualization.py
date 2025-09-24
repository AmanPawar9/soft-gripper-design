import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D

def save_simulation_video(particle_history: np.ndarray, filename: str, config: dict):
    """
    Create and save a high-quality visualization of the gripper simulation.

    Args:
        particle_history (np.ndarray): Shape (frames, num_particles, 3) - particle trajectories
        filename (str): Output filename (e.g., 'grasp_simulation.mp4')
        config (dict): Configuration dictionary with simulation parameters
    """
    if len(particle_history) == 0:
        print("Warning: No particle history provided, cannot generate video")
        return
        
    print(f"Generating simulation video: {filename}")
    print(f"Frames: {len(particle_history)}, Particles: {particle_history.shape[1]}")
    
    # Estimate particle counts (this should ideally come from simulation)
    total_particles = particle_history.shape[1]
    # Assume ~80% are gripper particles (this is rough estimation)
    n_gripper_est = int(total_particles * 0.8)
    n_object_est = total_particles - n_gripper_est
    
    # Set up the figure and 3D axis
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    # Configure plot appearance
    ax.set_facecolor('white')
    fig.patch.set_facecolor('white')
    
    # Determine plot bounds from particle trajectories
    all_positions = particle_history.reshape(-1, 3)
    bounds_min = np.percentile(all_positions, 5, axis=0)
    bounds_max = np.percentile(all_positions, 95, axis=0)
    
    # Add some padding
    padding = 0.02
    bounds_min -= padding
    bounds_max += padding
    
    ax.set_xlim(bounds_min[0], bounds_max[0])
    ax.set_ylim(bounds_min[2], bounds_max[2])  # Z->Y for better viewing
    ax.set_zlim(bounds_min[1], bounds_max[1])  # Y->Z for height
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Z (m)')
    ax.set_zlabel('Y (Height, m)')
    
    # Initial particle positions
    gripper_particles = particle_history[0, :n_gripper_est, :]
    object_particles = particle_history[0, n_gripper_est:, :]
    
    # Create scatter plots
    gripper_scatter = ax.scatter(
        gripper_particles[:, 0], gripper_particles[:, 2], gripper_particles[:, 1],
        c='lightblue', s=8, alpha=0.7, label='Gripper', edgecolors='blue', linewidths=0.2
    )
    
    object_scatter = ax.scatter(
        object_particles[:, 0], object_particles[:, 2], object_particles[:, 1],
        c='orange', s=25, alpha=0.9, label='Object', edgecolors='red', linewidths=0.5
    )
    
    # Add ground plane for reference
    ground_size = max(bounds_max[0] - bounds_min[0], bounds_max[2] - bounds_min[2])
    ground_x, ground_z = np.meshgrid(
        np.linspace(bounds_min[0], bounds_max[0], 10),
        np.linspace(bounds_min[2], bounds_max[2], 10)
    )
    ground_y = np.ones_like(ground_x) * bounds_min[1]
    ax.plot_surface(ground_x, ground_z, ground_y, alpha=0.1, color='gray')
    
    # Title and legend
    title_text = ax.text2D(0.5, 0.95, '', transform=ax.transAxes, ha='center', 
                          fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98))
    
    # Add info text
    info_text = ax.text2D(0.02, 0.02, '', transform=ax.transAxes, 
                         fontsize=10, verticalalignment='bottom',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    def update_frame(frame_idx):
        """Update function for animation."""
        if frame_idx >= len(particle_history):
            return gripper_scatter, object_scatter, title_text, info_text
            
        current_positions = particle_history[frame_idx]
        
        # Update gripper particles
        gripper_pos = current_positions[:n_gripper_est]
        gripper_scatter._offsets3d = (gripper_pos[:, 0], gripper_pos[:, 2], gripper_pos[:, 1])
        
        # Update object particles  
        if n_object_est > 0:
            object_pos = current_positions[n_gripper_est:]
            object_scatter._offsets3d = (object_pos[:, 0], object_pos[:, 2], object_pos[:, 1])
            
            # Calculate object height for info
            obj_height = np.mean(object_pos[:, 1])
            height_gain = obj_height - np.mean(particle_history[0, n_gripper_est:, 1])
        else:
            obj_height = 0
            height_gain = 0
        
        # Update title and info
        time_sec = frame_idx / len(particle_history) * config['simulation']['duration']
        title_text.set_text(f'Soft Gripper Simulation - t = {time_sec:.2f}s')
        
        info_text.set_text(
            f'Frame: {frame_idx+1}/{len(particle_history)}\n'
            f'Particles: {n_gripper_est} gripper + {n_object_est} object\n'
            f'Object height: {obj_height:.3f}m\n'
            f'Height gain: {height_gain:.3f}m'
        )
        
        return gripper_scatter, object_scatter, title_text, info_text
    
    # Create animation
    print("Creating animation...")
    anim = FuncAnimation(
        fig, update_frame, 
        frames=len(particle_history),
        interval=50,  # 50ms = 20fps
        blit=False,
        repeat=True
    )
    
    # Save animation
    print(f"Saving video to {filename}...")
    try:
        if filename.endswith('.gif'):
            # Save as GIF
            writer = PillowWriter(fps=20)
            anim.save(filename, writer=writer, progress_callback=lambda i, n: print(f"Progress: {i}/{n}"))
        else:
            # Save as MP4 (requires ffmpeg)
            anim.save(filename, writer='ffmpeg', fps=20, bitrate=1800,
                     progress_callback=lambda i, n: print(f"Progress: {i}/{n}"))
    except Exception as e:
        print(f"Error saving video: {e}")
        print("Trying alternative format...")
        # Fallback to GIF
        gif_filename = filename.rsplit('.', 1)[0] + '.gif'
        try:
            writer = PillowWriter(fps=15)
            anim.save(gif_filename, writer=writer)
            print(f"Saved as GIF: {gif_filename}")
        except Exception as e2:
            print(f"Could not save animation: {e2}")
    
    plt.close(fig)
    print("Video generation complete.")


def plot_optimization_progress(loss_history: list, param_history: list = None, 
                             save_path: str = None):
    """
    Plot optimization convergence and parameter evolution.
    
    Args:
        loss_history: List of loss values over iterations
        param_history: Optional list of parameter vectors over iterations  
        save_path: Optional path to save the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Loss convergence plot
    axes[0].plot(loss_history, 'b-', linewidth=2)
    axes[0].set_xlabel('Iteration')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Optimization Convergence')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')
    
    # Parameter evolution plot
    if param_history:
        param_array = np.array(param_history)
        for i in range(param_array.shape[1]):
            axes[1].plot(param_array[:, i], label=f'Param {i+1}')
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Parameter Value')
        axes[1].set_title('Parameter Evolution')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, 'No parameter history available', 
                    ha='center', va='center', transform=axes[1].transAxes)
        axes[1].set_title('Parameter Evolution (N/A)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Optimization progress saved to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_gripper_design(morph_params: dict, save_path: str = None):
    """
    Create a 2D schematic visualization of the gripper design.
    
    Args:
        morph_params: Dictionary of morphological parameters
        save_path: Optional path to save the figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    
    # Extract parameters
    finger_length = morph_params['finger_length']
    finger_width = morph_params['finger_width'] 
    chamber_height = morph_params['chamber_height']
    chamber_wall = morph_params['chamber_wall']
    base_curvature = morph_params.get('base_curvature', 0.0)
    
    # Draw palm (center circle)
    palm_radius = finger_width * 2
    palm = plt.Circle((0, 0), palm_radius, fill=False, edgecolor='black', linewidth=2)
    ax.add_patch(palm)
    
    # Draw three fingers
    for i in range(3):
        angle = i * 2 * np.pi / 3
        
        # Finger base position
        base_x = np.cos(angle) * palm_radius * 0.8
        base_y = np.sin(angle) * palm_radius * 0.8
        
        # Finger tip position (with curvature)
        tip_x = base_x + np.cos(angle) * finger_length
        tip_y = base_y + np.sin(angle) * finger_length
        
        # Apply curvature (simplified 2D projection)
        curve_offset = base_curvature * finger_length * 0.5
        tip_x += -np.sin(angle) * curve_offset
        tip_y += np.cos(angle) * curve_offset
        
        # Draw finger outline
        finger_rect = patches.Rectangle(
            (base_x - finger_width/2, base_y - finger_width/4),
            finger_length * np.cos(angle - np.pi/4),
            finger_width,
            angle=np.degrees(angle), fill=False, 
            edgecolor='blue', linewidth=1.5
        )
        ax.add_patch(finger_rect)
        
        # Draw pneumatic chamber
        chamber_x = base_x + np.cos(angle) * finger_length * 0.3
        chamber_y = base_y + np.sin(angle) * finger_length * 0.3
        
        chamber = patches.Ellipse(
            (chamber_x, chamber_y), chamber_height, finger_width*0.6,
            angle=np.degrees(angle), fill=True, 
            facecolor='lightblue', edgecolor='red', linewidth=1
        )
        ax.add_patch(chamber)
        
        # Draw air inlet
        inlet_x = base_x + np.cos(angle) * finger_length * 0.1
        inlet_y = base_y + np.sin(angle) * finger_length * 0.1
        ax.plot([base_x, inlet_x], [base_y, inlet_y], 'r--', linewidth=2)
    
    # Annotations
    ax.annotate(f'Finger Length: {finger_length*1000:.1f}mm', 
                xy=(0.7, 0.9), xycoords='axes fraction')
    ax.annotate(f'Finger Width: {finger_width*1000:.1f}mm', 
                xy=(0.7, 0.85), xycoords='axes fraction')
    ax.annotate(f'Chamber Height: {chamber_height*1000:.1f}mm', 
                xy=(0.7, 0.8), xycoords='axes fraction')
    ax.annotate(f'Wall Thickness: {chamber_wall*1000:.1f}mm', 
                xy=(0.7, 0.75), xycoords='axes fraction')
    ax.annotate(f'Base Curvature: {base_curvature:.3f}', 
                xy=(0.7, 0.7), xycoords='axes fraction')
    
    # Formatting
    ax.set_xlim(-finger_length*1.2, finger_length*1.2)
    ax.set_ylim(-finger_length*1.2, finger_length*1.2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Optimized Gripper Design (Top View)', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    
    # Legend
    legend_elements = [
        plt.Line2D([0], [0], color='black', lw=2, label='Palm'),
        plt.Line2D([0], [0], color='blue', lw=1.5, label='Finger Structure'),
        patches.Patch(color='lightblue', label='Pneumatic Chamber'),
        plt.Line2D([0], [0], color='red', linestyle='--', lw=2, label='Air Inlet')
    ]
    ax.legend(handles=legend_elements, loc='upper left')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Gripper design visualization saved to {save_path}")
    else:
        plt.show()
    
    plt.close()
