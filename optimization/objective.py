import numpy as np

# In a real DiffTaichi implementation, this logic would be implemented inside
# Taichi kernels to be part of the differentiable computation graph.
# This file serves as a high-level Python representation of the required logic.

class ObjectiveFunction:
    """
    Defines the objective (loss) function to be minimized.
    
    L = w_grasp * L_grasp + w_crush * L_crush + w_lift * L_lift
    """
    def __init__(self, config: dict):
        self.weights = config['optimization']['weights']
        self.crush_threshold = config['optimization']['crush_force_threshold']
        self.lift_epsilon = config['optimization']['lift_epsilon']
        
    def compute_loss(self, sim_final_state: dict) -> float:
        """
        Calculates the scalar loss from the final state of the simulation.

        Args:
            sim_final_state (dict): A dictionary containing all necessary info
                                    from the end of the simulation, e.g.,
                                    'gripper_palm_center', 'object_com',
                                    'object_final_height', 'contact_forces'.

        Returns:
            float: The total calculated loss.
        """
        # 1. Grasping Pose Loss (L_grasp)
        gripper_palm = sim_final_state['gripper_palm_center']
        object_com = sim_final_state['object_com']
        l_grasp = np.linalg.norm(gripper_palm - object_com)
        
        # 2. Crushing Penalty (L_crush)
        contact_forces = sim_final_state['contact_forces'] # Array of forces on object particles
        exceeded_forces = np.maximum(0, contact_forces - self.crush_threshold)
        l_crush = np.sum(exceeded_forces)
        
        # 3. Lifting Penalty (L_lift)
        initial_height = sim_final_state['object_initial_height']
        final_height = sim_final_state['object_final_height']
        # We want to maximize height, so we minimize the penalty for not lifting
        l_lift = 1.0 / (final_height - initial_height + self.lift_epsilon)

        # 4. Weighted Sum
        total_loss = (self.weights['grasp'] * l_grasp +
                      self.weights['crush'] * l_crush +
                      self.weights['lift'] * l_lift)
                      
        return total_loss
