import numpy as np
from scipy.optimize import minimize
from simulation.scene import SimulationScene
import time

class Optimizer:
    """
    Manages gradient-based optimization using L-BFGS-B with differentiable
    physics simulation for soft gripper co-design.
    """
    def __init__(self, config: dict):
        self.config = config
        self.iteration = 0
        self.max_iterations = config['optimization']['max_iterations']
        self.best_loss = float('inf')
        self.best_params = None
        
        # Convergence tracking
        self.loss_history = []
        self.start_time = None
        
    def get_initial_params_and_bounds(self) -> tuple:
        """
        Extracts initial parameters and bounds from configuration.

        Returns:
            tuple: (initial_params, bounds) where:
                - initial_params: np.array of starting values
                - bounds: list of (min, max) tuples for each parameter
        """
        params_config = self.config['gripper_params']
        
        initial_params = []
        bounds = []
        param_names = []
        
        # Material parameters (Young's modulus, Poisson ratio, etc.)
        for name, values in params_config['material'].items():
            initial_params.append(values[0])
            bounds.append((values[1], values[2]))
            param_names.append(f"mat_{name}")
            
        # Morphological parameters (lengths, widths, curvatures, etc.)
        for name, values in params_config['morphology'].items():
            initial_params.append(values[0])
            bounds.append((values[1], values[2]))
            param_names.append(f"morph_{name}")
            
        self.param_names = param_names
        print(f"Optimization setup: {len(initial_params)} parameters")
        for i, (name, val, bound) in enumerate(zip(param_names, initial_params, bounds)):
            print(f"  {i+1}. {name}: {val:.4f} [{bound[0]:.4f}, {bound[1]:.4f}]")
            
        return np.array(initial_params), bounds

    def _objective_and_grad(self, params: np.ndarray) -> tuple:
        """
        Objective function evaluation with gradient computation.
        
        This is called by scipy.optimize.minimize for each iteration.
        
        Args:
            params: Current parameter vector to evaluate
            
        Returns:
            tuple: (loss_value, gradient_vector)
        """
        self.iteration += 1
        iter_start = time.time()
        
        try:
            # Clamp parameters to bounds to ensure physical validity
            params = self._clamp_params(params)
            
            # Create simulation scene with current parameters
            sim_scene = SimulationScene(self.config, params)
            
            # Run differentiable simulation 
            loss, gradients = sim_scene.run_and_compute_gradient()
            
            # Track best solution
            if loss < self.best_loss:
                self.best_loss = loss
                self.best_params = params.copy()
            
            self.loss_history.append(loss)
            iter_time = time.time() - iter_start
            
            # Progress reporting
            print(f"\n=== Iteration {self.iteration}/{self.max_iterations} ===")
            print(f"Loss: {loss:.6f} (best: {self.best_loss:.6f})")
            print(f"Time: {iter_time:.1f}s")
            self._print_current_params(params)
            print(f"Grad norm: {np.linalg.norm(gradients):.6f}")
            
            return float(loss), gradients.astype(float)
            
        except Exception as e:
            print(f"ERROR in iteration {self.iteration}: {e}")
            # Return large loss and zero gradients on error
            return 1e6, np.zeros_like(params)

    def _clamp_params(self, params: np.ndarray) -> np.ndarray:
        """Ensure parameters stay within physical bounds."""
        _, bounds = self.get_initial_params_and_bounds()
        
        clamped = params.copy()
        for i, (low, high) in enumerate(bounds):
            clamped[i] = np.clip(params[i], low, high)
            
        return clamped

    def _print_current_params(self, params: np.ndarray):
        """Display current parameter values in readable format."""
        print("Current parameters:")
        for i, (name, val) in enumerate(zip(self.param_names, params)):
            print(f"  {name}: {val:.5f}")

    def run(self) -> np.ndarray:
        """
        Execute the complete optimization process.
        
        Returns:
            np.ndarray: Optimized parameter vector
        """
        print("\n" + "="*60)
        print("STARTING SOFT GRIPPER OPTIMIZATION")
        print("="*60)
        
        self.start_time = time.time()
        initial_params, bounds = self.get_initial_params_and_bounds()
        
        print(f"\nOptimization method: L-BFGS-B")
        print(f"Max iterations: {self.max_iterations}")
        print(f"Parameter space dimension: {len(initial_params)}")
        
        # Configure optimization options
        options = {
            'maxiter': self.max_iterations,
            'disp': True,
            'ftol': 1e-9,  # Function tolerance
            'gtol': 1e-6,  # Gradient tolerance
            'maxls': 50,   # Max line search steps
        }
        
        try:
            # Run L-BFGS-B optimization
            result = minimize(
                fun=self._objective_and_grad,
                x0=initial_params,
                method='L-BFGS-B',
                jac=True,  # Gradient provided by objective function
                bounds=bounds,
                options=options
            )
            
            total_time = time.time() - self.start_time
            
            print("\n" + "="*60)
            print("OPTIMIZATION COMPLETE")
            print("="*60)
            print(f"Total time: {total_time:.1f}s")
            print(f"Total iterations: {self.iteration}")
            print(f"Success: {result.success}")
            print(f"Message: {result.message}")
            print(f"Final loss: {result.fun:.6f}")
            print(f"Best loss: {self.best_loss:.6f}")
            
            # Use best parameters found (not necessarily the final ones)
            final_params = self.best_params if self.best_params is not None else result.x
            
            print("\nOptimal parameters:")
            self._print_current_params(final_params)
            
            return final_params
            
        except KeyboardInterrupt:
            print("\n\nOptimization interrupted by user")
            if self.best_params is not None:
                print("Returning best parameters found so far...")
                return self.best_params
            else:
                return initial_params
                
        except Exception as e:
            print(f"\nOptimization failed: {e}")
            return initial_params
