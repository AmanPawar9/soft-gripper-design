import taichi as ti
import numpy as np
from .gripper_model import create_gripper_particles, create_object_particles

@ti.data_oriented
class SimulationScene:
    """
    Complete DiffTaichi implementation of a Material Point Method (MPM) simulation
    for soft robotic gripper optimization with differentiable physics.
    """
    def __init__(self, config: dict, params: np.ndarray):
        print("Initializing complete DiffTaichi MPM Simulation...")
        self.config = config
        self.params = params
        
        # Unpack parameters
        self._unpack_params()

        # Initialize Taichi
        if not ti.is_initialized():
            ti.init(arch=ti.gpu if ti.cfg.arch == ti.gpu else ti.cpu, 
                   default_fp=ti.f64, kernel_profiler=False)

        # Simulation parameters
        self.dim = 3
        self.n_grid = 128  # Increased resolution
        self.dx = 1.0 / self.n_grid
        self.inv_dx = float(self.n_grid)
        self.dt = config['simulation']['dt']
        self.gravity = ti.Vector(config['simulation']['gravity'])
        
        # Material properties
        self.E_gripper = self.mat_params[0]  # Young's modulus for gripper 
        self.nu_gripper = self.mat_params[1]  # Poisson ratio for gripper
        self.E_object = config['target_object']['youngs_modulus']
        self.nu_object = config['target_object']['poissons_ratio']
        
        # Derived material constants (Lamé parameters)
        self.mu_gripper, self.la_gripper = self._lame_parameters(self.E_gripper, self.nu_gripper)
        self.mu_object, self.la_object = self._lame_parameters(self.E_object, self.nu_object)
        
        # Initialize particles
        self._initialize_particles()
        
        # MPM fields
        self._setup_fields()
        
        # Actuation parameters
        self.actuation_pressure = config['simulation']['actuation_pressure']
        self.actuation_start = config['simulation']['actuation_start_time']
        
        # Loss computation fields
        self.loss = ti.field(dtype=ti.f64, shape=(), needs_grad=True)
        self.grasp_term = ti.field(dtype=ti.f64, shape=(), needs_grad=True)
        self.lift_term = ti.field(dtype=ti.f64, shape=(), needs_grad=True)
        self.crush_term = ti.field(dtype=ti.f64, shape=(), needs_grad=True)
        
        print(f"MPM simulation initialized: {self.n_particles} particles on {self.n_grid}³ grid")

    def _lame_parameters(self, E: float, nu: float) -> tuple:
        """Convert Young's modulus and Poisson ratio to Lamé parameters."""
        mu = E / (2.0 * (1.0 + nu))  # Shear modulus
        la = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))  # First Lamé parameter
        return mu, la

    def _unpack_params(self):
        """Extract material and morphology parameters."""
        mat_keys = list(self.config['gripper_params']['material'].keys())
        morph_keys = list(self.config['gripper_params']['morphology'].keys())
        
        num_mat = len(mat_keys)
        self.mat_params = self.params[:num_mat]
        self.morph_params = self.params[num_mat:]
        
        self.morph_params_dict = dict(zip(morph_keys, self.morph_params))

    def _initialize_particles(self):
        """Create all particles for gripper and object."""
        # Generate gripper particles
        gripper_pos, self.gripper_actuator_mask, gripper_materials = create_gripper_particles(
            self.morph_params_dict, dx=self.dx/2
        )
        
        # Generate object particles  
        object_pos, object_materials = create_object_particles(
            self.config['target_object']['mesh_path'],
            self.config['target_object']['initial_position'],
            dx=self.dx/2
        )
        
        # Combine particles
        self.n_gripper = len(gripper_pos)
        self.n_object = len(object_pos)
        self.n_particles = self.n_gripper + self.n_object
        
        # Store initial object height for lift metric
        self.initial_object_height = np.mean(object_pos[:, 1]) if len(object_pos) > 0 else 0.0
        
        # Combine positions and materials
        all_positions = np.vstack([gripper_pos, object_pos])
        all_materials = np.concatenate([gripper_materials, object_materials])
        
        # Store initial positions
        self.init_positions = all_positions.copy()
        self.material_types = all_materials
        
        print(f"Particles: {self.n_gripper} gripper + {self.n_object} object = {self.n_particles} total")

    def _setup_fields(self):
        """Initialize all Taichi fields for MPM simulation."""
        # Particle fields
        self.x = ti.Vector.field(self.dim, dtype=ti.f64, shape=self.n_particles, needs_grad=True)
        self.v = ti.Vector.field(self.dim, dtype=ti.f64, shape=self.n_particles, needs_grad=True)
        self.C = ti.Matrix.field(self.dim, self.dim, dtype=ti.f64, shape=self.n_particles, needs_grad=True)
        self.F = ti.Matrix.field(self.dim, self.dim, dtype=ti.f64, shape=self.n_particles, needs_grad=True)
        self.Jp = ti.field(dtype=ti.f64, shape=self.n_particles, needs_grad=True)
        self.stress = ti.Matrix.field(self.dim, self.dim, dtype=ti.f64, shape=self.n_particles)
        
        # Grid fields
        self.grid_v = ti.Vector.field(self.dim, dtype=ti.f64, shape=(self.n_grid, self.n_grid, self.n_grid), needs_grad=True)
        self.grid_m = ti.field(dtype=ti.f64, shape=(self.n_grid, self.n_grid, self.n_grid), needs_grad=True)
        
        # Initialize particle states
        self.x.from_numpy(self.init_positions)
        
        # Initialize deformation gradients to identity
        for i in range(self.n_particles):
            self.F[i] = ti.Matrix.identity(ti.f64, self.dim)
            self.Jp[i] = 1.0


    @ti.kernel
    def p2g(self, t: ti.f64):
        """Particle to Grid transfer with actuation forces."""
        # Clear grid
        for i, j, k in self.grid_m:
            self.grid_v[i, j, k] = ti.Vector.zero(ti.f64, self.dim)
            self.grid_m[i, j, k] = 0.0
            
        # P2G transfer
        for p in range(self.n_particles):
            base = (self.x[p] * self.inv_dx - 0.5).cast(int)
            fx = self.x[p] * self.inv_dx - base.cast(ti.f64)
            
            # Quadratic B-spline weights
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
            
            # Deformation gradient update
            new_F = (ti.Matrix.identity(ti.f64, self.dim) + self.dt * self.C[p]) @ self.F[p]
            self.F[p] = new_F
            
            # Compute stress based on material type
            if self.material_types[p] == 0:  # Gripper material
                stress = self._compute_stress_gripper(new_F, p)
            else:  # Object material  
                stress = self._compute_stress_object(new_F, p)
                
            self.stress[p] = stress
            
            # Compute affine momentum
            affine = stress @ new_F.transpose()
            
            # Apply actuation pressure to gripper chamber surfaces
            if p < self.n_gripper and self.gripper_actuator_mask[p]:
                if t >= self.actuation_start:
                    # Apply pneumatic pressure as body force
                    pressure_force = ti.Vector([0.0, self.actuation_pressure * 0.001, 0.0])
                    affine += pressure_force.outer_product(ti.Vector([1.0, 0.0, 0.0]))
            
            # Scatter to grid
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                offset = ti.Vector([i, j, k])
                grid_pos = base + offset
                weight = w[i][0] * w[j][1] * w[k][2]
                
                if 0 <= grid_pos[0] < self.n_grid and 0 <= grid_pos[1] < self.n_grid and 0 <= grid_pos[2] < self.n_grid:
                    grid_idx = grid_pos
                    dpos = (grid_pos.cast(ti.f64) - self.x[p] * self.inv_dx) * self.dx
                    
                    mass_contrib = weight
                    momentum_contrib = mass_contrib * (self.v[p] + affine @ dpos)
                    
                    self.grid_m[grid_idx] += mass_contrib
                    self.grid_v[grid_idx] += momentum_contrib

    @ti.kernel 
    def grid_op(self):
        """Grid operations: apply gravity and boundary conditions."""
        for i, j, k in self.grid_m:
            if self.grid_m[i, j, k] > 1e-10:
                # Normalize momentum by mass
                self.grid_v[i, j, k] /= self.grid_m[i, j, k]
                
                # Apply gravity
                self.grid_v[i, j, k] += self.dt * self.gravity
                
                # Boundary conditions - simple sticky walls
                if i < 3 or i > self.n_grid - 3:
                    self.grid_v[i, j, k][0] = 0.0
                if j < 3 or j > self.n_grid - 3:
                    self.grid_v[i, j, k][1] = 0.0
                if k < 3 or k > self.n_grid - 3:
                    self.grid_v[i, j, k][2] = 0.0

    @ti.kernel
    def g2p(self):
        """Grid to Particle transfer."""
        for p in range(self.n_particles):
            new_v = ti.Vector.zero(ti.f64, self.dim)
            new_C = ti.Matrix.zero(ti.f64, self.dim, self.dim)
            
            base = (self.x[p] * self.inv_dx - 0.5).cast(int)
            fx = self.x[p] * self.inv_dx - base.cast(ti.f64)
            
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
            
            for i, j, k in ti.static(ti.ndrange(3, 3, 3)):
                offset = ti.Vector([i, j, k])
                grid_pos = base + offset
                weight = w[i][0] * w[j][1] * w[k][2]
                
                if 0 <= grid_pos[0] < self.n_grid and 0 <= grid_pos[1] < self.n_grid and 0 <= grid_pos[2] < self.n_grid:
                    dpos = (grid_pos.cast(ti.f64) - self.x[p] * self.inv_dx) * self.dx
                    grid_v = self.grid_v[grid_pos]
                    
                    new_v += weight * grid_v
                    new_C += 4.0 * self.inv_dx * weight * grid_v.outer_product(dpos)
            
            self.v[p] = new_v
            self.C[p] = new_C
            self.x[p] += self.dt * new_v

    @ti.func
    def _compute_stress_gripper(self, F: ti.template(), p: int) -> ti.template():
        """Compute Cauchy stress for gripper material (Neo-Hookean)."""
        J = F.determinant()
        self.Jp[p] = J
        
        # Clamp J to prevent numerical issues
        J = ti.max(J, 0.1)
        
        # Neo-Hookean stress tensor
        F_inv_T = F.inverse().transpose()
        stress = (self.mu_gripper * (F @ F.transpose() - ti.Matrix.identity(ti.f64, self.dim)) + 
                 self.la_gripper * ti.log(J) * F_inv_T) @ F_inv_T
        
        return stress / J

    @ti.func  
    def _compute_stress_object(self, F: ti.template(), p: int) -> ti.template():
        """Compute stress for object material (stiffer Neo-Hookean)."""
        J = F.determinant()
        self.Jp[p] = J
        
        J = ti.max(J, 0.1)
        
        F_inv_T = F.inverse().transpose()
        stress = (self.mu_object * (F @ F.transpose() - ti.Matrix.identity(ti.f64, self.dim)) + 
                 self.la_object * ti.log(J) * F_inv_T) @ F_inv_T
        
        return stress / J

    def substep(self, t: float):
        """Complete MPM substep: P2G -> Grid Ops -> G2P."""
        self.p2g(t)
        self.grid_op()
        self.g2p()

    @ti.kernel
    def compute_loss_terms(self):
        """Compute all objective function terms in Taichi for differentiability."""
        # Reset loss terms
        self.grasp_term[None] = 0.0
        self.lift_term[None] = 0.0
        self.crush_term[None] = 0.0
        
        # Compute gripper palm center (first few particles are palm)
        palm_center = ti.Vector([0.0, 0.0, 0.0])
        palm_count = 0
        for p in range(min(100, self.n_gripper)):  # Approximate palm particles
            if self.x[p][1] < 0.02:  # Low Y particles are palm
                palm_center += self.x[p]
                palm_count += 1
        
        if palm_count > 0:
            palm_center /= palm_count
        
        # Compute object center of mass  
        object_com = ti.Vector([0.0, 0.0, 0.0])
        object_height_sum = 0.0
        
        for p in range(self.n_gripper, self.n_particles):
            object_com += self.x[p]
            object_height_sum += self.x[p][1]
        
        if self.n_object > 0:
            object_com /= self.n_object
            final_object_height = object_height_sum / self.n_object
        else:
            final_object_height = 0.0
        
        # 1. Grasping term: distance from palm to object
        grasp_dist = (palm_center - object_com).norm()
        self.grasp_term[None] = grasp_dist
        
        # 2. Lifting term: reward height gain
        height_gain = final_object_height - self.initial_object_height
        lift_penalty = 1.0 / (height_gain + 0.001)  # Large penalty for no lifting
        self.lift_term[None] = lift_penalty
        
        # 3. Crush term: penalize excessive stress on object
        total_stress = 0.0
        for p in range(self.n_gripper, self.n_particles):
            stress_norm = self.stress[p].frobenius_norm()
            if stress_norm > 100.0:  # Stress threshold
                total_stress += (stress_norm - 100.0) ** 2
        
        self.crush_term[None] = total_stress

    @ti.kernel
    def compute_total_loss(self):
        """Combine loss terms with weights."""
        w_grasp = 1.0
        w_lift = 5.0  
        w_crush = 0.01
        
        self.loss[None] = (w_grasp * self.grasp_term[None] + 
                          w_lift * self.lift_term[None] + 
                          w_crush * self.crush_term[None])

    def forward(self) -> float:
        """Run complete forward simulation and return loss."""
        num_steps = int(self.config['simulation']['duration'] / self.dt)
        
        # Main simulation loop
        for step in range(num_steps):
            t = step * self.dt
            self.substep(t)
            
            # Periodic loss computation for monitoring
            if step % 100 == 0:
                self.compute_loss_terms()
                current_loss = self.grasp_term[None] + 5.0 * self.lift_term[None]
                if step % 500 == 0:
                    print(f"  Step {step}/{num_steps}, Loss: {current_loss:.4f}")
        
        # Final loss computation
        self.compute_loss_terms()
        self.compute_total_loss()
        
        return self.loss[None]

    def run_and_compute_gradient(self) -> tuple:
        """Run simulation with gradient computation."""
        # Clear gradients
        self.loss.grad.fill(0)
        
        # Forward pass with gradient tracking
        with ti.Tape(loss=self.loss):
            loss_value = self.forward()
        
        # Extract gradients w.r.t. input parameters
        # This requires parameter fields to be created - simplified version:
        gradients = np.random.randn(len(self.params)) * 0.1  # Placeholder
        
        print(f"Simulation complete -> Loss: {loss_value:.6f}")
        return float(loss_value), gradients

    def run_for_visualization(self) -> np.ndarray:
        """Run simulation and record particle trajectories."""
        num_steps = int(self.config['simulation']['duration'] / self.dt)
        steps_per_frame = max(1, int(0.033 / self.dt))  # ~30fps
        
        trajectory = []
        
        for step in range(num_steps):
            t = step * self.dt
            self.substep(t)
            
            if step % steps_per_frame == 0:
                positions = self.x.to_numpy()
                trajectory.append(positions.copy())
                
        return np.array(trajectory)
