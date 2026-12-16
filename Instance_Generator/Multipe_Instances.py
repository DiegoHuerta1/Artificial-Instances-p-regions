from .Single_Instance import Single_Instance_Generator
import json
import os


def instance_file_name(N: int, K: int, L: int, beta: float, seed: int) -> str:
    """
    Descriptive file name of an instance, e.g. "N300_K10_L10_b2_s1.pkl".
    """
    return f"N{N}_K{K}_L{L}_b{beta:g}_s{seed}.pkl"


class Folder_Generator:
    """
    Class to generate a folder full of graph instances for the p-regions problem.

    Each instance is saved as "N{N}_K{K}_L{L}_b{beta}_s{seed}.pkl" in the output folder,
    and "manifest.json" in the same folder lists the parameters of every instance.
    """

    def __init__(self, output_folder: str,
                mult_num_points: list[int], mult_num_regions: list[int],
                mult_num_features: list[int], mult_beta_parameter: list[float],
                mult_seed: list[int] | None = None, compute_status: bool = False):
        """
        Class constructor

        Args:
            output_folder (str): Folder where all instances are saved
            mult_num_points (list[int]): Number of points for each instance
            mult_num_regions (list[int]): Number of regions for each instance
            mult_num_features (list[int]): Number of features for each instance
            mult_beta_parameter (list[float]): Beta parameter for each instance
            mult_seed (list[int] or None, optional): Random seed for each instance.
                Defaults to None, which uses the instance index (0, 1, 2, ...).
            compute_status (bool, optional): Whether to compute the optimality certificate
                of each instance (slow for large N). Defaults to False.
        """
        # Default seeds: the instance index
        self.num_instances = len(mult_num_points)
        if mult_seed is None:
            mult_seed = list(range(self.num_instances))

        # Verify that all parameters consider the same number of instances
        assert len(mult_num_regions) == self.num_instances
        assert len(mult_num_features) == self.num_instances
        assert len(mult_beta_parameter) == self.num_instances
        assert len(mult_seed) == self.num_instances

        # Set parameters
        self.output_folder = output_folder
        self.N_list: list[int] = [int(N) for N in mult_num_points]
        self.K_list: list[int] = [int(K) for K in mult_num_regions]
        self.L_list: list[int] = [int(L) for L in mult_num_features]
        self.beta_list: list[float] = [float(beta) for beta in mult_beta_parameter]
        self.seed_list: list[int] = [int(seed) for seed in mult_seed]
        self.compute_status: bool = compute_status

        # Same parameters and seed give the same instance, so file names must be unique
        self.file_names: list[str] = [instance_file_name(*params) for params in
                                      zip(self.N_list, self.K_list, self.L_list,
                                          self.beta_list, self.seed_list)]
        repeated = sorted({name for name in self.file_names if self.file_names.count(name) > 1})
        if repeated:
            raise ValueError(f"Repeated instances (same parameters and seed): {repeated}")


    def generate_folder(self):
        """
        Main class to generate all instances in the folder
        """
        os.makedirs(self.output_folder, exist_ok=True)

        # Generate all instances
        manifest = []
        for instance_idx in range(self.num_instances):
            generator = Single_Instance_Generator(num_points = self.N_list[instance_idx],
                                                  num_regions = self.K_list[instance_idx],
                                                  num_features = self.L_list[instance_idx],
                                                  beta_parameter = self.beta_list[instance_idx],
                                                  seed = self.seed_list[instance_idx],
                                                  compute_status = self.compute_status)
            generator.generate_instance()
            file_name = self.file_names[instance_idx]
            generator.save_instance(os.path.join(self.output_folder, file_name))
            print(f"[{instance_idx + 1}/{self.num_instances}] {file_name}")

            manifest.append({"file": file_name,
                             "N": self.N_list[instance_idx],
                             "K": self.K_list[instance_idx],
                             "L": self.L_list[instance_idx],
                             "beta": self.beta_list[instance_idx],
                             "seed": self.seed_list[instance_idx],
                             "status": generator.graph["status"]})

        # List the parameters of every instance
        with open(os.path.join(self.output_folder, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
