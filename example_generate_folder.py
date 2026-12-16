from Instance_Generator import Folder_Generator

# Specify path to save instances
output_folder = "example_folder/"

# Specify the parameters for each instance: every beta with the same 10 seeds.
# Instances with the same N, K and seed share the points, the graph and the planted
# partition, so between them only the features (and the difficulty) change with beta.
betas = [2.0, 5.0]
seeds = list(range(10))

N_list = [100] * len(betas) * len(seeds)
K_list = [5] * len(betas) * len(seeds)
L_list = [5] * len(betas) * len(seeds)
beta_list = [beta for beta in betas for _ in seeds]
seed_list = seeds * len(betas)

# Generate the folder (files N100_K5_L5_b2_s0.pkl, ..., plus manifest.json)
generator = Folder_Generator(output_folder, N_list, K_list, L_list, beta_list, seed_list)
generator.generate_folder()
