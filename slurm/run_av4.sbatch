#!/bin/bash
# Example SLURM script. Edit ACCOUNT/PARTITION and paths for your cluster.
#SBATCH --job-name=avv4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
B=$PWD; S=YOUR_PYTORCH_CONTAINER.sif   # NGC PyTorch 25.08 was used
# 1) features with Haar detector, 2) features with MTCNN, 3) fusion + certification sweep
apptainer exec --nv --bind $B $S python src/av3.py data/LAV-DF.tar out/lavdf_a data/metadata.json
apptainer exec --nv --bind $B $S python src/av4.py data/LAV-DF.tar out/lavdf_a out/lavdf_b
apptainer exec --bind $B $S python src/fuse4.py out/lavdf_a > out/fuse4.txt
apptainer exec --bind $B $S python src/fuse4.py out/lavdf_b > out/fuse4_mtcnn.txt
