envpath="/path/to/Environments/prefexpert"

conda create -p $envpath python=3.10 -y
conda init
conda activate $envpath

pip install torch
pip install -r requirements.txt
pip install jupyter ipykernel
pip install matplotlib pandas scipy einops
pip install -e .
cd peft
pip install -e .
cd ../