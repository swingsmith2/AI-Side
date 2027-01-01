# Source before running TensorRT-LLM on this machine.
export CUDA_HOME="$HOME/.local/cuda-13.4"
export OPAL_PREFIX="$HOME/.local/openmpi/usr"
export PATH="$CUDA_HOME/bin:$HOME/.local/openmpi/usr/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$HOME/.local/openmpi/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PMIX_PREFIX="$HOME/.local/openmpi/usr"
export OMPI_MCA_btl="self,vader,tcp"
export OMPI_MCA_btl_tcp_if_include="lo"
export OMPI_MCA_oob_tcp_if_include="lo"
export OMPI_MCA_mtl="^ofi"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
