## Explanation
https://github.com/horovod/horovod

Horovod is a distributed deep learning training framework for TensorFlow, Keras, PyTorch, and Apache MXNet. The goal of Horovod is to make distributed deep learning fast and easy to use.
* Horovod는 TensorFlow, Keras, PyTorch, 그리고 Apache MXNet에서 사용하기 위해 분배된 딥러닝 트레이닝 프레임워크다.
* 딥러닝을 빠르게, 사용하기 쉽게 만든다.

## 왜 Horovod를 사용해야 하는가?
single-CPU training scrpit로 돌리는 것을 쉽게 만들고, 많은 GPU에서 parallel하게 훈련시킬 수 있도록 이를 성공적으로 키우는 것

이게 배포되기 위해서 얼마나 많은 수정이 가해져야 하는가? 얼마나 실행하기 쉬운가? distribute 모드에서 얼마나 빠른가?
Horovod는 Inception V3와 ResNet-101에서 90퍼센트의 효율성을 보인다. VGG-16에게는 68퍼의 효율성을 보인다.

MPI와 NCCL을 그 자체로 설치하는 게 또 다른 혼란을 가져올 수 있겠지만, Horovod는 한 번만 기반 시설에 대해 다루면 된다. 
모델을 개발한 회사에 있는 다른 모든 것들은 scale에서 그들을 트레이닝하는 것의 단순함만 즐길 수 있다.

Horovod를 사용하기 위해서...

Note: Open MPI 3.1.3 has an issue that may cause hangs. The recommended fix is to downgrade to Open MPI 3.1.2 or upgrade to Open MPI 4.0.0.

1. If you've installed TensorFlow from PyPI, make sure that the g++-4.8.5 or g++-4.9 is installed.

2. If you've installed PyTorch from PyPI, make sure that the g++-4.9 or above is installed.

3. If you've installed either package from Conda, make sure that the gxx_linux-64 Conda package is installed.

To run on CPUs:

$ pip install horovod
To run on GPUs with NCCL:

$ HOROVOD_GPU_OPERATIONS=NCCL pip install horovod
This basic installation is good for laptops and for getting to know Horovod.

For more details on installing Horovod with GPU support, read Horovod on GPU.

For the full list of Horovod installation options, read the Installation Guide.

If you want to use Conda, read Building a Conda environment with GPU support for Horovod.

If you want to use Docker, read Horovod in Docker.

To compile Horovod from source, follow the instructions in the Contributor Guide.