
# U-Net

## Abstract
* 데이터 증강의 강력한 활용에 영향을 받는 network and training strategy
* 사용 가능한 작은 설명이 달려있는 data를 더 능률적으로 사용하기 위함
    * (approx.. 30 per application)
* Contracting path와 symmetric expanding path로 구성
    * Contracting path : context를 capture함
    * Symmetric expanding path : 정확한 localization을 가능하게 해줌
* 이런 network는 매우 적은 수의 이미지로부터 end-to-end(종단 간 종단 연결)로 segmentation을 학습
* 이런 네트워크는 ISBI에서 열렸던 electron microscopic stack 안에서의 신경 구조를 분리하는 대회에서 과거의 가장 훌륭했던 방법 (sliding-window convolutional network)를 압도함.
    * 512 x 512 이미지에서 빠른 network라는 것을 입증했다.
* 코드 : https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/

## Introduction
* 많은 visual task들에서 (특히 생물학 image processing에서) 요구되는 output은 localization을 반드시 포함해야 한다.
    * 즉, class label은 각각의 pixel에 할당된다고 가정된다.
* 생물의학에서, 훈련 이미지를 구하기 쉽지 않다.
    * 즉, 훈련 이미지를 줄이면서 학습 시킬 수 있어야 했다.
* Ciresan et al.은 sliding-window setup으로 network를 학습시켰다.
    * 목적
        * input으로 준 pixel의 주위를 local region으로 제공
        * 각각의 pixel의 class label을 예측하기 위함.
    * 장점
        * 첫째로, 이 네트워크는 localize 할 수 있다.
        * 둘째로, patch라고 불리는 training data들은 training image들보다 훨씬 많다.
    * 단점
        * Network가 매우 느리다.
        * 각각의 path를 위해 network가 독립적으로 실행되어야 한다.
        * Overlapping patch들 때문에 학습하는데 있어 많은 장애물들이 있다.
        * Localization accuracy와 context의 사용 사이에는 trade-off가 있다.
            * 더 큰 patch들은 localization accuracy를 줄이기 위해서 더 많은 max polling layer들이 필요하다.
            * 작은 patch들은 network들이 더 적은 context만 볼 수 있다.
            * 대부분의 연구들은 다중 layer들로부터 온 feature들을 설명하는 classifier를 제공했다.
            * 그렇지만, 좋은 localization과 좋은 use of context가 동시에 필요하다.
* U-net은 fully convolution network를 수정하거나 확장시켜서 만든 모델이다.
    * 이러면 좀 더 적은 수의 training image로 학습 시킬 수 있다.
    * 더 정확한 segmentation을 산출 할 수 있다.
    * [Fig 1]
* 이미지 segmentation에 있어 Fully convolution network의 Main idea
    * 연속된 layer에 의해 usual contracting network를 보충하는 것.
        * pooling operator는 upsampling operator로 대체
        * 이는 output의 resolution을 증가
    * localize하기 위해서 contracting path에서 온 high resolution features은 upsample된 output과 결합함
    * 이런 정보를 바탕으로 연속적인 convolution layer는 더 정확한 output을 모으는 것을 학습할 수 있다.
* Unet에서의 Main idea 수정
    * Upsampling part 
        * feature channel을 더 크게 만듬
            * network가 context information을 더 높은 resolution layer로 propagate 시키게 만듬
        * 결과적으로, expansive path는 contracting path와 symmetric하다.(대칭이다.) 
        * 따라서 u자형 모양이 나오게 된다.
     * Fully connected layer를 사용하지 않는다.
        * 단순히 각각의 convolution의 유효한 부분만 사용한다.
        * 즉, segmentation map은 입력 영상에서 full conext만 사용 가능하게 하는 pixel만 담고 있다.
        * 