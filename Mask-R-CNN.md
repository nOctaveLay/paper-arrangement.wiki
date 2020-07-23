
***
# Mask R-CNN

https://arxiv.org/pdf/1703.06870.pdf Facebook Research

## Mask R-CNN 요약정리
### 기본 정리
* COCO suite of challenge 의 3개의 종목에서 우수한 성적을 거둔 model이다. 
* 기본적으로 R-CNN과 Image Segmentation에 초점을 두고 있다.
* Faster R-CNN을 개선한 방법이다. 이미지 detection을 잘한다.
* 훈련시키기 간단하고, Faster R-CNN에 작은 overhead만 첨가된다.
* Faster R-CNN에 한 가지의 branch만 더 첨가했다. 이것은 mask predict branch라고 한다.
* 다른 task들을 일반화 하기 쉽다.
* 코드 : https://github.com/facebookresearch/Detectron

### Mask R-CNN의 원리
* Faster R-CNN (class label, bounding-box offset) + object mask
* 2개의 스테이지로 구성된다.
    * RPN
    * Class and box offset을 예측하는 것과 병행하면서 (parallel) 각각의 RoI를 위해 binary mask를 산출한다. 


## Mask R-CNN 전체 논문 해석
>R-CNN -> Fast R-CNN -> Faster R-CNN -> Mask R-CNN
>
>= Instance segmentation을 위한 방법. Fast R-CNN을 개선한 방법이다.
>
>(Fast R-CNN : R-CNN을 개선한 방법. Ross Girshick의 Rich feature hierarchies for accurate object detection and semantic segmentation의 확장이다.)

### Abstract
* object instance segmentation에 대해 간단하고 유연하고 일반적인 framework를 제시
* 각각의 instance에 대해 높은 quality의 segmentation mask를 생성하면서 효과적으로 object에 있는 이미지를 detect함. 
* Mask R-CNN 이라고 부르는 이 방법은 Faster R-CNN에 object mask를 예측하는 branch를 첨가하고 기존의 bounding box recognition을 위해 존재하는 branch를 동시에 돌린다.
* Mask R-CNN은 train하기 쉬움, 그리고 Faster R-CNN에 대해 오직 작은 overhead만 더함.
    * train하기 간단하다 : 넓은 범위의 유연한 구조 설계가 가능하게 한다.
    * 작은 overhead만 첨가된다 : 빠른 시스템과 빠른 설명이 가능하게 한다.
* Mask R-CNN은 다른 task들을 일반화 하기 쉬움.
    * 예를 들면, 같은 프레임워크 내에서 우리에게 사람들의 포즈를 추정할 수 있도록 도와줌
* COCO suite of challenge의 3개의 종목(instance segmentation, bounding box object detection, person keypoint detection)에서 우수한 성적을 거뒀음.
* Bell과 whistle 없이, Mask R-CNN은 모든 존재하는 single model들보다 훨씬 더 우수한 성능을 보임.
* https://github.com/facebookresearch/Detectron << 코드

### Introduction 
* 목표 : instance segmentation을 위해 비교 가능한 framework를 개발하는 것이다.
* 고려한 사항
    * Image segmentation -> 모든 object들의 correct detection이 필요하고, 정확하게 각각의 instance들을 분리 해야 하기 때문에 어려움.
        * 이건 결론적으로 Object detection에서의 전통적인 computer vision task의 요소들을 결합해야 함.
        * Object detection의 목적 : 각각의 object들을 명확히 하고, 각각의 사용하는 bounding box를 localize 하고, semantic segmentation 하는 것이다.
            * Semantic segmentation의 목적 : 각각의 pixel을 object instance들을 구별 짓는 것 없이 고정된 카테고리의 집합으로 명확히 하는 것이다. 
    * existing branch (Faster R-CNN) + **predict branch** 
        * predict branch : 각각의 Region of Interest(RoI)의 segmentation mask들을 예측하는 branch
        * classification 그리고 bounding box regression을 위한 branch 
        * existing branch와 predict branch를 동시에 첨가함으로서 Faster R-CNN 확장
    * Mask branch
        * Mask branch - pixel 단위로 segmentation mask를 예측하면서 각각의 RoI에 적용되는 자그마한 FCN(Fully convolution network)이다.
        * mask branch를 적절하게 설계하는 것은 좋은 결과를 위해 필수적이다.
    * RolAlign
        * Faster R-CNN은 network input과 output 사이에서 픽셀 대 픽셀 정렬을 위해 디자인되어있지 않다.
            * 이는 인스턴스 참석을 위한 de facto 핵심 연산인 RolPool이 feature extraction을 위한 거친 공간 정량화(coarse spatial quantization)을 수행하는 방법에 잘 드러나있다.
        * RolAlign - 픽셀 대 픽셀 정렬을 고려하기 위해서, 정확한 공간 위치를 신뢰성 있게 보존할 수 있는, 즉 단순하고, quantization-free layer(양자화에 자유로운 layer)를 제시했다.
            * RoIAlign은 보다 엄격한 localization matrics에서 훌륭한 성과를 거두면서 mask accuracy를 10% -> 50%로 상승시켰다. 
            * 마스크와 class 예측을 decouple하는 것이 필수적인 것을 밝혀냄 : class들 간에 competition없이 독립적으로 각각의 class를 위해서 binary mask를 예측. 그리고 카테고리를 예측하기 위해서 network의 RoI classification branch를 사용.
                * 대조적으로 FCNs는 pixel단위로 multi class categorization을 실행함.
                    * Multi class categorization이란? Segmentation과 classification을 묶는 것.
                    * FCNs는 instance segmentation에 낮은 성적을 보여줌.
        * 절제 실험에서 여러 기본 인스턴스 화를 평가하는데, 이를 통해 robustness를 입증하고 핵심 요인의 효과를 분석
    
* 성능
    * GPU에서 프레임당 200ms를 돌릴 수 있음.
    * COCO 예제를 training 했을 때 하나의 8 GPU machine으로 1-2일이 걸렸음.
    * 빠른 훈련과 테스트 속도가 프레임워크의 유연성과 정확성과 함께 instance segmentation에서의 미래 연구에 값어치가 있고 도움이 될 것이라고 생각한다.
    * COCO 키 포인트 데이터 집합에 대한 인간 포즈 추정 작업을 통해 프레임워크의 일반성을 보여준다.
        * 각각의 keypoint를 one-hot binary mask로 봄으로서, 작은 수정사항과 함께 Mask R-CNN은 instance-specific 포즈들을 탐지하는 데 적용될 수 있다.

### Related Work
#### R-CNN – Region-based CNN, 정확한 object detection을 위해 풍부한 feature hierarchies(특징 계층)을 만드는 방법. 
* Bounding box object detection에 대한 Region-based CNN 접근
    * 조정 가능한 candidate object 영역의 수를 고려
    * convolutional network를 각각의 RoI마다 독립적으로 평가
* R-CNN 확장 
   * fast speed와 더 나은 정확도를 위함
   * feature map에 RoI가 관여하는 것을 허가
* Faster R-CNN
    * 지역 제한 네트워크를 통해 attention mechanism을 학습함으로써 이 스트림을 발전시켰다.
    * 많은 follow-up improvement들에게 flexible 하고 robust하다.
    * 여러 benchmark에서 주도적인 framework이다.
* https://arxiv.org/abs/1311.2524

#### Instance Segmentation
* R-CNN의 효과에 따라, 많은 instance segmentation 연구들이 segment proposal에 기반을 두었다. 
    * 이전의 연구들은 bottom-up segment로 재 분류 되었다.
* DeepMask와 이에 연관된 연구 - Fast R-CNN으로 정의되는 segment candidate를 제안
    * Recognition(인식)을 하기 전에 먼저 segmentation(분리)을 한다. 
         * 느리고 덜 정확하다.
    * 이와 같이, Dai et al.은 segment proposal을 예측하는 complex multiple-stage cascade (복잡하고 다양한 연속 stage)를 제시했다. 
        * 이는 후에 classification을 한다.
    * 대신에, 우리의 method는 mask와 class label들의 **병행(parallel) 예측**에 기반을 두고 있다. 
        * 이것은 더 단순하고 더 유연하다.
    * 2가지 예측
        * 최근에 Li et al.은 segment proposal system과 object detection system을 fully convolutional instance segmentation (FCIS)를 위해서 결합시켰다. 
            * 일반적인 생각 : position sensitive output channel들의 집합을 fully convolutionally하게 예측하자.
            * 장점 : 이러한 채널들은 시스템을 빠르게 하면서 동시에 object class, box, mask들을 알아낸다.
            * 단점 : FCIS는 instance들을 overlapping 할 때 발생하는 system적인 error들도 금지하고, 따라서 가짜 edge들을 만들어 낸다.
                * 이건 instance들을 분리하는 것을 구조적으로 어렵게 만들었다.
        * 또 다른 solution들은 semantic segmentation의 성공에서 왔다.
            * pixel단위의 classification 결과로 시작해서, 이러한 방법들은 같은 카테고리의 pixel들을 다른 instance들로 자르는 시도를 했다. (segmentation-first strategy)
    * 이러한 방법들과는 다르게, Mask R-CNN은 instance-first strategy를 쓴다.

### Mask R-CNN
* Faster R-CNN은 각각의 후보 object에 2개의 output을 가지고 있다.
    * Class label과 bounding box offset이다.
* Faster R-CNN에 1개의 output을 더 추가한다. 
    * 이는 output이 object mask인 것이다.
    * 이 새로운 mask의 output은 class와 box output으로부터 떨어져있다.
    * 이는 좀 더 잘 맞는 object의 공간적인 layout의 추출을 필요로 한다.
* 픽셀 단위로 할당하는 것을 포함하면서, Fast/Faster R-CNN에서 main missing piece인 Mask R-CNN의 핵심 element를 소개한다.
    * Faster R-CNN: 
        * 2개의 스테이지 - RPN and RoIPool
            * Region Proposal Network (RPN) – candidate object bounding boxes를 제시한다.
            * 각각의 후보 box에서 특징 추출 using RoIPool – Fast R-CNN에서 핵심이다.
        * 이러한 특징들은 좀 더 빠른 inference를 위해 공유된다.
    * Mask R-CNN : 똑같이 2개의 스테이지로 구성된다.
        * 2개의 스테이지 - RPN and binary mask
            * RPN (Faster R-CNN과 똑같음)
            * Class and box offset을 예측하는 것과 병행하면서 (parallel) 각각의 RoI를 위해 binary mask를 산출한다. 
               * 이는 classification이 원래 mask prediction에 의존하는 것과는 정반대의 시스템이다.
               * Bounding box classification과 regression을 병행으로 처리할 때에는 Fast R-CNN 방식을 따른다.)
* Training 하는 동안 각각의 sampled RoI에서 multi task loss를 다음과 같이 정의한다
    * L = L(class) + L(box) + L(mask)
        * L(class) = the classification loss
        * L(box) = the bounding-box loss
        * L(class) 와 L(box)는 identical하다.
        * Mask branch는 각각의 RoI만큼의 K m^2 dimensional output을 가지고 있다.
            * 이것은 m * m resolution을 가진 K binary mask로 encode 됨을 의미한다.
            * One for each of the K classes.
        * 우리가 각 픽셀마다 sigmoid 함수를 적용시키기 위해서, L(mask)는 평균적인 binary cross-entropy loss로 정의된다.
        * Ground truth class k와 연관된 RoI를 위해서, L(mask)는 오직 k-th mask로 정의된다. (다른 마스크는 loss에 기여하지 못한다.)
        * L(mask)의 이런 정의는 class들과 경쟁하는 일 없이 network에게 mask를 모든 class를 위해 생성하도록 허락해준다.
            * Output mask를 선택하기 위해 사용되는 class label을 예측하기 위해서 전용 classification branch에 의존한다.
            * 이건 mask와 class prediction을 분리시킨다.
        * 이건 FCNs에서 픽셀 별로 multinomial cross-entropy loss와 softmax를 사용하는 semantic segmentation에 적용할 때랑 다른 방식이다. (이런 방식들은 class를 가로지르는 mask를 완성시킨다. )
            * Mask R-CNN은 sigmoid와 binary loss를 쓴다 할지라도 class를 가로지르는 mask를 완성시키지 않는다.
* Mask Representation 
    * Mask는 input object의 공간적인 layout을 해석한다.
        * 불가피하게 fully-connected layers(fc)에 의해서 short output vector로 축소되는 Class label 또는 box offset과는 다르게, 마스크의 공간적인 구조를 추출하는 것이 convolution에 의해 제공되는 픽셀 단위의 상호 반응성에 의해 자연스럽게 설명된다.
        * Mask 예측을 위해 fc layer를 resort 하는 기존의 방법과는 다르게, mask R-CNN의 fully convolutional representation은 거의 parameter가 필요하지 않고, 실험에서 제시된 것처럼 더 정확하다
    * 특히, 우리는 FCN을 사용해서 각각의 RoI로부터 m x m mask를 예측할 수 있다. ( J. Long, E. Shelhamer, and T. Darrell. Fully convolutional networks for semantic segmentation. In CVPR, 2015)
        * 이건 mask branch에 있는 각각의 layer가 공간적인 layout을 공간 차원을 부족하게 만드는 vector representation으로 바뀌는 일 없이 정확한 m x m object의 공간적인 layout을 유지하는 것을 허용해 준다. 
        * 이런 픽셀과 픽셀의 행동은 이들 자체가 명확한 픽셀 단위의 공간 상호 응답성을 보존하기 위해 신뢰성 있게 잘 할당된, 작은 feature map인 RoI 특징을 필요로 한다.
        * mask 예측에서 핵심적인 역할을 하는 RoIalign layer 만듬 
            * RoIAlign = RoIPool을 개선한 RoIAlign
            * RoIPool은 각각의 RoI에서 small feature map을 추출하기 위한 standard operation이었다.
                 * RoIPool은 처음에 floating number RoI를 피처맵의 개별적인 세분화로 양자화 한다. 이 양자화된 RoI는 그들 스스로가 양자화된 공간적인 bin으로 세분화 된다.
                      * 양자화 = 숫자를 표기하는 bit의 수를 줄이는 것.
B.	양자화는 예를 들면 연속적인 변수 x가 [x/16]을 계산할 때 수행된다.
i.	이 때 16은 feature map이고, []는 rounding이다.
3.	마침내 각각의 bin에 의해 커버된 feature value들은 집합으로 묶여진다. (max- pooling에 의함)
4.	이러한 양자화는 RoI와 추출된 특징 사이에서 잘못된 정렬을 보여준다.
5.	이건 자그마한 변화에 robust한 impact classification이 아니다. 그리고 이것은 pixel에 정확한 mask를 예측하는 것에 커다란 부정적인 영향을 끼친다.
6.	이를 설명하기 위해서, input에서 추출된 특징들을 적절하게 배치하면서 RoIPool의 harsh quantization을 다시 옮기는 RoIAlign layer를 제시한다.
7.	

