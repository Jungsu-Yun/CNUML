# 객체 탐지: 박스 · IoU · mAP부터 Faster R-CNN · RetinaNet · YOLO26 비교까지

충남대학교 수학과 딥러닝 특강 · 강의 노트

## 이 문서에 대하여

이 문서는 실습 노트북 [03_객체탐지.ipynb](03_객체탐지.ipynb) 의 강의 노트예요. 노트북은 코드를 실행하고 결과를 확인하는 곳이고, 이 문서는 **왜 그렇게 하는지, 식이 어떻게 나오는지, 결과를 어떻게 읽는지**를 노트북보다 자세히 풀어 쓴 곳이에요. 수업에서는 이 문서를 화면에 띄워 설명하면서 노트북을 함께 실행해요.

<a href="https://colab.research.google.com/github/Jungsu-Yun/CNUML/blob/main/03_%EA%B0%9D%EC%B2%B4%ED%83%90%EC%A7%80.ipynb" target="_parent"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>

- **절 번호와 제목은 노트북과 같아요.** 노트북의 5-2를 보고 있다면 이 문서의 5-2를 보면 돼요. 다만 노트북의 PART 7에는 절 번호가 없어서, 이 문서에서 7-1 ~ 7-4로 번호를 붙였어요.
- 그림과 숫자는 노트북을 처음부터 끝까지 실행한 결과(Apple M5 Pro `mps`, torch 2.15 · torchvision 0.29 · ultralytics 8.4.226)에서 가져왔어요. Faster R-CNN · RetinaNet은 8에폭, YOLO26은 30에폭을 학습했어요. 장치 · 라이브러리 버전 · 난수에 따라 다시 실행하면 숫자가 조금씩 달라져요. 특히 추론 시간(ms/img)은 실행할 때마다 몇 ms씩 달라요.
- 그림 번호(그림 1–21)는 노트북에서 그림이 나오는 순서와 같아요. 그림 5 · 6 · 9 · 12 · 13은 노트북의 마크다운 셀에 들어 있는 구조 그림이고, 나머지는 코드 셀의 출력이에요.

| 표시 | 뜻 |
|---|---|
| 💻 **노트북** | 이 절에 해당하는 노트북 셀. 90분 · 60분 진행에서 건너뛰는 셀도 여기에 적어요 |
| 💡 **핵심** | 꼭 가져가야 할 내용 |
| ⚠️ **주의** | 자주 하는 실수, 해석의 함정 |
| ⏱ | 진행 시간과 수업 운영 팁 |
| **(심화)** | 90분 진행에서도 건너뛰는 내용이에요. 시간이 남거나 복습할 때 보세요 |
| **생각해 볼 질문** | 수업 중에 던질 질문이에요. 답은 접혀 있어서 '답'을 눌러야 보여요 |

## 목차

- [PART 0. 환경 설정 (90분: 5분 · 60분: 3분)](#part-0-환경-설정-90분-5분--60분-3분)
  - [0-1. 의존성 설치](#0-1-의존성-설치)
  - [0-2. 라이브러리 불러오기와 장치 선택](#0-2-라이브러리-불러오기와-장치-선택)
  - [0-3. 데이터 준비](#0-3-데이터-준비)
- [PART 1. 객체 탐지의 기본: 박스 · IoU · NMS · mAP (90분: 12분 · 60분: 8분)](#part-1-객체-탐지의-기본-박스--iou--nms--map-90분-12분--60분-8분)
  - [1-1. 문제 설정](#1-1-문제-설정)
  - [1-2. 박스 표현](#1-2-박스-표현)
  - [1-3. IoU (Intersection over Union)](#1-3-iou-intersection-over-union)
  - [1-4. NMS (Non-Maximum Suppression)](#1-4-nms-non-maximum-suppression)
  - [1-5. 평가 지표: 정밀도 · 재현율 · AP · mAP](#1-5-평가-지표-정밀도--재현율--ap--map)
- [PART 2. 웨이퍼 표면 결함 데이터 (90분: 8분 · 60분: 5분)](#part-2-웨이퍼-표면-결함-데이터-90분-8분--60분-5분)
  - [2-1. 데이터셋 소개](#2-1-데이터셋-소개)
  - [2-2. 클래스별 예시](#2-2-클래스별-예시)
  - [2-3. 박스 크기 분포](#2-3-박스-크기-분포)
  - [2-4. 학습 · 검증 · 테스트 분할](#2-4-학습--검증--테스트-분할)
  - [2-5. 데이터 증강과 DataLoader](#2-5-데이터-증강과-dataloader)
- [PART 3. 2-stage 모델: Faster R-CNN (90분: 17분 · 60분: 11분)](#part-3-2-stage-모델-faster-r-cnn-90분-17분--60분-11분)
  - [3-0. 세 모델 한눈에 보기](#3-0-세-모델-한눈에-보기)
  - [3-1. 구조](#3-1-구조)
  - [3-2. 앵커와 박스 회귀](#3-2-앵커와-박스-회귀)
  - [3-3. 앵커 매칭: 작은 결함은 앵커와 잘 맞을까?](#3-3-앵커-매칭-작은-결함은-앵커와-잘-맞을까)
  - [3-4. 손실 함수](#3-4-손실-함수)
  - [3-5. 학습](#3-5-학습)
  - [3-6. 두 단계 들여다보기: 제안 영역 → 최종 탐지](#3-6-두-단계-들여다보기-제안-영역--최종-탐지)
- [PART 4. 1-stage 모델: RetinaNet (90분: 13분 · 60분: 8분)](#part-4-1-stage-모델-retinanet-90분-13분--60분-8분)
  - [4-1. 구조](#4-1-구조)
  - [4-2. 얼마나 불균형할까?](#4-2-얼마나-불균형할까)
  - [4-3. Focal Loss](#4-3-focal-loss)
  - [4-4. 학습](#4-4-학습)
  - [4-5. 조밀 예측 들여다보기](#4-5-조밀-예측-들여다보기)
- [PART 5. 1-stage 모델: YOLO26 (90분: 13분 · 60분: 9분)](#part-5-1-stage-모델-yolo26-90분-13분--60분-9분)
  - [5-1. 구조](#5-1-구조)
  - [5-2. 학습 때 양성 고르기 (라벨 할당)](#5-2-학습-때-양성-고르기-라벨-할당)
  - [5-3. 데이터를 YOLO 형식으로 내보내기](#5-3-데이터를-yolo-형식으로-내보내기)
  - [5-4. 학습](#5-4-학습)
  - [5-5. NMS가 꼭 필요할까?](#5-5-nms가-꼭-필요할까)
- [PART 6. 비교 실험 (90분: 17분 · 60분: 13분)](#part-6-비교-실험-90분-17분--60분-13분)
  - [6-1. 정확도 · 크기 · 속도](#6-1-정확도--크기--속도)
  - [6-2. 클래스별 PR 곡선 (IoU 0.5)](#6-2-클래스별-pr-곡선-iou-05)
  - [6-3. 점수 문턱값 고르기 (검증 세트) → 테스트 성능](#6-3-점수-문턱값-고르기-검증-세트--테스트-성능)
  - [6-4. 예측 결과 나란히 보기](#6-4-예측-결과-나란히-보기)
  - [6-5. 오류 분석: 탐지 혼동 행렬](#6-5-오류-분석-탐지-혼동-행렬)
- [PART 7. 정리 (90분: 5분 · 60분: 3분)](#part-7-정리-90분-5분--60분-3분)
  - [7-1. 개념 정리](#7-1-개념-정리)
  - [7-2. 이 실험의 한계](#7-2-이-실험의-한계)
  - [7-3. 과제](#7-3-과제)
  - [7-4. 참고 자료](#7-4-참고-자료)
- [부록. 수업 준비 체크리스트](#부록-수업-준비-체크리스트)
  - [수업 전](#수업-전)
  - [수업 시작 직후](#수업-시작-직후)
  - [셀별 진행](#셀별-진행)
  - [실행 시간과 메모리](#실행-시간과-메모리)
  - [자주 나오는 질문](#자주-나오는-질문)

## 학습 목표

1. 객체 탐지를 **분류 + 위치 회귀 + 집합 예측** 문제로 정식화하고, 박스 표현 · IoU · NMS · mAP를 수식과 코드로 설명할 수 있다. (PART 1)
2. 2-stage(Faster R-CNN)와 1-stage(RetinaNet · YOLO26), 앵커 기반과 앵커 없는 방식의 구조 차이를 그림으로 설명할 수 있다. (3-0, 3-1, 4-1, 5-1)
3. 학습 때 어떤 예측을 양성으로 볼지(**라벨 할당**)가 클래스 불균형 · 작은 물체 · NMS와 어떻게 이어지는지 설명할 수 있다. (3-3, 4-2, 4-3, 5-2, 5-5)
4. COCO로 사전학습된 탐지 모델을 PyTorch(`torchvision`, `ultralytics`)로 미세조정하고, 세 모델을 **같은 데이터 분할 · 같은 평가 코드**로 비교 · 해석할 수 있다. (3-5, 4-4, 5-4, PART 6)

## 진행표

| 구간 | 내용 | 90분 진행 | 60분 진행 |
|---|---|---|---|
| PART 0 | 환경 설정 · 데이터 준비 | 5분 | 3분 |
| PART 1 | 객체 탐지의 기본: 박스 · IoU · NMS · mAP | 12분 | 8분 |
| PART 2 | 웨이퍼 표면 결함 데이터 | 8분 | 5분 |
| PART 3 | 2-stage: Faster R-CNN (학습 포함) | 17분 | 11분 |
| PART 4 | 1-stage ①: RetinaNet (학습 포함) | 13분 | 8분 |
| PART 5 | 1-stage ②: YOLO26 (학습 포함) | 13분 | 9분 |
| PART 6 | 비교 실험: 정확도 · 속도 · 오류 분석 | 17분 | 13분 |
| PART 7 | 정리 · 과제 | 5분 | 3분 |

> ⏱ **90분 진행**: 제목에 **(심화)** 가 붙은 셀은 건너뛰어요 (1-5의 pycocotools 비교, 6-5의 크기별 재현율 · 부트스트랩).
>
> ⏱ **60분 진행**: (심화)에 더해 1-5의 손 계산 예제와 3-3의 앵커 매칭 분석을 건너뛰어요. 건너뛴 셀에서 만든 변수는 뒤에서 쓰지 않아요.
>
> ⏱ **학습 시간**: 학습 셀은 모델마다 5~10분 정도 걸려요 (이 문서의 실행: Faster R-CNN 6.9분 · RetinaNet 5.6분 · YOLO26 7.4분, 검증 시간 제외). 수업 전에 한 번 끝까지 실행해 `checkpoints/` 를 만들어 두면, 수업 중에는 학습 셀이 저장된 가중치를 불러와서 노트북 전체가 1분 안에 끝나요. 부록의 체크리스트를 보세요.

## 전체 흐름

이번 시간은 **같은 데이터 · 같은 평가 코드로 세 가지 탐지 모델을 비교하는 이야기**예요. 모델마다 바뀌는 건 "예측을 어떤 단위로 만들고(앵커 · 제안 영역 · 위치), 학습 때 어떤 예측을 정답과 짝지으며(라벨 할당), 중복 예측을 어떻게 정리하느냐(NMS)"예요.

1. **기본 (PART 1)**: 탐지는 개수가 정해지지 않은 (박스, 클래스, 점수)의 집합을 내는 문제예요. 예측과 정답을 짝짓는 기준(IoU), 중복을 지우는 방법(NMS), 성능을 재는 방법(AP · mAP)을 직접 구현하고 `torchvision` · `pycocotools` 와 같은 값이 나오는지 확인해요.
2. **데이터 (PART 2)**: 680×680 다이(die) 표면 이미지 500장. 10px대 점 결함(`particle`)부터 이미지 전체를 덮는 결함(`liquid_residual`)까지 크기 범위가 아주 넓어요. 이 사실이 PART 3 ~ 6 전체를 관통해요.
3. **2-stage (PART 3)**: Faster R-CNN은 RPN이 후보 1,000개를 고르고, 후보마다 RoIAlign으로 특징을 잘라 정밀하게 분류해요. 작은 결함은 앵커와 잘 맞지 않는다는 문제를 3-3에서 확인해요.
4. **1-stage, 앵커 기반 (PART 4)**: RetinaNet은 앵커 약 93,000개를 한 번에 분류해요. 음성 : 양성이 약 3,500 : 1인 불균형을 Focal Loss와 편향 초기화로 다뤄요.
5. **1-stage, 앵커 없음 (PART 5)**: YOLO26은 위치 9,261개마다 박스 하나를 내고, 학습 중인 모델의 예측 품질로 양성을 골라요(TAL). 물체마다 양성을 하나만 두는 헤드를 함께 학습해서 NMS 없이도 쓸 수 있어요.
6. **비교 (PART 6)**: 정확도 · 크기 · 속도 · IoU 기준별 AP · PR 곡선 · 문턱값 · 오류 유형 · 부트스트랩 신뢰구간으로 세 모델을 비교해요. 결론은 "전체 정확도 차이는 테스트 77장으로 가릴 수 없고, 분명한 차이는 속도와 클래스 · 크기별 강약"이에요.

| PART | 묻는 질문 | 핵심 도구 |
|---|---|---|
| 0 | 실습 환경과 데이터를 어떻게 준비할까? | `device`, AMP, `ultralytics` 버전, Drive 압축 파일 |
| 1 | 탐지 결과를 어떻게 표현하고, 짝짓고, 평가할까? | 박스 표현, IoU, NMS, PR 곡선, 101점 AP, mAP@[.5:.95] |
| 2 | 데이터는 어떻게 생겼고, 어떻게 나눌까? | YOLO 라벨, 크기 분포, 반복 층화 분할, $D_4$ 대칭 증강 |
| 3 | 후보를 먼저 고르면 무엇이 좋을까? | 앵커, 박스 변환 $\mathbf t$, RPN, RoIAlign, 표본추출, warm-up + 코사인 |
| 4 | 모든 앵커를 한 번에 분류할 때의 불균형은 어떻게 다룰까? | Focal Loss, 편향 초기화 $\pi$, 조밀 예측 지도 |
| 5 | 앵커 없이, NMS 없이 탐지할 수 있을까? | $(l,t,r,b)$ 거리, TAL, CIoU, one-to-many · one-to-one 헤드, `ultralytics` |
| 6 | 세 모델은 무엇이 다르고, 그 차이는 믿을 만할까? | mAP · AP@IoU, PR, $F_1$ 문턱값, 혼동 행렬, 크기별 재현율, 부트스트랩 |
| 7 | 무엇을 배웠고, 이 실험의 한계는 무엇일까? | 정리 표, 과제 |

## 표기법

| 기호 | 의미 | 처음 나오는 곳 |
|---|---|---|
| $\mathbf b=(x_1,y_1,x_2,y_2)$ | 박스 (왼쪽 위 · 오른쪽 아래 꼭짓점, 픽셀). $x$ 는 오른쪽, $y$ 는 아래쪽이 양의 방향 | 1-2 |
| $\mathbf g$, $\hat{\mathbf b}$ | 정답(ground truth) 박스, 예측 박스 | 1-1 |
| $c\in\lbrace1,\dots,C\rbrace$, $0$ | 결함 클래스 번호 ($C=4$), 배경 | 1-1, 2-1 |
| $s\in[0,1]$ | 예측의 신뢰도 점수(score) | 1-1 |
| $\operatorname{IoU}(A,B)$ | 두 박스의 겹침 정도 $\lvert A\cap B\rvert/\lvert A\cup B\rvert$ | 1-3 |
| $\tau$ | NMS의 IoU 문턱값 | 1-4 |
| $P,\ R,\ \tilde P(r)$ | 정밀도, 재현율, 정밀도 포락선 | 1-5 |
| AP, mAP, mAP@0.5, mAP@[.5:.95] | 평균 정밀도, 클래스(와 IoU 기준) 평균 | 1-5 |
| $s^\ast$ | 검증 세트에서 고른 점수 문턱값 | 6-3 |
| $\mathbf a=(a_x,a_y,a_w,a_h)$ | 앵커 박스 (중심 · 크기) | 3-2 |
| $\mathbf t=(t_x,t_y,t_w,t_h)$ | 앵커에서 정답으로 가는 변환 (박스 회귀의 타깃) | 3-2 |
| P2 ~ P7 | FPN의 층. P$k$ 는 보폭(stride) $2^k$ 의 특징 지도 | 3-0 |
| $p,\ p_t$ | 시그모이드 확률, 정답 쪽 확률 | 4-3 |
| $\gamma,\ \alpha$ | Focal Loss의 집중 계수, 양성 가중치 | 4-3 |
| $\pi$ | 분류 층의 초기 확률 (prior) | 4-3 |
| $(l,t,r,b)$ | 앵커 없는 모델에서 한 위치로부터 박스의 왼쪽 · 위 · 오른쪽 · 아래 변까지 거리 (보폭 단위) | 5-1 |
| $\mathbf p=(p_x,p_y)$ | 특징 지도 칸의 중심 좌표 | 5-1 |
| $\hat s,\ u$ | (TAL) 예측한 정답 클래스 점수, 예측 박스와 정답의 IoU | 5-2 |

> ⚠️ **주의**: 같은 글자가 여러 뜻으로 쓰이는 곳이 있어요. 문맥으로 구분하세요.
>
> - $s$ 는 점수(score)지만, 5-1의 박스 식에서는 **보폭(stride)** 이에요. 5-2의 점수는 헷갈리지 않게 $\hat s$ 로 써요.
> - $t$ 는 1-5에서 IoU 기준, 3-2에서 박스 변환 $\mathbf t$, 5-1에서 위쪽 거리($l,t,r,b$ 의 $t$), 5-2에서 TAL의 정렬 점수예요.
> - $\alpha,\ \beta$ 는 4-3의 Focal Loss($\alpha=0.25$), 3-4의 Smooth L1($\beta=1/9$), 5-2의 TAL($\alpha=0.5,\ \beta=6$)에서 서로 다른 뜻이에요.
> - $\pi$ 는 4-3에서 초기 확률(0.01), 5-2의 CIoU 식에서는 원주율이에요.
> - $p$ 는 4-3에서 시그모이드 확률, 5-1에서 칸의 중심점 $\mathbf p$ 예요.

---

## PART 0. 환경 설정 (90분: 5분 · 60분: 3분)

> ⏱ **강의 팁**: 수업을 시작하자마자 0-1 → 0-2 → 0-3을 실행해 두세요. Colab에서는 0-1의 `ultralytics` 설치와 0-3의 Drive 연결 · 압축 풀기에 시간이 조금 걸려요. 그동안 PART 1(가짜 박스만 써요)을 설명하면 돼요. 데이터는 2-1에서 처음 필요해요.

### 0-1. 의존성 설치

> 💻 **노트북**: 0-1의 패키지 표와 첫 번째 코드 셀 (Colab · 로컬을 구분해 `%pip` 로 설치)

| 패키지 | 용도 | 확인한 버전 |
|---|---|---|
| `torch` | 텐서 연산 · 자동미분 · 학습 | 2.4 ~ 2.15 |
| `torchvision` | Faster R-CNN · RetinaNet 모델과 COCO 가중치, `ops`(IoU · NMS · Focal Loss) | 0.19 ~ 0.29 |
| `Pillow` | BMP 이미지 읽기 | 10.4 ~ 13.0 |
| `matplotlib` | 시각화 | 3.8 ~ 3.11 |
| `numpy` | 이미지 배열 변환 (계산은 `torch` 로 해요) | 1.26 ~ 2.5 |
| `ultralytics` | YOLO26 모델 · 학습 · 추론 (PyTorch 기반, AGPL-3.0) | 8.4.142 ~ 8.4.226 |

"확인한 버전"은 양 끝 조합(가장 오래된 조합: torch 2.4.1 · torchvision 0.19.1 · numpy 1.26.4 · matplotlib 3.8.4 · Pillow 10.4 · ultralytics 8.4.142, 가장 새 조합: 0-2의 출력)으로 노트북 전체를 실행해 본 범위예요.

**왜 `ultralytics` 를 따로 설치할까?** `torchvision` 에는 YOLO 계열 모델이 없어요. YOLOv5 이후 YOLO 계열의 표준 구현은 Ultralytics 사의 `ultralytics` 패키지이고, 최신 모델 YOLO26의 COCO 사전학습 가중치도 여기서 받아요. 내부는 PyTorch `nn.Module` 이라 PART 5에서 헤드를 직접 꺼내 볼 수 있어요. 라이선스가 AGPL-3.0이라서, 수업 · 연구에는 문제가 없지만 이 코드를 넣은 서비스를 공개할 때는 소스 공개 의무가 생길 수 있어요.

**왜 8.4.142 이상일까?** PART 5에서 쓰는 `predict(..., nms=False)` 의 뜻이 8.4.142에서 바뀌었어요. 8.4.141 이전에는 `nms` 가 "내보낼 때 NMS를 모델에 넣을지"였고, NMS 없는 헤드를 고르는 인자는 `end2end` 였어요. 8.4.142부터 `nms=None`(기본)은 "one-to-many 헤드 + NMS", `nms=False` 는 "one-to-one 헤드, NMS 없음"이에요.

#### 코드 읽기

```python
import sys
if "google.colab" in sys.modules:
    print("Colab 환경: ultralytics만 설치해요 (나머지는 이미 설치되어 있어요)")
    %pip install -q "ultralytics>=8.4.142"
else:
    print("로컬 환경: torch · torchvision · Pillow · matplotlib · numpy · ultralytics를 확인/설치해요")
    %pip install -q "torch>=2.4" "torchvision>=0.19" pillow "matplotlib>=3.8" "numpy>=1.26" "ultralytics>=8.4.142"
print("완료")
```

- `sys.modules` 는 지금까지 불러온 모듈의 딕셔너리예요. Colab 커널은 시작할 때 `google.colab` 을 미리 불러오니까, 이 이름이 있는지로 환경을 구분해요. `import` 를 시도하지 않으니 로컬에서 `ImportError` 도 없어요.
- `%pip` 는 **지금 실행 중인 커널의 파이썬**에 설치하는 매직 명령이에요. `!pip` 는 다른 파이썬에 설치될 수 있어서 쓰지 않아요. `-q` 는 진행 메시지를 줄여요.
- 이미 조건을 만족하는 패키지는 다시 받지 않아서, 두 번째 실행부터는 금방 끝나요.

#### 결과

```text
로컬 환경: torch · torchvision · Pillow · matplotlib · numpy · ultralytics를 확인/설치해요
Note: you may need to restart the kernel to use updated packages.
완료
```

#### 해석

`Note: you may need to restart the kernel ...` 은 `%pip` 가 항상 출력하는 안내예요. **이미 불러온 패키지를 새 버전으로 바꿨을 때만** 커널을 다시 시작하면 돼요. 처음 설치한 `ultralytics` 는 아직 불러온 적이 없으니 재시작하지 않아도 돼요.

> ⚠️ **주의**: Colab에서 `pip install torch` 를 직접 실행하지 마세요. Colab의 `torch` · `torchvision` 은 CUDA 라이브러리와 짝을 맞춰 설치되어 있어서, 다시 설치하면 수 GB를 새로 받거나 짝이 어긋날 수 있어요. `ultralytics` 는 `torch>=1.8` 만 요구해서 Colab의 `torch` 를 건드리지 않아요.

### 0-2. 라이브러리 불러오기와 장치 선택

> 💻 **노트북**: 0-2의 코드 셀 (import, 시드, 장치 선택, `autocast`, 그림 설정, 버전 출력, `sync`)

#### 장치와 혼합 정밀도(AMP)

GPU(`cuda`) → Apple Silicon(`mps`) → CPU 순서로 장치를 골라요. `cuda` 에서는 **자동 혼합 정밀도(AMP)** 로 학습해요.

- `float16` 은 `float32` 보다 메모리가 절반이고, 최신 GPU의 텐서 코어에서 행렬곱이 몇 배 빨라요. 대신 표현 범위가 좁아요. 가장 큰 수가 65,504이고, 정규화된 가장 작은 양수가 약 $6.1\times10^{-5}$ 예요.
- 그래서 `torch.autocast` 는 행렬곱 · 합성곱처럼 범위 문제가 적고 빨라지는 연산만 `float16` 으로 하고, 합 · 소프트맥스 · 손실처럼 정밀도가 중요한 연산과 가중치 갱신은 `float32` 로 해요.
- 작은 기울기는 `float16` 에서 0으로 사라질 수 있어요(underflow). `GradScaler` 는 손실에 큰 수 $S$(처음 $2^{16}$)를 곱해서 역전파하고, 갱신 직전에 기울기를 $S$ 로 다시 나눠요. 기울기에 `inf` · `NaN` 이 생기면 그 반복은 건너뛰고 $S$ 를 절반으로, 2,000번 연속 문제가 없으면 $S$ 를 두 배로 바꿔요.

`mps` · CPU에서는 AMP를 쓰지 않아요 (`USE_AMP = device.type == "cuda"`).

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
# ── 1. 표준 라이브러리 ─────────────────────────────────────────
import math
import json
import shutil                                    # 5-3 이미지 복사, 5-4 체크포인트 복사
import time
import zipfile                                   # 0-3 Colab에서 Drive 압축 풀기
from collections import Counter                  # 클래스별 개수 세기
from contextlib import nullcontext               # "아무 일도 안 하는" with 문맥
from importlib.metadata import version as pkg_version   # 패키지를 불러오지 않고 버전만 읽기
from pathlib import Path

# ── 2. 과학 계산 · 딥러닝 ──────────────────────────────────────
import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset, DataLoader
# 우리가 직접 만든 IoU · NMS · Focal Loss를 확인할 기준 구현
from torchvision.ops import box_iou as tv_box_iou, nms as tv_nms, sigmoid_focal_loss
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor   # 3-2에서 마지막 층 교체
from PIL import Image
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches             # 박스(Rectangle) 그리기

# ── 3. 시드 · 장치 · AMP ───────────────────────────────────────
SEED = 0
torch.manual_seed(SEED)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():          # Apple Silicon GPU
    device = torch.device("mps")
else:
    device = torch.device("cpu")
USE_AMP = device.type == "cuda"


def autocast():
    # CUDA에서만 혼합 정밀도(float16)로 계산해요. 다른 장치에서는 아무 일도 하지 않는 문맥이에요
    return torch.autocast("cuda", dtype=torch.float16) if USE_AMP else nullcontext()

# ── 4. 그림 기본 설정: 해상도 110 dpi, 옅은 격자, 위 · 오른쪽 테두리 제거 ──
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

# ── 5. 버전 · 장치 출력과 경고 ─────────────────────────────────
for name, mod in [("torch", torch), ("torchvision", torchvision), ("numpy", np), ("matplotlib", matplotlib)]:
    print(f"{name:12s}{mod.__version__}")
print(f"{'Pillow':12s}{Image.__version__}")
UL_VERSION = pkg_version("ultralytics")          # ultralytics는 PART 5에서 불러와요
print(f"{'ultralytics':12s}{UL_VERSION}")
if tuple(int(v) for v in UL_VERSION.split(".")[:3]) < (8, 4, 142):     # 문자열이 아니라 정수 튜플로 비교
    print("⚠️ PART 5의 predict(nms=...) 옵션에는 ultralytics 8.4.142 이상이 필요해요. 0-1 셀로 업그레이드하세요.")
print(f"{'device':12s}{device}" + (f"  ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
if device.type == "mps" and tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) < (2, 15):
    print("⚠️ 이 노트북을 만들 때 torch 2.4 · 2.6 · 2.9의 mps에서는 Faster R-CNN 학습이 멈추거나 발산했어요. "
          "학습이 이상하면 torch를 최신 버전으로 올리세요 (2.15에서 확인).")
if device.type == "cpu":
    print("⚠️ GPU가 없어요. Colab이라면 '런타임 → 런타임 유형 변경 → T4 GPU' 후 다시 실행하세요. "
          "CPU에서는 PART 3 ~ 5의 학습을 아주 짧게만 해요.")


def sync():
    # GPU 연산은 비동기라서, 시간을 잴 때는 끝날 때까지 기다려야 해요
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
```

</details>

```python
UL_VERSION = pkg_version("ultralytics")
if tuple(int(v) for v in UL_VERSION.split(".")[:3]) < (8, 4, 142):
```

- `importlib.metadata.version` 은 설치 정보만 읽어서 `ultralytics` 를 **불러오지 않아요**. `ultralytics` 를 불러오면 `torch` · `numpy` 의 출력 형식 같은 전역 설정을 바꾸기 때문에, 실제로 불러오는 건 PART 5에서 해요.
- 버전은 문자열 그대로 비교하면 안 돼요. `"8.4.99" > "8.4.142"` 는 문자 순서로 `True` 예요. 정수 튜플 `(8, 4, 99) < (8, 4, 142)` 로 비교해요.

```python
def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()
```

GPU 연산은 **비동기**예요. 파이썬은 GPU에 일을 넣어 두고 바로 다음 줄로 넘어가요. 그래서 `time.time()` 만으로 재면 "일을 넣는 데 걸린 시간"이 나와요. 3-5의 에폭 시간, 6-1의 추론 시간을 잴 때 `sync()` 로 GPU가 끝날 때까지 기다린 뒤 시계를 봐요.

#### 결과

```text
torch       2.15.0
torchvision 0.29.2
numpy       2.5.5
matplotlib  3.11.2
Pillow      13.0.0
ultralytics 8.4.226
device      mps
```

#### 해석

이 문서의 숫자는 위 버전 · `mps` 장치에서 나온 거예요. Colab T4라면 `device cuda (Tesla T4)` 가 출력되고 AMP로 학습해요.

> ⚠️ **주의**: Mac에서는 최신 `torch` 를 쓰세요. 이 노트북을 만들 때 torch 2.4 · 2.6 · 2.9의 `mps` 에서는 Faster R-CNN 학습이 첫 반복에서 몇 분씩 멈춘 뒤 손실이 발산했어요 (CPU · RetinaNet은 정상, torch 2.15에서는 정상). 셀이 경고를 출력해요.

**생각해 볼 질문**

1. 0-2에서 `sync()` 를 빼고 6-1의 추론 시간을 재면 어떻게 될까요?

<details><summary>답</summary>

GPU에 연산을 넣는 시간만 재게 돼서 실제보다 짧게 나와요. 게다가 다음 반복의 연산이 앞 반복의 연산 뒤에 줄을 서니까, 어느 반복에서 기다림이 생기느냐에 따라 숫자가 들쭉날쭉해져요. 반복 전후로 `sync()` 를 불러서 "줄에 선 연산이 모두 끝날 때까지"를 재야 해요. CPU에서는 연산이 동기라서 `sync()` 가 필요 없어요.

</details>

### 0-3. 데이터 준비

> 💻 **노트북**: 0-3의 코드 셀 (`find_data_dir`, Colab에서는 Drive 압축 풀기)

**Wafer Surface Defect** 데이터셋(IEEE DataPort, M. Li, 2024, DOI [10.21227/7x9f-zt52](https://doi.org/10.21227/7x9f-zt52))을 써요. 다이 한 개를 찍은 680×680 BMP 이미지 500장과, 이미지마다 YOLO 형식 라벨 파일 하나가 있어요. 라이선스는 CC BY 4.0이라 출처를 밝히면 수업 · 재배포에 쓸 수 있어요.

#### 코드 읽기

```python
import os

def find_data_dir():
    cands = [Path(os.environ["WAFER_DIR"])] if "WAFER_DIR" in os.environ else []   # 1순위: 환경변수
    cands += [Path("my dataset"), Path("/content/wafer")]                          # 2 · 3순위
    for p in cands:
        if (p / "images").is_dir() and (p / "labels").is_dir():                    # 두 폴더가 다 있어야 해요
            return p
    return None

DATA_DIR = find_data_dir()
if DATA_DIR is None and "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")                                   # Drive 접근 권한을 묻는 창이 떠요
    DRIVE_ZIP = Path("/content/drive/MyDrive/my dataset.zip")       # ← 올린 위치에 맞게 바꾸세요
    with zipfile.ZipFile(DRIVE_ZIP) as zf:
        zf.extractall("/content/wafer")                             # images/ · labels/ 가 풀려요
    DATA_DIR = find_data_dir()

assert DATA_DIR is not None, "데이터 폴더를 찾지 못했어요. 위 안내대로 'my dataset' 폴더나 압축 파일을 준비하세요."
n_img = len(list((DATA_DIR / "images").glob("*.bmp")))
n_lab = len(list((DATA_DIR / "labels").glob("*.txt")))
print(f"DATA_DIR = {DATA_DIR}   이미지 {n_img}장 · 라벨 {n_lab}개")
```

- 데이터를 찾는 순서는 ① 환경변수 `WAFER_DIR` ② 노트북 옆의 `my dataset/` ③ Colab의 `/content/wafer` 예요. 찾지 못했고 Colab이면 Drive의 압축 파일(85.6MB, 풀면 약 690MB)을 풀어요.
- 압축은 Colab의 로컬 디스크(`/content`)에 풀어요. Drive에 있는 파일을 바로 읽으면 이미지마다 네트워크를 거쳐서 2-1의 불러오기가 훨씬 느려요.
- Colab 세션이 끝나면 `/content` 가 지워지니까, 새 세션에서는 이 셀이 다시 압축을 풀어요.

#### 결과

```text
DATA_DIR = /Users/jungsu/Desktop/src/CNUML/my dataset   이미지 500장 · 라벨 500개
```

> ⚠️ **주의**: Colab에서 `FileNotFoundError` 가 나면 압축 파일이 **내 드라이브 맨 위**에 `my dataset.zip` 이라는 이름으로 있는지 확인하세요. 다른 폴더에 있다면 `DRIVE_ZIP` 경로를 고치면 돼요.

---

## PART 1. 객체 탐지의 기본: 박스 · IoU · NMS · mAP (90분: 12분 · 60분: 8분)

> ⏱ **강의 팁**: PART 1은 가짜 박스만 쓰니 0-3이 도는 동안 시작해도 돼요. 60분 진행이면 1-5의 손 계산 예제를 건너뛰고 AP 식의 의미만 짚어요.

### 1-1. 문제 설정

> 💻 **노트북**: 1-1의 마크다운 (코드 없음)

이미지 분류는 이미지 $I$ 하나에 라벨 하나 $c$ 를 붙이는 함수 $f:I\mapsto c$ 예요. 객체 탐지는 이미지 하나에 **개수가 정해지지 않은 집합**을 출력해요.

$$
f(I)=\big\lbrace(\hat{\mathbf b}_k,\ \hat c_k,\ s_k)\big\rbrace_{k=1}^{\hat K},\qquad \hat{\mathbf b}_k\in\mathbb R^4,\ \hat c_k\in\lbrace1,\dots,C\rbrace,\ s_k\in[0,1]
$$

| 하위 문제 | 성격 | 이 노트북에서 |
|---|---|---|
| **무엇이** 있나 ($\hat c_k$) | 분류 | 교차 엔트로피(3), Focal Loss(4), BCE(5) |
| **어디에** 있나 ($\hat{\mathbf b}_k$) | 회귀 | 앵커 변환 $\mathbf t$ 의 Smooth L1 / L1(3 · 4), 네 변까지 거리의 CIoU + L1(5) |
| **몇 개** 있나 ($\hat K$) | 집합 예측 | 많이 예측한 뒤 점수 문턱값 + NMS로 줄이기, 또는 물체마다 예측 하나만 남도록 학습(5) |

**왜 "집합"이 어려울까?** 신경망의 출력은 크기가 고정된 텐서예요. 그래서 탐지 모델은 모두 "**미리 정해 둔 많은 자리(슬롯)** 에서 예측을 내고, 그중 일부만 남기는" 방식을 써요. 자리를 무엇으로 정하느냐가 모델의 성격을 정해요.

| 모델 | 예측의 자리 | 이 데이터에서 자리 수 |
|---|---|---|
| Faster R-CNN | 1단계: 앵커 → 2단계: 제안 영역 | 앵커 123,783개 → 제안 1,000개 |
| RetinaNet | 앵커 | 92,889개 |
| YOLO26 | 특징 지도의 위치(칸) | 9,261개 |

정답도 집합 $\lbrace(\mathbf g_j,c_j)\rbrace_{j=1}^{K}$ 이라서 **어느 예측이 어느 정답을 맡을지(매칭)** 를 먼저 정해야 손실도 평가도 계산할 수 있어요. 학습 때의 매칭(라벨 할당)은 모델마다 달라서 3-3 · 4-2 · 5-2에서, 평가 때의 매칭은 1-5에서 다뤄요. 둘 다 기준은 1-3의 IoU예요.

### 1-2. 박스 표현

> 💻 **노트북**: 1-2의 표와 코드 셀 (`yolo_to_xyxy`)

| 표현 | 내용 | 쓰는 곳 |
|---|---|---|
| `xyxy` | $(x_1,y_1,x_2,y_2)$ 픽셀 | `torchvision` 탐지 모델의 입력 · 출력, 이 노트북의 기본 |
| `xywh` | $(x_1,y_1,w,h)$ 픽셀 | COCO 라벨 (1-5의 pycocotools) |
| `cxcywh` | $(c_x,c_y,w,h)$ 픽셀 | 박스 회귀의 중심 · 크기 표현 (3-2) |
| YOLO | $(c_x/W,\ c_y/H,\ w/W,\ h/H)\in[0,1]^4$ | 이번 데이터셋의 라벨, `ultralytics` 학습 (5-3) |
| `ltrb` | 한 점에서 네 변까지 거리 $(l,t,r,b)$ | 앵커 없는 모델의 박스 회귀 (5-1) |

YOLO → `xyxy` 변환 (정규화된 $c_x,c_y,w,h$ 와 이미지 크기 $W,H$):

$$
x_1=(c_x-\tfrac w2)W,\quad y_1=(c_y-\tfrac h2)H,\quad x_2=(c_x+\tfrac w2)W,\quad y_2=(c_y+\tfrac h2)H
$$

좌표는 **연속 좌표**로 봐요. 픽셀 $(i,j)$ 는 $[j,j+1)\times[i,i+1)$ 를 차지하고, 680×680 이미지 전체는 $(0,0,680,680)$ 박스예요. 그래서 박스 넓이는 $(x_2-x_1)(y_2-y_1)$ 이고 "+1"을 하지 않아요 (옛 PASCAL VOC 코드는 +1을 해서 숫자가 조금 달라요).

#### 코드 읽기

```python
def yolo_to_xyxy(t, W, H):
    # t: (N, 4) = 정규화된 (cx, cy, w, h)  →  (N, 4) 픽셀 (x1, y1, x2, y2)
    cx, cy, w, h = t.unbind(-1)                  # 마지막 축을 따라 텐서 4개로 쪼개요
    return torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], dim=-1)

t = torch.tensor([[0.5, 0.5, 0.1, 0.2], [0.25, 0.75, 0.05, 0.05]])
xyxy = yolo_to_xyxy(t, 680, 680)
print(xyxy)
# torchvision.ops.box_convert 로 확인 (cxcywh 를 픽셀로 바꾼 뒤 xyxy 로)
print(torch.allclose(xyxy, torchvision.ops.box_convert(t * 680, "cxcywh", "xyxy")))
```

`unbind(-1)` 과 `stack(..., dim=-1)` 은 짝이에요. 하나는 마지막 축을 풀어 놓고, 다른 하나는 다시 묶어요. 앞쪽 축이 몇 개든(배치 등) 그대로 작동해요.

#### 결과

```text
tensor([[306.0000, 272.0000, 374.0000, 408.0000],
        [153.0000, 493.0000, 187.0000, 527.0000]])
True
```

첫 박스는 중심 (340, 340), 폭 68, 높이 136이에요. 두 박스 모두 `torchvision` 의 변환 결과와 같아요.

### 1-3. IoU (Intersection over Union)

> 💻 **노트북**: 1-3의 코드 셀 (`box_area`, `box_iou`, 4픽셀 이동 실험)

#### 정의와 계산

$$
\operatorname{IoU}(A,B)=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}=\frac{\lvert A\cap B\rvert}{\lvert A\rvert+\lvert B\rvert-\lvert A\cap B\rvert}\in[0,1]
$$

축에 나란한 두 박스의 교집합도 축에 나란한 박스예요(구간의 곱의 교집합은 교집합의 곱). 그래서 교집합은 좌표별 $\max$ · $\min$ 으로 바로 구해요.

$$
A\cap B=\big[\max(x_1^A,x_1^B),\ \min(x_2^A,x_2^B)\big]\times\big[\max(y_1^A,y_1^B),\ \min(y_2^A,y_2^B)\big]
$$

겹치지 않으면 폭이나 높이가 음수가 되니 $\max(0,\cdot)$ 로 잘라요.

#### 성질

- **척도 불변**: 두 박스를 같은 비율 $k$ 로 키우면 교집합 · 합집합 넓이가 모두 $k^2$ 배라 IoU는 그대로예요. 뒤집어 말하면 **같은 픽셀 오차라도 작은 박스에서 IoU가 훨씬 크게 떨어져요.**
- **거리 함수**: $d_J(A,B)=1-\operatorname{IoU}(A,B)$ (Jaccard 거리)는 삼각부등식까지 만족하는 거리 함수예요. "IoU가 높다 = 가깝다"를 엄밀하게 쓸 수 있어요.
- **기울기 문제**: 두 박스가 전혀 겹치지 않으면 IoU는 0이고, 박스를 조금 움직여도 계속 0이라서 기울기가 없어요. 그래서 IoU를 손실로 쓸 때는 겹치지 않을 때도 값이 바뀌도록 항을 더한 GIoU · DIoU · CIoU를 써요. YOLO26의 박스 손실이 CIoU예요 (5-2).

#### 작은 박스의 민감도

한 변 $L$ 인 정사각형을 대각선 방향으로 $(\delta,\delta)$ 옮기면, 교집합은 한 변 $L-\delta$ 인 정사각형이라

$$
\operatorname{IoU}(\delta)=\frac{(L-\delta)^2}{2L^2-(L-\delta)^2}
$$

이에요. 이 식은 $\delta/L$ 에만 의존해요(척도 불변). IoU가 0.5가 되는 이동량은 $(L-\delta)^2=\tfrac23L^2$, 즉

$$
\delta_{0.5}=\Big(1-\sqrt{2/3}\Big)L\approx0.18\,L
$$

예요. 한 변 17px인 `particle` 은 **대각선으로 3픽셀만 어긋나도** IoU 0.5 기준을 통과하지 못해요. 680px 박스는 120px가 어긋나도 통과해요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
def box_area(b):
    return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])        # (N,) 폭 × 높이

def box_iou(a, b):
    # a: (N, 4), b: (M, 4)  →  (N, M)
    lt = torch.max(a[:, None, :2], b[None, :, :2])          # 교집합 왼쪽 위   (N, M, 2)
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])          # 교집합 오른쪽 아래
    inter = (rb - lt).clamp(min=0).prod(dim=-1)              # 겹치지 않으면 폭이 음수 → 0
    return inter / (box_area(a)[:, None] + box_area(b)[None, :] - inter)

# 무작위 박스 6개 × 5개로 torchvision과 비교 (왼쪽 위 xy를 뽑고, 폭 · 높이 5~45를 더해요)
g = torch.Generator().manual_seed(0)
A = torch.rand(6, 2, generator=g) * 100; A = torch.cat([A, A + 5 + 40 * torch.rand(6, 2, generator=g)], 1)
B = torch.rand(5, 2, generator=g) * 100; B = torch.cat([B, B + 5 + 40 * torch.rand(5, 2, generator=g)], 1)
print("torchvision.ops.box_iou 와의 최대 차이:", (box_iou(A, B) - tv_box_iou(A, B)).abs().max().item())

# 같은 4픽셀 어긋남이 박스 크기에 따라 IoU를 얼마나 바꾸는지
for side in [17, 34, 68, 170, 680]:
    gt = torch.tensor([[0.0, 0.0, side, side]])
    pred = gt + torch.tensor([4.0, 4.0, 4.0, 4.0])           # 오른쪽 아래로 (4, 4) 픽셀 이동
    print(f"한 변 {side:4d}px 박스를 (4, 4) 픽셀 옮기면 IoU = {box_iou(gt, pred).item():.3f}")
```

</details>

```python
lt = torch.max(a[:, None, :2], b[None, :, :2])          # (N, 1, 2) vs (1, M, 2) → (N, M, 2)
```

**브로드캐스팅**이 핵심이에요. `a[:, None, :2]` 는 모양이 `(N, 1, 2)`, `b[None, :, :2]` 는 `(1, M, 2)` 라서 `torch.max` 가 둘을 `(N, M, 2)` 로 늘려 모든 쌍을 한 번에 비교해요. 파이썬 이중 반복문 없이 $N\times M$ 쌍의 IoU를 계산해요. 뒤에서 앵커 12만 개와 정답 박스의 IoU를 셀 때(3-3, 4-2) 이 효율이 중요해요.

#### 결과

```text
torchvision.ops.box_iou 와의 최대 차이: 0.0
한 변   17px 박스를 (4, 4) 픽셀 옮기면 IoU = 0.413
한 변   34px 박스를 (4, 4) 픽셀 옮기면 IoU = 0.637
한 변   68px 박스를 (4, 4) 픽셀 옮기면 IoU = 0.795
한 변  170px 박스를 (4, 4) 픽셀 옮기면 IoU = 0.911
한 변  680px 박스를 (4, 4) 픽셀 옮기면 IoU = 0.977
```

#### 해석

- 같은 4픽셀이 680px 박스에서는 거의 문제가 없지만 17px 박스에서는 IoU를 0.41까지 떨어뜨려요. 식으로 확인하면 $\tfrac{13^2}{2\cdot17^2-13^2}=\tfrac{169}{409}\approx0.413$ 이에요.
- 작은 결함일수록 **엄격한 IoU 기준(예: 0.75)에서 AP가 급격히 떨어져요.** 6-1의 IoU 기준별 AP(그림 16)에서 `particle` 이 바로 그 모양이에요.

> 💡 **핵심**: IoU는 척도 불변이라서, 픽셀 오차를 박스 크기로 나눈 **상대 오차**가 IoU를 정해요. 작은 물체는 몇 픽셀의 오차로도 "못 찾은 것"이 돼요.

**생각해 볼 질문**

1. 한 변 17px 박스를 **가로로만** 4px 옮기면 IoU는 얼마일까요? 대각선 이동(0.413)보다 클까요?

<details><summary>답</summary>

교집합이 $13\times17=221$, 합집합이 $2\cdot289-221=357$ 이라 IoU는 $221/357\approx0.62$ 예요. 같은 이동 거리라도 한 방향으로만 움직이면 교집합이 한 변에서만 줄어서 덜 떨어져요. 대각선 이동은 이동 거리가 $4\sqrt2\approx5.7$px 라는 점도 있어요.

</details>

### 1-4. NMS (Non-Maximum Suppression)

> 💻 **노트북**: 1-4의 코드 셀 (`nms`, `torchvision.ops.nms` 와 비교, 그림 1)

탐지 모델은 한 물체 주변에 비슷한 박스를 여러 개 예측해요. 주변 앵커 · 위치가 모두 "여기 물체가 있다"고 배웠기 때문이에요 (5-2에서 이걸 학습 방식으로 줄이는 방법을 봐요). **NMS** 는 점수가 높은 박스부터 고르면서, 이미 고른 박스와 IoU가 문턱값 $\tau$ 를 넘는 박스를 지워요.

1. 남은 박스 중 점수가 가장 높은 박스 $\mathbf b^\ast$ 를 결과에 넣어요.
2. $\operatorname{IoU}(\mathbf b^\ast,\mathbf b)>\tau$ 인 박스 $\mathbf b$ 를 모두 지워요.
3. 박스가 남아 있으면 1로 돌아가요.

- **복잡도**: 정렬 $O(N\log N)$ 에 IoU 계산이 최악 $O(N^2)$ 이에요. 그래서 모델들은 NMS 전에 점수 문턱값(0.05)과 상위 $k$ 개로 후보를 먼저 줄여요.
- **클래스별 NMS**: 클래스가 다른 박스끼리는 지우지 않아요. `torchvision.ops.batched_nms` 는 박스를 클래스 번호 × (가장 큰 좌표 + 1)만큼 평행이동해서 **클래스가 다르면 절대 겹치지 않게** 만든 뒤 NMS를 한 번만 해요.
- **$\tau$ 의 trade-off**: $\tau$ 가 작으면 붙어 있는 두 물체 중 하나를 지우는 실수가, 크면 같은 물체의 중복이 남는 실수가 늘어요. 탐욕적(greedy) 방법이라 이 실수를 완전히 피할 수는 없어요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
def nms(boxes, scores, iou_thr):
    order = scores.argsort(descending=True)          # 점수 높은 순서의 인덱스
    keep = []
    while order.numel() > 0:
        i = order[0]                                 # 남은 것 중 최고점
        keep.append(i.item())
        if order.numel() == 1:
            break
        iou = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]   # 최고점 박스 vs 나머지
        order = order[1:][iou <= iou_thr]             # 많이 겹치는 박스를 지워요
    return torch.tensor(keep, dtype=torch.long)

# 같은 결과인지 무작위 박스 200개로 확인
g = torch.Generator().manual_seed(1)
xy = torch.rand(200, 2, generator=g) * 300
bx = torch.cat([xy, xy + 20 + 60 * torch.rand(200, 2, generator=g)], 1)
sc = torch.rand(200, generator=g)
print("torchvision.ops.nms 와 같은 결과:", torch.equal(nms(bx, sc, 0.5), tv_nms(bx, sc, 0.5)))

# 그림: 한 물체 주변의 중복 예측 → NMS 후
g = torch.Generator().manual_seed(3)
objs = torch.tensor([[60.0, 60, 160, 140], [200, 90, 260, 200]])            # 물체 2개
cand = torch.cat([o + 12 * torch.randn(8, 4, generator=g) for o in objs])     # 물체마다 흔든 박스 8개
cand_s = torch.cat([torch.rand(8, generator=g) * 0.6 + 0.3 for _ in objs])   # 점수 0.3 ~ 0.9
kept = nms(cand, cand_s, 0.5)
# … 왼쪽: 후보 16개, 오른쪽: NMS 후 남은 박스 (색 = 점수)
```

</details>

```python
order = order[1:][iou <= iou_thr]
```

한 번 반복할 때마다 "최고점 박스를 빼고, 그 박스와 많이 겹치는 박스를 모두 지운" 새 순서를 만들어요. 불리언 마스크로 한 번에 걸러서 안쪽 반복문이 없어요. `torchvision` 의 C++ / CUDA 구현과 결과가 정확히 같아요 (`torch.equal` 이 `True`).

#### 결과

```text
torchvision.ops.nms 와 같은 결과: True
```

![그림 1. NMS 전후](images/detection_wafer/fig01_nms.png)

*그림 1. 물체 2개 주변의 후보 16개(왼쪽)가 NMS(IoU 0.5) 후 몇 개로 줄어요(오른쪽). 색은 점수예요.*

#### 해석

- 각 물체에서 점수가 가장 높은 박스가 남고, 그 박스와 많이 겹치는 박스가 사라져요.
- 후보가 많이 흔들려서 최고점 박스와 IoU가 0.5 이하인 박스는 살아남아요. 한 물체에 박스가 2개 남는 경우가 생기는 이유예요. 이런 중복은 평가 때 FP가 돼요 (1-5).

**생각해 볼 질문**

1. $\tau=1$ 과 $\tau=0$ 이면 NMS는 각각 무엇을 할까요?

<details><summary>답</summary>

IoU는 1을 넘지 않으니 $\tau=1$ 이면 똑같은 박스 말고는 아무것도 지우지 않아요(NMS를 안 한 것과 같음). $\tau=0$ 이면 최고점 박스와 조금이라도 겹치는 박스를 모두 지워서, 서로 겹치지 않는 박스만 남아요. 붙어 있는 결함이 많은 데이터에서는 실제 결함까지 지워요.

</details>

### 1-5. 평가 지표: 정밀도 · 재현율 · AP · mAP

> 💻 **노트북**: 1-5의 코드 셀 3개 (`match_image` · `average_precision` · `evaluate_map`, 손 계산 확인, **(심화)** pycocotools 비교). 60분 진행에서는 손 계산 셀을 건너뛰어요.

#### 매칭 규칙 (COCO 방식)

한 이미지 · 한 클래스 안에서 예측을 **점수가 높은 순서로** 보면서, 아직 짝이 없는 정답 중 IoU가 가장 큰 것과 IoU $\ge t$ 이면 짝지어요(TP). 짝을 못 찾으면 FP예요. 정답 하나는 예측 하나와만 짝지어요. 그래서 같은 물체를 두 번 맞히면 두 번째는 FP예요. 점수가 높은 예측이 먼저 짝을 고르니, **점수를 잘 매기는 것**도 평가에 들어가요.

#### 정밀도 · 재현율 · PR 곡선

점수 문턱값 $s$ 이상인 예측만 남기면

$$
P(s)=\frac{\mathrm{TP}(s)}{\mathrm{TP}(s)+\mathrm{FP}(s)},\qquad R(s)=\frac{\mathrm{TP}(s)}{\#\text{정답}}
$$

예요. 모든 예측을 점수 순으로 늘어놓고 하나씩 포함시키며 $(R,P)$ 를 찍은 것이 **PR 곡선**이에요. 재현율은 예측을 하나 더할 때마다 늘거나 그대로지만(단조 증가), 정밀도는 TP가 오면 오르고 FP가 오면 떨어져서 톱니 모양이에요.

#### AP: 포락선과 101점 평균

톱니 모양 곡선 아래 넓이는 예측 하나에 크게 흔들려요. 그래서 COCO는 정밀도를 오른쪽에서 왼쪽으로 누적 최대값으로 바꾼 **포락선**

$$
\tilde P(r)=\max_{r'\ge r}P(r')
$$

을 만들고, 재현율 101개 지점에서 평균내요.

$$
\mathrm{AP}=\frac1{101}\sum_{r\in\lbrace0,\,0.01,\,\dots,\,1\rbrace}\tilde P(r)
$$

- 포락선은 "재현율을 $r$ **이상** 얻을 수 있는 문턱값 중 가장 좋은 정밀도"예요. 문턱값을 잘 고른다면 얻을 수 있는 성능이라 해석이 자연스러워요.
- 끝내 도달하지 못한 재현율 지점의 정밀도는 0이에요. 그래서 **재현율이 0.5에서 멈추면 AP는 많아야 0.5 근처**예요 (6-2의 YOLO26 `liquid_residual`).
- PASCAL VOC 2007은 11개 지점($0,0.1,\dots,1$)을, VOC 2010 이후는 곡선 전체 넓이를 썼어요. 논문마다 AP 숫자가 조금씩 다른 이유 중 하나예요.

#### mAP

- **mAP@0.5** (= AP50): IoU 기준 $t=0.5$ 에서 AP를 클래스별로 구해 평균.
- **mAP@[.5:.95]** (COCO 기본 지표, 이 노트북에서 그냥 "mAP"): $t\in\lbrace0.50,0.55,\dots,0.95\rbrace$ 10개에서 AP를 구해 다시 평균. 박스를 **얼마나 정확히** 맞히는지까지 봐요. 6-1에서 YOLO26이 mAP@0.5는 가장 높은데 mAP@0.75는 가장 낮은 것이 이 차이예요.

COCO 공식 평가는 물체 크기별(small · medium · large) AP와 이미지당 최대 예측 수(100)도 따로 다루는데, 이 노트북은 크기를 나누지 않고 모델이 이미지당 최대 100개를 내도록 맞췄어요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
def match_image(pred_boxes, pred_scores, gt_boxes, iou_thr):
    # 한 이미지 · 한 클래스: 점수 순으로 탐욕적 매칭. 반환: (점수 내림차순 TP 여부, 정렬된 점수)
    order = pred_scores.argsort(descending=True, stable=True)   # stable: 같은 점수면 원래 순서 유지
    pred_boxes, pred_scores = pred_boxes[order], pred_scores[order]
    tp = torch.zeros(len(pred_boxes), dtype=torch.bool)
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return tp, pred_scores                                  # 정답이 없으면 전부 FP
    iou = box_iou(pred_boxes.double(), gt_boxes.double())       # float64로 경계값 비교를 정확하게
    used = torch.zeros(len(gt_boxes), dtype=torch.bool)         # 이미 짝지어진 정답
    for i in range(len(pred_boxes)):
        cand = iou[i].masked_fill(used, -1.0)                   # 쓴 정답은 후보에서 빼요
        j = int(cand.argmax())
        if cand[j] >= iou_thr:
            tp[i] = True
            used[j] = True
    return tp, pred_scores


def average_precision(tp, scores, n_gt):
    # 여러 이미지의 예측을 모아 COCO 101점 보간 AP를 계산해요
    if n_gt == 0:
        return float("nan")                                     # 정답이 없는 클래스는 평균에서 빼요
    order = scores.argsort(descending=True, stable=True)
    tp = tp[order].double()
    ctp, cfp = tp.cumsum(0), (1 - tp).cumsum(0)                 # 누적 TP · FP
    recall = ctp / n_gt
    precision = ctp / (ctp + cfp)
    precision = precision.flip(0).cummax(0).values.flip(0)      # 포락선: 오른쪽에서 누적 최대
    grid = torch.arange(101, dtype=torch.float64) * 0.01        # 0, 0.01, …, 1
    idx = torch.searchsorted(recall, grid)                      # 재현율이 처음으로 r 이상이 되는 위치
    p = torch.zeros(101, dtype=torch.float64)                   # 도달 못 한 r 은 0
    ok = idx < len(precision)
    p[ok] = precision[idx[ok]]
    return p.mean().item()


IOU_THRS = 0.5 + 0.05 * torch.arange(10, dtype=torch.float64)   # 0.50, 0.55, …, 0.95

def evaluate_map(preds, gts, num_classes, iou_thrs=IOU_THRS):
    # 반환: (IoU 기준 수, 클래스 수) AP 행렬. 정답이 없는 클래스는 NaN
    ap = torch.full((len(iou_thrs), num_classes), float("nan"), dtype=torch.float64)
    for c in range(1, num_classes + 1):
        n_gt = sum(int((g["labels"] == c).sum()) for g in gts)
        for k, thr in enumerate(iou_thrs.tolist()):
            tps, scs = [], []
            for p, g in zip(preds, gts):                        # 이미지마다 매칭 → 모아서 AP
                pm, gm = p["labels"] == c, g["labels"] == c
                tp, sc = match_image(p["boxes"][pm], p["scores"][pm], g["boxes"][gm], thr)
                tps.append(tp); scs.append(sc)
            ap[k, c - 1] = average_precision(torch.cat(tps), torch.cat(scs), n_gt)
    return ap
```

</details>

```python
precision = precision.flip(0).cummax(0).values.flip(0)
idx = torch.searchsorted(recall, grid)
```

- 뒤집고 → 누적 최대 → 다시 뒤집으면 $\tilde P(r_k)=\max_{j\ge k}P(r_j)$ 예요.
- `recall` 은 정렬된 배열이라 `searchsorted` 로 "재현율이 처음으로 $r$ 이상이 되는 예측"의 위치를 이진 탐색해요. `pycocotools` 와 같은 규칙이에요.
- 재현율 계산을 `float64` 로 하는 이유: 정답이 20개면 재현율 0.35는 $7/20$ 인데, `float32` 에서는 $7/20$ 과 격자값 0.35가 마지막 자리에서 달라져 `searchsorted` 결과가 한 칸 어긋날 수 있어요.

`evaluate_map` 은 **(IoU 기준 10개 × 클래스 4개)** 행렬을 돌려줘요. `ap[0]` 이 IoU 0.5의 클래스별 AP, `ap[0].nanmean()` 이 mAP@0.5, `ap.nanmean()` 이 mAP@[.5:.95], `ap[5]` 가 IoU 0.75예요.

#### 손 계산으로 확인하기

정답 3개, 예측 5개(점수 순 TP/FP = T, F, T, F, T)이면 누적 $(R,P)$ 는 $(\tfrac13,1),(\tfrac13,\tfrac12),(\tfrac23,\tfrac23),(\tfrac23,\tfrac12),(1,\tfrac35)$ 예요. 포락선은 $r\le\tfrac13$ 에서 1, $\tfrac13<r\le\tfrac23$ 에서 $\tfrac23$, $\tfrac23<r\le1$ 에서 $\tfrac35$ 라서

$$
\mathrm{AP}=\frac{34\cdot1+33\cdot\tfrac23+34\cdot\tfrac35}{101}=\frac{34+22+20.4}{101}\approx0.7564
$$

예요 ($r=0,\dots,0.33$ 이 34개, $0.34,\dots,0.66$ 이 33개, $0.67,\dots,1$ 이 34개). 노트북 출력도 `AP = 0.7564 (손 계산 0.7564)` 예요.

#### (심화) COCO 공식 구현과 비교

무작위 이미지 30장 · 클래스 4개로 가짜 정답과 예측을 만들고, 우리 `evaluate_map` 과 `pycocotools.COCOeval` 의 결과를 비교해요.

```text
mAP@[.5:.95]  ours 0.122276   pycocotools 0.122276
mAP@0.5       ours 0.318761   pycocotools 0.318761
```

소수점 여섯째 자리까지 같아요. PART 6의 모든 숫자는 이 `evaluate_map` 으로 계산해요. YOLO26도 `ultralytics` 의 자체 평가 대신 이 함수로 평가해서, 세 모델이 **같은 자로** 재어져요.

> ⚠️ **주의**: `ultralytics` 가 학습 중에 출력하는 mAP(5-4, 그림 15의 YOLO26 곡선)는 점수 0.001 이상 · NMS IoU 0.7 · 이미지당 최대 300개 같은 다른 설정으로 계산해서 우리 값과 조금 달라요. 모델끼리 비교할 때는 반드시 같은 평가 코드의 값을 쓰세요.

**생각해 볼 질문**

1. 모델이 같은 물체에 점수 0.9 · 0.8인 박스 두 개를 냈어요(둘 다 IoU 0.8). AP에는 어떤 영향이 있을까요? NMS가 이 둘을 지우지 못하는 경우는 언제일까요?

<details><summary>답</summary>

0.9 박스가 TP, 0.8 박스는 이미 짝지어진 정답이라 FP예요. 재현율은 그대로인데 정밀도가 떨어져서 AP가 줄어요. 두 박스끼리의 IoU가 NMS 문턱값(0.5)보다 작으면 NMS가 지우지 못해요. 예를 들어 하나는 결함 위쪽 절반, 하나는 아래쪽 절반을 덮는 세로로 긴 `stain` 이 그래요.

</details>

2. 점수를 모두 2배로 바꾸거나 제곱해도 AP는 그대로일까요?

<details><summary>답</summary>

그대로예요. AP는 점수의 **순서**만 써요(정렬 → 누적). 순서를 바꾸지 않는 단조 증가 변환은 AP를 바꾸지 않아요. 그래서 점수 척도가 다른 모델(4-5에서 보듯 RetinaNet은 점수가 낮게 나와요)도 AP로는 공정하게 비교할 수 있어요. 반대로 "점수 0.5 이상"처럼 **문턱값 하나**로 비교하면 척도 차이가 결과를 바꿔요 (6-3).

</details>

---

## PART 2. 웨이퍼 표면 결함 데이터 (90분: 8분 · 60분: 5분)

> ⏱ **강의 팁**: 2-2 · 2-3의 그림이 PART 3 ~ 6 해석의 바탕이에요. "10px대 점부터 이미지 전체를 덮는 결함까지"라는 크기 범위를 꼭 짚고 넘어가세요.

### 2-1. 데이터셋 소개

> 💻 **노트북**: 2-1의 표와 코드 셀 (`CLASSES`, `load_dataset`, 클래스별 개수)

반도체 공정에서는 웨이퍼를 잘라 만든 **다이(die)** 하나하나의 표면을 카메라로 검사해요. 이 데이터셋은 다이 한 개를 찍은 680×680 RGB(BMP) 이미지 500장이에요. 라벨 파일(`labels/image_k.txt`)의 한 줄이 박스 하나이고, 형식은 YOLO `클래스 cx cy w h` (정규화 좌표, 1-2)예요.

| 라벨 번호 | 이름 | 모양 | 박스 수 | 이미지 수 |
|---|---|---|---|---|
| 0 | 정상(defect-free) | 이미지 **전체**를 덮는 박스 하나 | 5 | 5 |
| 1 | `particle` (입자) | 작은 점, 한 변 약 17픽셀 | 184 | 143 |
| 2 | `scratch` (긁힘) | 길고 가는 직선 | 38 | 33 |
| 3 | `stain` (얼룩) | 어두운 자국 (세로로 길쭉한 것이 많음) | 871 | 411 |
| 4 | `liquid_residual` (액체 잔류물) | 다이 대부분을 덮는 흐릿한 무늬 | 84 | 84 |

> ⚠️ **주의**: 데이터셋에는 **클래스 이름 파일이 없어요**. 데이터셋 페이지에 적힌 순서(정상, particle, scratch, stain, liquid residual)와 2-2 그림의 모양이 맞아서 이 대응을 썼어요. 학생들에게도 "추정한 대응"이라고 알려 주세요.

**정상(0번)을 어떻게 다룰까?** 정상 다이의 "이미지 전체 박스"는 찾을 물체가 아니라 "결함 없음"이라는 이미지 단위 정보예요. 이걸 클래스로 두면 모델이 "정상"이라는 이미지 전체 박스를 그리도록 배워요. 그래서 0번 박스는 지우고, 그 이미지는 **박스가 없는 이미지(negative)** 로 써요. 박스가 없는 이미지는 모든 앵커 · 위치가 배경이라서 오탐을 줄이는 데 도움이 돼요.

`torchvision` 탐지 모델은 라벨 0을 배경으로 쓰니 1 ~ 4번은 번호를 그대로 써요. `ultralytics` 는 배경 클래스를 따로 두지 않고 0부터 세서, 5-3에서 0 ~ 3으로 당겨요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
CLASSES = ["particle", "scratch", "stain", "liquid_residual"]       # 모델 라벨 1..4 (0 = 배경)
NUM_CLASSES = len(CLASSES)
COLORS = {1: "#e41a1c", 2: "#4daf4a", 3: "#377eb8", 4: "#ff7f00"}   # 그림에서 클래스별 박스 색

def load_dataset(root):
    items = []
    # image_k.txt 를 k 숫자 순서로 정렬 (문자열 정렬이면 image_10 이 image_2 앞에 와요)
    for lp in sorted((root / "labels").glob("*.txt"), key=lambda p: int(p.stem.split("_")[-1])):
        img = torch.from_numpy(np.array(Image.open(root / "images" / f"{lp.stem}.bmp").convert("RGB")))
        img = img.permute(2, 0, 1).contiguous()                       # (H, W, 3) → uint8 (3, H, W)
        H, W = img.shape[1:]
        rows = [list(map(float, l.split())) for l in lp.read_text().splitlines() if l.strip()]
        t = torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)    # 줄이 없어도 (0, 5) 모양
        keep = t[:, 0] > 0                                            # 0번(정상, 전체 박스) → 박스 없음
        boxes = yolo_to_xyxy(t[keep, 1:], W, H)
        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, W)                   # 반올림 오차로 이미지를 벗어난 좌표 자르기
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, H)
        items.append({"name": lp.stem, "image": img, "boxes": boxes, "labels": t[keep, 0].long()})
    return items

t0 = time.time()
items = load_dataset(DATA_DIR)
print(f"{len(items)}장을 {time.time() - t0:.1f}초에 메모리로 읽었어요. 이미지 크기 {tuple(items[0]['image'].shape)}, "
      f"메모리 {sum(it['image'].numel() for it in items) / 1e6:.0f}MB")

n_box = Counter(int(l) for it in items for l in it["labels"])                 # 클래스별 박스 수
n_img = Counter(int(c) for it in items for c in set(it["labels"].tolist()))   # 클래스별 '그 클래스가 있는 이미지' 수
per_img = Counter(len(it["labels"]) for it in items)                          # 이미지당 박스 수의 분포
# … 표 출력
```

</details>

- 이미지 500장을 **`uint8` 로 메모리에 모두 올려요** (694MB). `float32` 로 올리면 4배인 약 2.8GB가 돼요. 모델에 넣기 직전에 `float() / 255` 로 바꿔요 (2-5).
- `reshape(-1, 5)` 는 라벨 파일이 비어 있어도 `(0, 5)` 모양을 보장해서, 뒤의 인덱싱이 오류 없이 "박스 0개"로 처리돼요.

#### 결과

```text
500장을 1.0초에 메모리로 읽었어요. 이미지 크기 (3, 680, 680), 메모리 694MB
클래스            박스   이미지
1 particle          184     143
2 scratch            38      33
3 stain             871     411
4 liquid_residual    84      84
이미지당 박스 수: {0: 5, 1: 137, 2: 139, 3: 145, 4: 58, 5: 8, 6: 3, 7: 3, 8: 2}
```

#### 해석

- 결함 박스는 모두 1,177개이고, 그중 74%가 `stain` 이에요. `scratch` 는 38개뿐이라 학습이 가장 어려운 클래스예요.
- 박스가 0개인 이미지가 5장(정상 이미지)이에요. 대부분의 이미지에 박스가 1 ~ 3개 있어요.

### 2-2. 클래스별 예시

> 💻 **노트북**: 2-2의 코드 셀 (`draw`, `boxplot`, `first_with`, 그림 2)

`draw(ax, img, boxes, labels, scores)` 는 이미지와 박스를 그리는 함수로, 뒤에서 계속 써요. `first_with(c)` 는 클래스 `c` **만** 있는 첫 이미지를 찾고, 없으면 `c` 가 들어 있는 첫 이미지를 찾아요.

![그림 2. 클래스별 예시](images/detection_wafer/fig02_class_examples.png)

*그림 2. 정상 · 클래스별 · 여러 클래스가 섞인 예시. 박스 색: 빨강 particle, 초록 scratch, 파랑 stain, 주황 liquid_residual.*

- `particle` 은 밝거나 어두운 작은 점, `stain` 은 어두운 자국, `scratch` 는 희미한 대각선, `liquid_residual` 은 다이 전체에 퍼진 무늬예요. `scratch` 와 `liquid_residual` 은 눈으로도 잘 안 보여요.
- `liquid_residual` 박스는 이미지 테두리까지 덮어요. "어디에"보다 "있는가"가 중요한 클래스예요.

### 2-3. 박스 크기 분포

> 💻 **노트북**: 2-3의 코드 셀 (폭 · 높이 산점도와 $\sqrt{wh}$ 상자그림, 그림 3)

박스의 "대표 크기"로 **넓이의 제곱근** $\sqrt{wh}$ 를 써요. 정사각형이면 한 변이고, 가늘고 긴 박스도 같은 넓이의 정사각형으로 바꿔 비교할 수 있어요. COCO도 넓이로 small($<32^2$) · medium · large($>96^2$)를 나눠요.

![그림 3. 박스 크기 분포](images/detection_wafer/fig03_box_sizes.png)

*그림 3. 왼쪽: 폭 · 높이 (로그-로그). 오른쪽: 클래스별 $\sqrt{wh}$. 점선은 Faster R-CNN · RetinaNet의 가장 작은 앵커 크기(32px)예요.*

```text
particle         √(wh) 중앙값   16.1px   (10%:  11.4, 90%:   22.3)
scratch          √(wh) 중앙값  139.4px   (10%:  67.2, 90%:  305.7)
stain            √(wh) 중앙값   30.8px   (10%:  16.9, 90%:  108.4)
liquid_residual  √(wh) 중앙값  680.0px   (10%: 257.1, 90%:  680.0)
```

#### 해석

- `particle` 은 한 변이 대부분 **11 ~ 22px** 로 가장 작은 앵커(32px)보다 작아요. 1-3에서 계산했듯 17px 박스는 대각선으로 3px만 어긋나도 IoU 0.5 아래로 떨어져요. 높은 IoU 기준에서 점수를 얻기 가장 어려운 클래스예요.
- `stain` 은 크기 범위가 가장 넓고(10 ~ 90%: 17 ~ 108px) **가늘고 긴 박스**가 많아요 (긴 변 ÷ 짧은 변의 중앙값 2.2, 상위 10%는 7 이상). 가로세로비 0.5 · 1 · 2짜리 앵커로는 잘 덮이지 않아요 (5-2의 그림 13).
- `scratch` 는 크지만(중앙값 139px) 전체에 38개뿐이에요.
- `liquid_residual` 박스의 **68%가 이미지 전체(680×680)** 를 덮어요. 위치를 찾는 문제라기보다 "이 다이에 잔류물이 있는가"를 맞히는 이미지 분류에 가까워요.

> 💡 **핵심**: 한 데이터셋 안에 **크기가 60배 가까이 차이 나는** 결함(`particle` 하위 10% 11px, `liquid_residual` 680px)이 섞여 있어요. 그래서 여러 해상도의 특징을 함께 쓰는 FPN · PAN 구조(PART 3 ~ 5)가 필요하고, "가장 작은 앵커보다 작은 결함", "가장 큰 앵커보다 큰 결함"이 모델마다 다른 약점으로 나타나요 (6-1).

### 2-4. 학습 · 검증 · 테스트 분할

> 💻 **노트북**: 2-4의 코드 셀 (`stratified_split`)

이미지 500장을 **70% / 15% / 15%** 로 나눠요.

- **학습(train)**: 가중치 학습
- **검증(val)**: 학습 중 성능 확인, 설정 고르기(YOLO26의 증강 · 헤드, 6-3의 점수 문턱값)
- **테스트(test)**: 마지막 비교(PART 6)에만 한 번 사용

**왜 층화가 필요할까?** `scratch` 는 33장에만 있어요. 무작위로 나누면 테스트에 들어가는 `scratch` 이미지 수가 초기하분포를 따라요. 기댓값은 $33\times77/500\approx5$ 장이지만, 2장 이하로 들어갈 확률도 약 9%예요. 그러면 `scratch` 의 AP가 정답 몇 개에 좌우돼요.

**반복 층화(iterative stratification)** 는 다중 라벨(이미지 한 장에 클래스가 여러 개)에서도 각 클래스의 비율을 맞추는 탐욕적 방법이에요.

1. 클래스마다 "그 클래스가 있는 이미지 수" $n_c$ 를 세요.
2. 이미지를 **가장 드문 클래스의 $n_c$ 가 작은 순서**로 정렬해요 (같으면 무작위 순서).
3. 이미지를 하나씩, 그 이미지의 가장 드문 클래스가 **아직 가장 많이 필요한 분할**에 넣어요. 필요량은 분할 비율 × $n_c$ 에서 이미 넣은 수를 뺀 값이에요. 박스가 없는 이미지는 이미지 수가 가장 부족한 분할에 넣어요.

드문 클래스를 먼저 배정하니까, 흔한 클래스(`stain`)는 나중에 남은 자리를 채우며 자연스럽게 비율이 맞아요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
def stratified_split(items, fracs=(0.70, 0.15, 0.15), seed=SEED):
    cls_sets = [set(it["labels"].tolist()) for it in items]          # 이미지마다 들어 있는 클래스 집합
    freq = Counter(c for s in cls_sets for c in s)                   # n_c: 클래스가 있는 이미지 수
    order = torch.randperm(len(items), generator=torch.Generator().manual_seed(seed)).tolist()
    order.sort(key=lambda i: min((freq[c] for c in cls_sets[i]), default=10**9))     # 드문 클래스를 가진 이미지부터 (안정 정렬)
    need_img = [f * len(items) for f in fracs]                                       # 분할별로 아직 필요한 이미지 수
    need_cls = [{c: f * freq[c] for c in freq} for f in fracs]                       # 분할별로 아직 필요한 클래스별 이미지 수
    split = [None] * len(items)
    for i in order:
        if cls_sets[i]:
            rare = min(cls_sets[i], key=lambda c: freq[c])                           # 이 이미지의 가장 드문 클래스
            k = max(range(len(fracs)), key=lambda s: (need_cls[s][rare], need_img[s]))   # 그 클래스가 가장 부족한 분할
        else:
            k = max(range(len(fracs)), key=lambda s: need_img[s])                    # 박스 없는 이미지
        split[i] = k
        need_img[k] -= 1
        for c in cls_sets[i]:
            need_cls[k][c] -= 1
    return [[i for i in range(len(items)) if split[i] == k] for k in range(len(fracs))]

train_idx, val_idx, test_idx = stratified_split(items)
```

</details>

- `order.sort(...)` 는 파이썬의 **안정 정렬**이라, 같은 키끼리는 앞의 `randperm` 순서를 유지해요. 그래서 시드를 바꾸면 분할이 바뀌지만, 같은 시드면 항상 같은 분할이에요. 세 모델이 정확히 같은 분할을 쓰는 근거예요.
- `max(..., key=lambda s: (need_cls[s][rare], need_img[s]))` 는 튜플 비교라서, 클래스 필요량이 같으면 이미지 필요량이 큰 분할을 골라요.

#### 결과

```text
분할    이미지 |        particle         scratch           stain liquid_residual   (박스 수)
train     346 |             126              24             598              59
val        77 |              30               5             134              13
test       77 |              28               9             139              12
```

#### 해석

- 이미지 수가 346 / 77 / 77로 70 / 15 / 15%에 가까워요.
- 박스 수는 분할마다 이미지 비율과 비슷하게 나뉘었어요. 다만 층화는 "이미지 수"를 맞추는 거라 박스 수는 조금 달라요. `scratch` 는 테스트에 9개, 검증에 5개뿐이라 이 클래스의 AP는 정답 한두 개에 크게 흔들려요 (6-2).

> ⚠️ **주의**: 검증 세트도 77장이라 작아요. 5-5에서 두 헤드를 고르고 6-3에서 문턱값을 고를 때, 검증 mAP 0.02 차이는 우연일 수 있어요. 테스트는 마지막에 **한 번만** 써서 이런 선택이 테스트 성능을 부풀리지 않게 해요.

### 2-5. 데이터 증강과 `DataLoader`

> 💻 **노트북**: 2-5의 코드 셀 (`augment`, `WaferDetection`, `collate`, 그림 4). Faster R-CNN · RetinaNet 학습에 써요 (YOLO26은 `ultralytics` 의 증강, 5-4)

#### 정사각형의 대칭: 이면체군 $D_4$

다이는 정사각형이고 결함의 방향에는 특별한 의미가 없다고 가정해요. 그러면 정사각형의 대칭 8가지(**이면체군 $D_4$**: 회전 4가지 × 뒤집기 2가지)를 이미지와 박스에 함께 적용해도 라벨이 그대로 성립해요. 회전이 90° 단위라 축에 나란한 박스가 축에 나란한 박스로 정확히 옮겨져요.

$D_4$ 는 다음 세 변환으로 만들 수 있어요 (한 변 $S$, 좌표는 $[0,S]$).

| 변환 | 이미지 | 박스 $(x_1,y_1,x_2,y_2)$ 가 바뀌는 방식 |
|---|---|---|
| 좌우 뒤집기 $H$ | $x\mapsto S-x$ | $(S-x_2,\ y_1,\ S-x_1,\ y_2)$ |
| 상하 뒤집기 $V$ | $y\mapsto S-y$ | $(x_1,\ S-y_2,\ x_2,\ S-y_1)$ |
| 전치 $T$ | $(x,y)\mapsto(y,x)$ | $(y_1,\ x_1,\ y_2,\ x_2)$ |

뒤집으면 $x_1$ 과 $x_2$ 의 역할이 바뀌어서 $(S-x_2, \dots, S-x_1, \dots)$ 처럼 **순서를 바꿔야** 해요. 순서를 안 바꾸면 폭이 음수인 박스가 생겨요.

**세 동전을 독립으로 던지면 8가지가 고르게 나와요.** $H$ 와 $V$ 는 서로 바꿔도 같고($HV=VH$ = 180° 회전), $\lbrace I,H,V,HV\rbrace$ 는 크기 4인 부분군이에요. $T$ 는 이 부분군에 없으니(대각선을 고정하는 변환), 잉여류 $T\lbrace I,H,V,HV\rbrace$ 는 나머지 4개 원소예요. 그래서 $(a,b,c)\in\lbrace0,1\rbrace^3\mapsto T^cV^bH^a$ 는 8개 원소로 가는 **전단사**이고, 각 동전이 확률 1/2로 독립이면 8가지 대칭이 각각 확률 1/8로 나와요. 예를 들어 90° 회전은 $T\circ H$ (좌우로 뒤집은 뒤 전치) 같은 조합으로 나와요.

조명 차이에 대비해 대비($\times[0.8,1.2]$)와 밝기($+[-0.05,0.05]$)도 조금 바꿔요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
def augment(img, boxes, g):
    # img: float (3, S, S) in [0, 1], boxes: (N, 4) xyxy, g: 이 데이터셋 전용 난수 생성기
    S = img.shape[-1]
    if torch.rand(1, generator=g) < 0.5:                  # 좌우 뒤집기 (마지막 축 = x)
        img = img.flip(-1)
        boxes = torch.stack([S - boxes[:, 2], boxes[:, 1], S - boxes[:, 0], boxes[:, 3]], 1)
    if torch.rand(1, generator=g) < 0.5:                  # 상하 뒤집기 (뒤에서 두 번째 축 = y)
        img = img.flip(-2)
        boxes = torch.stack([boxes[:, 0], S - boxes[:, 3], boxes[:, 2], S - boxes[:, 1]], 1)
    if torch.rand(1, generator=g) < 0.5:                  # 전치 (x, y) → (y, x)
        img = img.transpose(-1, -2)
        boxes = boxes[:, [1, 0, 3, 2]]
    contrast = 0.8 + 0.4 * torch.rand(1, generator=g).item()
    bright = 0.1 * (torch.rand(1, generator=g).item() - 0.5)
    return (img * contrast + bright).clamp(0, 1), boxes


class WaferDetection(Dataset):
    def __init__(self, items, idx, train=False, seed=SEED):
        self.items, self.idx, self.train = items, idx, train
        self.g = torch.Generator().manual_seed(seed)       # 증강 전용 난수: 전역 시드와 분리

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        it = self.items[self.idx[k]]
        img, boxes = it["image"].float() / 255, it["boxes"].clone()   # 원본을 바꾸지 않도록 clone
        if self.train:
            img, boxes = augment(img, boxes, self.g)
        return img, {"boxes": boxes, "labels": it["labels"].clone()}  # torchvision 탐지 모델의 타깃 형식


def collate(batch):
    return tuple(zip(*batch))          # ([img, img, ...], [target, target, ...])
```

</details>

```python
def collate(batch):
    return tuple(zip(*batch))
```

기본 `collate_fn` 은 배치의 텐서를 `torch.stack` 으로 쌓아요. 그런데 이미지마다 박스 수가 달라서 타깃을 쌓을 수 없어요. 그래서 `[(img, target), …]` 를 `([img, …], [target, …])` 로 **리스트 그대로** 묶어요. `torchvision` 탐지 모델은 이미지 리스트와 타깃 딕셔너리 리스트를 받도록 만들어져 있어요 (이미지 크기가 달라도 돼요).

#### 결과

![그림 4. D4 대칭 증강](images/detection_wafer/fig04_augment.png)

*그림 4. 같은 이미지에 증강을 8번 적용한 결과. 박스가 이미지와 함께 움직여요.*

#### 해석

다이 모서리의 둥근 표시가 위치를 바꾸는 걸 보면 어떤 대칭이 적용됐는지 알 수 있어요. 박스가 결함을 정확히 따라가요. 증강 코드의 박스 변환이 틀리면 이 그림에서 바로 드러나니, 새 증강을 만들 때는 **항상 그림으로 먼저 확인**하세요.

**생각해 볼 질문**

1. 45° 회전은 왜 쓰지 않을까요?

<details><summary>답</summary>

축에 나란한 박스를 45° 돌리면 마름모가 되고, 이를 다시 축에 나란한 박스로 감싸면 박스가 실제 결함보다 훨씬 커져요(가늘고 긴 `stain` 이면 넓이가 몇 배). 라벨이 부정확해지고, 정답보다 큰 박스를 그리도록 배우게 돼요. 90° 단위 회전과 뒤집기만 박스를 정확히 옮겨요.

</details>

2. 2-1에서 `stain` 은 "세로로 길쭉한 것이 많다"고 했어요. 전치를 쓰면 가로로 긴 stain이 많이 생겨요. 괜찮을까요?

<details><summary>답</summary>

증강은 "이 변환을 해도 답이 같다"는 **가정**을 모델에 넣는 거예요. 방향이 공정 정보(예: 세로 방향 흐름 자국)를 담고 있다면, 실제로는 없는 가로 stain을 보여 주는 셈이라 손해일 수 있어요. 반대로 데이터가 적을 때는 다양한 모양을 보여 주는 이득이 커요. 어느 쪽인지는 전치를 끈 학습과 비교해 보면(검증 세트로) 알 수 있어요. YOLO26은 전치 없이 좌우 · 상하 뒤집기만 써요 (5-4).

</details>

---

## PART 3. 2-stage 모델: Faster R-CNN (90분: 17분 · 60분: 11분)

> ⏱ **강의 팁**: 3-5의 학습 셀(체크포인트가 없으면 약 7분)을 먼저 실행해 두고, 도는 동안 3-0 ~ 3-4를 설명하면 시간이 맞아요. 체크포인트가 있으면 학습 셀은 몇 초 만에 끝나요.

### 3-0. 세 모델 한눈에 보기

> 💻 **노트북**: 3-0의 마크다운 (그림 5, 코드 없음)

![그림 5. 세 모델의 구조 비교](images/detection_wafer/fig05_overview.png)

*그림 5. 세 모델 모두 Backbone → Neck → Head → 후처리의 틀을 따라요. 입력 · 출력 그림은 테스트 이미지 `image_0` 과 각 모델이 점수 0.5 이상으로 낸 실제 예측이에요.*

| 부분 | 하는 일 | Faster R-CNN · RetinaNet | YOLO26 |
|---|---|---|---|
| Backbone | 이미지를 점점 작고 깊은 특징 지도로 바꿔요 | ResNet-50 (ImageNet → COCO 사전학습) | CSP 계열 CNN (COCO 사전학습) |
| Neck | 해상도가 다른 특징 지도를 섞어 층마다 "작은 물체용 · 큰 물체용" 특징을 만들어요 | FPN | PAN |
| Head | 위치마다 클래스 점수와 박스를 예측해요 | 3-1, 4-1 | 5-1 |
| 후처리 | 점수 문턱값 · NMS로 중복 정리 | NMS 0.5 | NMS 0.5 또는 NMS 없이 |

세 모델의 차이는 대부분 **Head가 예측을 만드는 단위**(앵커 → 제안 영역, 앵커, 위치)와 **학습 때 어떤 예측을 정답과 짝지을지**(라벨 할당)에 있어요. 이 노트의 PART 3 ~ 5는 이 두 가지를 중심으로 읽으면 돼요.

#### FPN (Feature Pyramid Network)

CNN의 깊은 층(C5)은 의미 정보가 풍부하지만 해상도가 낮고(보폭 32), 얕은 층(C2)은 해상도가 높지만(보폭 4) 의미 정보가 약해요. 작은 `particle` 을 찾으려면 해상도가 높으면서 "이게 결함이다"를 알아볼 만큼 의미가 있는 특징이 필요해요. FPN은 이 둘을 섞어요.

1. **옆 연결(lateral)**: 각 층 $C_k$ 에 1×1 합성곱을 해서 채널을 256으로 맞춰요.
2. **위 → 아래(top-down)**: 위층의 결과를 최근접 보간으로 2배 키워 아래층의 옆 연결 결과에 더해요. $P_5$ 의 의미 정보가 $P_2$ 까지 내려가요.
3. 더한 결과에 3×3 합성곱을 한 번 더 해서 업샘플링의 격자 무늬를 다듬어요.

그 결과 $P_2$ ~ $P_5$ 는 모두 256채널이고, 해상도만 달라요(보폭 4 ~ 32). Faster R-CNN은 $P_5$ 를 최대 풀링한 $P_6$(보폭 64)을, RetinaNet은 3×3 합성곱(보폭 2)으로 만든 $P_6$ · $P_7$(보폭 64 · 128)을 더 써요. PART 5의 PAN은 여기에 아래 → 위 경로를 하나 더 붙여요.

### 3-1. 구조

> 💻 **노트북**: 3-1의 그림 6과 구성 요소 표 (코드 없음)

**2-stage** 모델은 "물체가 있을 만한 곳 찾기"와 "그곳이 무엇인지 정밀하게 판단하기"를 두 단계로 나눠요.

![그림 6. Faster R-CNN 구조](images/detection_wafer/fig06_faster_rcnn.png)

*그림 6. Faster R-CNN 구조. 위 띠가 1단계(RPN), 아래 띠가 2단계예요. 제안 영역 그림은 학습한 모델의 실제 상위 60개 제안이에요.*

| 구성 요소 | 하는 일 | `torchvision` 에서 |
|---|---|---|
| Backbone + FPN | 보폭 4 ~ 64의 특징 지도 5개 (680 입력이 704로 패딩되어 176² ~ 11²) | `model.backbone` |
| RPN | 모든 앵커에 대해 **물체/배경 2분류**와 박스 보정을 예측하고, 점수가 높은 제안 영역을 골라요 | `model.rpn` |
| RoIAlign | 크기가 제각각인 제안 영역에서 **같은 크기(7×7)** 의 특징을 쌍선형 보간으로 뽑아요 | `model.roi_heads.box_roi_pool` |
| Box head + predictor | 제안마다 FC 2개(1024) → $C+1$ 클래스 소프트맥스 + 클래스별 박스 보정 | `model.roi_heads.box_head`, `.box_predictor` |

#### 1단계: RPN (Region Proposal Network)

- **헤드**: 모든 FPN 층에 **같은** 작은 망(3×3 합성곱 256채널 → ReLU → 1×1 합성곱 두 개)을 적용해요. 위치마다 앵커 3개 각각의 물체 점수(로짓 3개)와 박스 보정(3 × 4 = 12개)을 내요.
- **제안 고르기 (추론)**: 모든 앵커에 박스 보정을 적용한 뒤 → 층마다 물체 점수 상위 1,000개를 고르고 → 이미지 밖으로 나간 부분을 자르고 → 층별로 NMS(IoU 0.7) → 전체에서 상위 1,000개를 남겨요. 학습할 때는 두 숫자 모두 2,000개예요.
- RPN은 **클래스를 몰라요.** "결함다움(objectness)"만 보고 놓치지 않는 후보 목록을 만드는 게 목적이에요. 그래서 NMS 문턱값도 0.7로 느슨해요.

#### 2단계: RoIAlign과 박스 헤드

**RoIAlign.** 제안 영역의 크기는 제각각인데 FC 층은 고정 크기 입력이 필요해요. 제안 영역을 7×7 칸으로 나누고, 칸마다 2×2개 점에서 특징 지도를 **쌍선형 보간**으로 읽어 평균내요. 예전 RoIPool은 좌표를 특징 지도 격자에 맞춰 반올림해서 보폭의 절반까지 위치가 어긋났어요. 보폭 4인 $P_2$ 에서도 2px인데, 1-3에서 봤듯 17px 결함에는 큰 오차예요. RoIAlign은 반올림하지 않아요.

**어느 FPN 층에서 잘라 올까?** 큰 제안은 해상도가 낮은 층에서, 작은 제안은 높은 층에서 읽어요. FPN 논문의 규칙은

$$
k=\Big\lfloor 4+\log_2\frac{\sqrt{wh}}{224}\Big\rfloor,\qquad k\in\lbrace2,3,4,5\rbrace\ \text{로 자르기}
$$

예요 (224는 ImageNet 이미지 크기, 그 크기의 박스를 $P_4$ 에 배정). 17px `particle` 은 $\lfloor4-3.72\rfloor=0\to2$ 라서 $P_2$, 680px `liquid_residual` 은 $\lfloor4+1.60\rfloor=5$ 라서 $P_5$ 에서 읽어요.

**박스 헤드.** 7×7×256 = 12,544차원 특징 → FC 1024 → FC 1024 → (클래스 5개 소프트맥스, 클래스별 박스 보정 4 × 5개). 박스 보정은 예측한 클래스의 것만 써요.

**추론 후처리**: 클래스별로 점수 0.05 이상인 박스만 남기고 → 클래스별 NMS(IoU 0.5) → 점수 상위 100개.

> 💡 **핵심**: 1단계가 후보를 12만 개(앵커)에서 1,000개(제안)로 줄여 주기 때문에, 2단계 분류기는 **배경이 압도적으로 많은 문제**를 직접 풀지 않아요. 학습할 때도 RPN은 앵커 256개(양성 최대 50%), 2단계는 제안 512개(양성 최대 25%)를 **표본추출**해서 양성 : 음성 비율을 맞춰요. 이것이 4-2 · 4-3의 Focal Loss와 대비되는 "2-stage의 불균형 처리법"이에요.

### 3-2. 앵커와 박스 회귀

> 💻 **노트북**: 3-2의 코드 셀 (`encode`, `build_model`, 층별 앵커 수, `BoxCoder` 와 비교)

#### 앵커

**앵커**는 특징 지도의 각 위치에 미리 깔아 둔 기준 박스예요. Faster R-CNN(FPN)은 층마다 크기 하나(P2: 32, P3: 64, P4: 128, P5: 256, P6: 512픽셀) × 가로세로비 3개를 써요. 크기 $S$, 비율 $r=h/w$ 인 앵커는 넓이 $S^2$ 를 유지하도록

$$
w=S/\sqrt r,\qquad h=S\sqrt r\qquad (r\in\lbrace0.5,\ 1,\ 2\rbrace)
$$

이고, 앵커 중심은 칸의 왼쪽 위 꼭짓점(보폭 × 칸 번호)이에요. 꼭짓점 좌표는 정수로 반올림해서, 예를 들어 32px · 비율 0.5 앵커는 46×22(넓이 1,012)예요. 5-2의 그림 13에서 이 반올림 때문에 생기는 일을 볼 거예요.

#### 박스 변환 $\mathbf t$

모델은 박스 좌표를 직접 예측하지 않고, 앵커 $\mathbf a=(a_x,a_y,a_w,a_h)$ (중심 · 크기)에서 정답 $\mathbf g$ 로 가는 **변환**을 예측해요.

$$
t_x=w_x\frac{g_x-a_x}{a_w},\quad t_y=w_y\frac{g_y-a_y}{a_h},\quad t_w=w_w\log\frac{g_w}{a_w},\quad t_h=w_h\log\frac{g_h}{a_h}
$$

- **위치는 앵커 크기로 나눠요.** 큰 앵커의 10px 이동과 작은 앵커의 10px 이동은 의미가 달라요. 나누면 "앵커 크기의 몇 배만큼 옮길지"가 돼서 모든 층에서 타깃의 범위가 비슷해져요 (척도 불변, 1-3과 같은 생각).
- **크기는 로그를 써요.** 크기는 양수여야 하고, 2배와 1/2배가 같은 정도의 변화여야 자연스러워요. $\log$ 를 쓰면 곱셈 관계 $g_w=a_w e^{t_w}$ 가 덧셈이 되고, $t_w\in\mathbb R$ 아무 값이나 양수 크기가 돼요. $\log2$ 와 $\log\tfrac12$ 는 크기가 같고 부호만 달라요.
- **가중치** $(w_x,w_y,w_w,w_h)$ 는 타깃의 크기를 맞추는 상수예요. RPN은 $(1,1,1,1)$, 2단계는 $(10,10,5,5)$ 예요. 2단계의 제안 영역은 이미 정답에 가까워서 $t$ 가 작은데, 10배 · 5배 키워서 손실과 기울기가 너무 작아지지 않게 해요.
- **역변환(decode)**: $\hat g_x=a_x+a_w\,t_x/w_x$, $\hat g_w=a_w\exp(t_w/w_w)$ 등. $\exp$ 가 폭주하지 않도록 $t_w/w_w$ 를 $\log(1000/16)\approx4.1$ 이하로 잘라요.

#### 마지막 층만 바꾸기 (`build_model`)

COCO 사전학습 모델은 클래스가 91개(배경 포함)라서, **클래스 수에 묶인 층만** 새로 만들어요.

- Faster R-CNN: `box_predictor` 를 `FastRCNNPredictor(1024, 5)` 로 바꿔요. Linear 두 개(분류 1024→5, 박스 1024→20)뿐이에요. RPN은 클래스를 모르니 그대로 써요.
- RetinaNet: 분류 헤드의 마지막 3×3 합성곱(`cls_logits`)만 바꾸고, 편향을 $-\log\frac{1-\pi}{\pi}$ 로 초기화해요 (4-3).

`torchvision` 은 사전학습 가중치를 쓸 때 ResNet의 앞부분(첫 합성곱과 `layer1`)을 얼리고, 모든 BatchNorm을 통계 · 가중치가 고정된 `FrozenBatchNorm2d` 로 바꿔요. 배치 4로는 BatchNorm 통계를 제대로 추정할 수 없어서예요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
def encode(gt, anchors, weights=(1.0, 1.0, 1.0, 1.0)):
    # 정답 박스 gt (N, 4) 와 앵커 (N, 4) 를 짝지어 변환 t (N, 4) 로 (둘 다 xyxy)
    wx, wy, ww, wh = weights
    aw, ah = anchors[:, 2] - anchors[:, 0], anchors[:, 3] - anchors[:, 1]
    ax, ay = anchors[:, 0] + 0.5 * aw, anchors[:, 1] + 0.5 * ah      # 앵커 중심
    gw, gh = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    gx, gy = gt[:, 0] + 0.5 * gw, gt[:, 1] + 0.5 * gh
    return torch.stack([wx * (gx - ax) / aw, wy * (gy - ay) / ah, ww * torch.log(gw / aw), wh * torch.log(gh / ah)], 1)

PRIOR = 0.01                                                  # RetinaNet 분류 층의 초기 확률 π (4-3)

def build_model(name, image_size=680):
    # COCO로 사전학습된 모델을 불러와 '클래스 수에 묶인 마지막 층'만 우리 클래스 수(4 + 배경)에 맞게 바꿔요
    kw = dict(min_size=image_size, max_size=image_size)      # 680 그대로 입력 (내부에서 크기를 바꾸지 않아요)
    if name == "faster_rcnn":
        model = detection.fasterrcnn_resnet50_fpn(weights=detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1, **kw)
        in_features = model.roi_heads.box_predictor.cls_score.in_features     # 1024
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES + 1)   # Linear 2개 (분류 · 박스)
    elif name == "retinanet":
        model = detection.retinanet_resnet50_fpn(weights=detection.RetinaNet_ResNet50_FPN_Weights.COCO_V1,
                                                 detections_per_img=100, **kw)
        head = model.head.classification_head                    # 사전학습된 3×3 conv 4개는 그대로 두고
        head.cls_logits = torch.nn.Conv2d(model.backbone.out_channels, head.num_anchors * (NUM_CLASSES + 1), 3, padding=1)
        torch.nn.init.normal_(head.cls_logits.weight, std=0.01)  # 마지막 conv만 새로 (RetinaNet 논문의 초기화)
        torch.nn.init.constant_(head.cls_logits.bias, -math.log((1 - PRIOR) / PRIOR))
        head.num_classes = NUM_CLASSES + 1                       # 손실 · 후처리가 쓰는 클래스 수도 바꿔요
    else:
        raise ValueError(name)
    return model

torch.manual_seed(SEED)
frcnn = build_model("faster_rcnn").to(device)

# 앵커 확인: 680×680 이미지에서 층별 앵커 수
@torch.no_grad()
def anchors_of(model, anchor_generator):
    model.eval()
    images, _ = model.transform([torch.zeros(3, 680, 680, device=device)])   # 정규화 + 32의 배수로 패딩
    feats = model.backbone(images.tensors)                                    # {'0': P2, '1': P3, …, 'pool': P6}
    feats = list(feats.values())
    anchors = anchor_generator(images, feats)[0].cpu()                        # 이미지 1장의 모든 앵커 (xyxy)
    sizes = [tuple(f.shape[-2:]) for f in feats]
    return anchors, sizes

anchors_frcnn, sizes_frcnn = anchors_of(frcnn, frcnn.rpn.anchor_generator)
A = frcnn.rpn.anchor_generator.num_anchors_per_location()[0]
for (h, w), s in zip(sizes_frcnn, frcnn.rpn.anchor_generator.sizes):
    print(f"특징 지도 {h:3d}×{w:3d} × 앵커 {A}개 = {h * w * A:6d}개   (앵커 크기 {s[0]}px)")
print(f"합계 {len(anchors_frcnn):,}개")

# 우리 encode 와 torchvision BoxCoder 비교
gt = items[0]["boxes"][:3]; an = anchors_frcnn[[1000, 5000, 20000]]
print("RPN encode 일치:", torch.allclose(encode(gt, an), frcnn.rpn.box_coder.encode_single(gt, an), atol=1e-5))
print("2단계 box_coder 가중치:", frcnn.roi_heads.box_coder.weights)
```

</details>

```python
kw = dict(min_size=image_size, max_size=image_size)
```

`torchvision` 탐지 모델은 안에서 이미지 크기를 바꿔요(기본은 짧은 변 800, 긴 변 최대 1333). 680을 넣으면 800으로 키우는데, 그러면 계산이 1.4배 늘고 작은 결함도 커져서 결과가 달라져요. `min_size = max_size = 680` 으로 두면 배율이 1이라 **원본 해상도 그대로** 들어가요. 그 뒤 배치로 묶을 때 32의 배수인 704로 오른쪽 · 아래에 0을 채워요(패딩). 그래서 특징 지도가 $704/4=176$ 부터 시작해요.

#### 결과

```text
특징 지도 176×176 × 앵커 3개 =  92928개   (앵커 크기 32px)
특징 지도  88× 88 × 앵커 3개 =  23232개   (앵커 크기 64px)
특징 지도  44× 44 × 앵커 3개 =   5808개   (앵커 크기 128px)
특징 지도  22× 22 × 앵커 3개 =   1452개   (앵커 크기 256px)
특징 지도  11× 11 × 앵커 3개 =    363개   (앵커 크기 512px)
합계 123,783개
RPN encode 일치: True
2단계 box_coder 가중치: (10.0, 10.0, 5.0, 5.0)
```

#### 해석

- 앵커의 75%(92,928개)가 가장 해상도가 높은 $P_2$ 에 있어요. 작은 물체를 위한 촘촘한 격자가 계산 대부분을 차지해요.
- 우리 `encode` 가 `torchvision` 의 `BoxCoder` 와 같은 값을 내요. 식을 코드로 정확히 옮겼다는 뜻이에요.

**생각해 볼 질문**

1. $t_w=\log(g_w/a_w)$ 대신 $t_w=(g_w-a_w)/a_w$ 를 쓰면 어떤 문제가 생길까요?

<details><summary>답</summary>

역변환이 $\hat g_w=a_w(1+t_w)$ 라서 $t_w<-1$ 이면 폭이 음수가 돼요. 또 2배 큰 정답은 $t_w=1$, 절반인 정답은 $t_w=-0.5$ 라서 같은 정도의 크기 차이가 비대칭인 값이 돼요. 로그는 양수 조건을 자동으로 지키고 $\log2=-\log\frac12$ 로 대칭이에요.

</details>

### 3-3. 앵커 매칭: 작은 결함은 앵커와 잘 맞을까?

> 💻 **노트북**: 3-3의 코드 셀 (`best_anchor_iou`, 그림 7). **60분 진행에서는 건너뛰어요.**

#### RPN의 라벨 할당

학습할 때 앵커는 정답과의 IoU로 양성 · 음성이 정해져요.

| 조건 | 라벨 |
|---|---|
| 어떤 정답과 IoU ≥ 0.7 | 양성 (그 정답에 배정) |
| 모든 정답과 IoU < 0.3 | 음성 (배경) |
| 그 사이 | 무시 (손실에 안 들어가요) |
| 정답마다 IoU가 **가장 큰** 앵커 (동점이면 모두) | 기준 미달이어도 양성 (`allow_low_quality_matches`) |

그런데 한 변 17px 정사각형과 가장 작은 앵커(32×32)의 IoU는 중심이 같아도

$$
\frac{17^2}{32^2}=\frac{289}{1024}\approx0.28
$$

이라 **0.7을 넘을 수 없어요**. 넷째 규칙이 없으면 `particle` 은 양성 앵커가 하나도 없어서 RPN이 아예 배우지 못해요. 이 규칙 덕분에 정답마다 적어도 하나의 양성 앵커가 생겨요. 이 할당이 실제로 어떻게 생겼는지는 5-2의 그림 13에서 봐요.

학습 이미지의 정답 박스마다 **가장 잘 맞는 앵커와의 IoU** 를 계산해 봐요.

#### 코드 읽기

```python
def best_anchor_iou(anchors, idx):
    out = {c: [] for c in range(1, NUM_CLASSES + 1)}
    for i in idx:
        b, l = items[i]["boxes"], items[i]["labels"]
        if len(b):
            best = box_iou(b, anchors).max(dim=1).values      # (정답 수, 123783) → 정답마다 최댓값
            for c, v in zip(l.tolist(), best.tolist()):
                out[c].append(v)
    return out
```

`box_iou(b, anchors)` 는 1-3의 브로드캐스팅 IoU예요. 정답 몇 개 × 앵커 12만 개 행렬을 한 번에 계산하고 `max(dim=1)` 로 정답마다 최고값을 뽑아요.

#### 결과

![그림 7. 정답과 가장 잘 맞는 앵커의 IoU](images/detection_wafer/fig07_anchor_match.png)

*그림 7. 학습 세트 정답 박스마다 가장 잘 맞는 Faster R-CNN 앵커와의 IoU. 빨간 점선이 RPN 양성 기준(0.7), 파란 점선이 음성 기준(0.3)이에요.*

```text
particle         최고 IoU 중앙값 0.25   0.7 이상  3.2%
scratch          최고 IoU 중앙값 0.64   0.7 이상 33.3%
stain            최고 IoU 중앙값 0.51   0.7 이상 15.2%
liquid_residual  최고 IoU 중앙값 0.57   0.7 이상 23.7%
```

#### 해석

- `particle` 은 가장 잘 맞는 앵커와의 IoU도 중앙값이 0.25이고, **0.7을 넘는 경우는 3%뿐**이에요. 중앙값이 0.28보다 낮은 건 결함 중심이 앵커 중심(보폭 4 격자)과 어긋나 있고, 결함이 17px보다 작은 경우가 많아서예요(중앙값 16.1px). particle 정답 대부분은 기준을 넘어서가 아니라 넷째 규칙 덕분에 양성 앵커를 얻어요.
- `stain` 은 가늘고 길어서 가로세로비 0.5 · 1 · 2 앵커로 잘 덮이지 않아요(중앙값 0.51).
- `liquid_residual` (중앙값 0.57)은 680×680 정답에 가장 큰 정사각형 앵커 512×512를 맞춰도 IoU가 $(512/680)^2\approx0.57$ 이 최대예요. 이 한계는 6-1에서 Faster R-CNN의 `liquid_residual` AP가 낮은 이유로 다시 나와요.

> 💡 **핵심**: 앵커 기반 모델에서는 **앵커 설계가 곧 "어떤 크기 · 모양을 잘 배울 수 있는가"** 예요. 데이터의 박스 분포(2-3)와 앵커가 어긋나면 학습 신호가 약해져요. PART 7 과제 1에서 앵커 크기를 바꿔 직접 확인해 보세요.

**생각해 볼 질문**

1. `particle` 을 위해 앵커 크기를 16px로 줄이면 무엇이 좋아지고, 무엇이 나빠질까요?

<details><summary>답</summary>

17px 정답과 16px 앵커는 IoU가 0.8을 넘을 수 있어서 particle마다 기준을 통과하는 양성 앵커가 여러 개 생겨요. 대신 다른 층의 크기도 함께 줄이면 512px 앵커가 사라져서 큰 결함과의 IoU가 더 떨어지고, 크기만 바꾸면 사전학습한 RPN 헤드가 "32px 앵커 기준"으로 배운 보정과 어긋나서 다시 적응해야 해요. 과제 1이 이 trade-off를 재는 실험이에요.

</details>

### 3-4. 손실 함수

> 💻 **노트북**: 3-4의 마크다운 (코드 없음)

두 단계가 각각 분류 + 회귀 손실을 가져서 손실이 4개예요. `torchvision` 은 학습 모드에서 이 네 값을 사전으로 돌려줘요.

$$
\mathcal L=\underbrace{\mathcal L^{\text{RPN}}_{\text{obj}}+\mathcal L^{\text{RPN}}_{\text{box}}}_{\text{1단계}}+\underbrace{\mathcal L^{\text{RoI}}_{\text{cls}}+\mathcal L^{\text{RoI}}_{\text{box}}}_{\text{2단계}}
$$

| 이름 (`loss_dict` 키) | 식 | 계산 대상 (이미지마다) | 평균 내는 수 |
|---|---|---|---|
| `loss_objectness` | 이진 교차 엔트로피 | 표본추출한 앵커 256개 (양성 ≤ 128) | 표본 앵커 수 |
| `loss_rpn_box_reg` | Smooth L1$(\hat{\mathbf t}-\mathbf t)$ 합 | 그중 양성 앵커 | 표본 앵커 수 |
| `loss_classifier` | 5-클래스 교차 엔트로피 | 표본추출한 제안 512개 (양성 ≤ 128) | 표본 제안 수 |
| `loss_box_reg` | Smooth L1 합 (정답 클래스의 박스 보정만) | 그중 양성 제안 | 표본 제안 수 |

박스 손실도 양성 수가 아니라 **표본 전체 수**(배치 4장이면 256 × 4)로 나눠요. 그래서 양성이 적은 이미지에서는 박스 손실이 작게 나와요.

2단계의 양성 · 음성은 제안과 정답의 IoU 0.5로 나눠요. 학습할 때는 정답 박스 자체도 제안 목록에 넣어서, 학습 초기 RPN이 서툴러도 2단계에 양성이 있도록 해요.

#### Smooth L1

$$
\ell_\beta(x)=\begin{cases}\dfrac{x^2}{2\beta}, & \lvert x\rvert<\beta\\[4pt] \lvert x\rvert-\dfrac\beta2, & \text{그 밖}\end{cases}\qquad
\ell_\beta'(x)=\begin{cases}x/\beta, & \lvert x\rvert<\beta\\ \operatorname{sign}(x), & \text{그 밖}\end{cases}
$$

- 0 근처에서는 제곱이라 미분 가능하고 기울기가 오차에 비례해서 작아져요(미세 조정이 안정적).
- 멀리서는 절댓값이라 기울기 크기가 1로 **제한**돼요. 학습 초기의 엉뚱한 예측이나 라벨 오류가 기울기를 폭주시키지 않아요(이상치에 둔감).
- `torchvision` 은 $\beta=1/9$ 를 써서 거의 L1에 가까워요.

### 3-5. 학습

> 💻 **노트북**: 3-5의 코드 셀 2개 (설정 · `predict` · `train_model` · `fit_or_load`, 그리고 `fit_or_load("faster_rcnn")`)

#### 학습 설정

Faster R-CNN과 RetinaNet에는 **같은 학습 함수 · 같은 데이터 · 같은 에폭 수**를 써요.

- **옵티마이저**: SGD (모멘텀 0.9, weight decay $10^{-4}$), 배치 4, 8에폭 (87배치 × 8 = 696회 갱신).
- **학습률**: `torchvision` 참조 설정은 배치 16에서 Faster R-CNN 0.02, RetinaNet 0.01이에요. 배치를 $k$ 배 줄이면 학습률도 $k$ 배 줄이는 **선형 스케일링 규칙**에 따라 1/4인 0.005 · 0.0025를 써요. SGD 한 번의 갱신은 배치 평균 기울기에 학습률을 곱한 거라, 배치를 줄이고 학습률을 그대로 두면 같은 데이터를 보는 동안 갱신 총량이 4배가 돼요. 노트북을 만들며 두 배 학습률도 시험했는데 검증 성능이 더 낫지 않거나 불안정했어요.
- **학습률 일정**: 처음 100회는 선형으로 올리고(warm-up), 코사인으로 0까지 줄여요. 반복 번호 $i$, 전체 $T=696$ 에 대해

$$
\eta_i=\eta_0\cdot\min\Big(1,\ \frac{i+1}{100}\Big)\cdot\frac12\Big(1+\cos\frac{\pi i}{T}\Big)
$$

  예요. warm-up은 새로 만든 마지막 층이 처음에 내는 큰 기울기가 사전학습된 가중치를 크게 흔들지 않게 해요. 코사인은 끝으로 갈수록 학습률을 부드럽게 줄여 마지막 가중치가 안정되게 해요.
- **AMP**: CUDA에서만 (0-2).
- **검증**: 에폭마다 검증 세트로 mAP@0.5 · mAP@[.5:.95]를 계산해 기록해요. 이 기록이 6-1의 학습 곡선(그림 15)이 돼요.
- **체크포인트**: 학습이 끝나면 `checkpoints/faster_rcnn.pt` 에 가중치와 기록을 저장하고, 다음 실행부터는 불러와요. `RETRAIN = True` 면 다시 학습해요.
- **CPU**: 너무 느려서 학습 이미지 40장 · 1에폭만 해요 (흐름 확인용).

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
EPOCHS = 8
BATCH_SIZE = 4
WARMUP_ITERS = 100
LR = {"faster_rcnn": 0.005, "retinanet": 0.0025}   # torchvision 참조 학습률(배치 16에서 0.02 / 0.01)을 배치 4에 맞게 1/4로
RETRAIN = False                         # True: 저장된 가중치가 있어도 다시 학습
CKPT_DIR = Path("checkpoints")          # Colab에서 세션이 끊겨도 남기려면 Drive 경로로 바꾸세요
CKPT_DIR.mkdir(exist_ok=True)

train_subset = train_idx
if device.type == "cpu":                # CPU는 너무 느려서 흐름만 확인해요
    EPOCHS, train_subset = 1, train_idx[:40]

train_loader = DataLoader(WaferDetection(items, train_subset, train=True), batch_size=BATCH_SIZE, shuffle=True,
                          collate_fn=collate, generator=torch.Generator().manual_seed(SEED))   # 섞는 순서도 시드 고정


@torch.no_grad()
def predict(model, idx, bs=4):
    model.eval()                        # 평가 모드: 손실 대신 예측(boxes, labels, scores)을 돌려줘요
    out = []
    for s in range(0, len(idx), bs):
        imgs = [items[i]["image"].float().div(255).to(device) for i in idx[s:s + bs]]
        out += [{k: v.cpu() for k, v in o.items()} for o in model(imgs)]
    return out


def train_model(model, loader, epochs, lr):
    params = [p for p in model.parameters() if p.requires_grad]          # 얼린 층은 빼요
    opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=1e-4)
    total = epochs * len(loader)
    warm_cos = lambda it: min(1.0, (it + 1) / WARMUP_ITERS) * 0.5 * (1 + math.cos(math.pi * it / total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warm_cos)            # 학습률 = lr × warm_cos(반복 번호)
    scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)              # AMP가 아니면 아무 일도 안 해요
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        t0, sums, n = time.time(), Counter(), 0
        for imgs, targets in loader:
            imgs = [im.to(device) for im in imgs]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with autocast():
                loss_dict = model(imgs, targets)             # 학습 모드에서는 손실 사전을 돌려줘요
                loss = sum(loss_dict.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()                    # 손실 × S 로 역전파 (AMP일 때)
            scaler.step(opt)                                 # 기울기를 S 로 나눈 뒤 갱신, inf면 건너뜀
            scaler.update()
            sched.step()                                     # 반복마다 학습률 갱신
            for k, v in loss_dict.items():
                sums[k] += v.item()
            n += 1
        sync()                                               # 마지막 반복이 GPU에서 끝날 때까지 기다린 뒤
        rec = {"epoch": ep, "sec": time.time() - t0, **{k: v / n for k, v in sums.items()}}   # 검증 전 학습 시간
        ap = evaluate_map(predict(model, val_idx), [items[i] for i in val_idx], NUM_CLASSES)
        rec.update({"val_mAP50": ap[0].nanmean().item(), "val_mAP": ap.nanmean().item()})
        history.append(rec)
        losses = "  ".join(f"{k.replace('loss_', '')} {v / n:.3f}" for k, v in sums.items())
        print(f"epoch {ep:2d} | {rec['sec']:5.1f}s | {losses} | val mAP50 {rec['val_mAP50']:.3f}  mAP {rec['val_mAP']:.3f}")
    return history


def fit_or_load(name):
    torch.manual_seed(SEED)                                  # 새 층의 초기화를 재현 가능하게
    model = build_model(name).to(device)
    ckpt = CKPT_DIR / f"{name}.pt"
    if ckpt.exists() and not RETRAIN:
        state = torch.load(ckpt, map_location=device, weights_only=True)   # weights_only: 텐서 · 기본 자료형만 불러와요
        model.load_state_dict(state["model"])
        history = state["history"]
        print(f"저장된 가중치를 불러왔어요: {ckpt}  (다시 학습하려면 RETRAIN = True)")
    else:
        print(f"{name} 학습: {EPOCHS}에폭 × {len(train_loader)}배치, lr {LR[name]}, device {device}, AMP {USE_AMP}")
        history = train_model(model, train_loader, EPOCHS, LR[name])
        torch.save({"model": model.state_dict(), "history": history}, ckpt)
    return model, history
```

</details>

```python
with autocast():
    loss_dict = model(imgs, targets)
    loss = sum(loss_dict.values())
```

`torchvision` 탐지 모델은 **모드에 따라 출력이 달라요.** `model.train()` 상태에서 `(이미지, 타깃)` 을 넣으면 손실 사전을, `model.eval()` 상태에서 이미지만 넣으면 예측 리스트를 돌려줘요. 그래서 학습 루프가 아주 짧아요. 네 손실을 가중치 없이 더해요.

```python
state = torch.load(ckpt, map_location=device, weights_only=True)
```

`weights_only=True` 는 체크포인트에서 텐서와 기본 자료형(리스트 · 딕셔너리 · 숫자)만 복원해요. 피클 파일은 임의의 파이썬 객체를 만들 수 있어서, 남이 준 체크포인트를 불러올 때 안전하게 하는 설정이에요. 기록(`history`)도 숫자 딕셔너리라 그대로 불러와져요.

#### 결과

체크포인트가 없을 때의 학습 로그예요 (이 문서의 실행).

```text
faster_rcnn 학습: 8에폭 × 87배치, lr 0.005, device mps, AMP False
epoch  1 |  52.6s | classifier 0.279  box_reg 0.165  objectness 0.162  rpn_box_reg 0.055 | val mAP50 0.430  mAP 0.205
epoch  2 |  51.8s | classifier 0.106  box_reg 0.145  objectness 0.030  rpn_box_reg 0.040 | val mAP50 0.484  mAP 0.257
epoch  3 |  51.6s | classifier 0.092  box_reg 0.127  objectness 0.025  rpn_box_reg 0.036 | val mAP50 0.571  mAP 0.311
epoch  4 |  51.5s | classifier 0.090  box_reg 0.121  objectness 0.019  rpn_box_reg 0.031 | val mAP50 0.567  mAP 0.321
epoch  5 |  51.4s | classifier 0.084  box_reg 0.119  objectness 0.018  rpn_box_reg 0.029 | val mAP50 0.576  mAP 0.331
epoch  6 |  51.6s | classifier 0.084  box_reg 0.120  objectness 0.016  rpn_box_reg 0.026 | val mAP50 0.568  mAP 0.317
epoch  7 |  51.6s | classifier 0.080  box_reg 0.115  objectness 0.015  rpn_box_reg 0.024 | val mAP50 0.572  mAP 0.325
epoch  8 |  51.7s | classifier 0.079  box_reg 0.114  objectness 0.016  rpn_box_reg 0.024 | val mAP50 0.610  mAP 0.339
```

체크포인트가 있으면 `저장된 가중치를 불러왔어요: checkpoints/faster_rcnn.pt (다시 학습하려면 RETRAIN = True)` 한 줄만 나와요.

#### 해석

- 손실 4개가 모두 줄어요. 가장 크게 줄어드는 것은 `objectness` 예요(0.162 → 0.016). RPN이 "결함이 있는 곳"을 빠르게 배워요.
- 검증 mAP@0.5는 1에폭 0.43에서 8에폭 0.61로 올라요. COCO 사전학습 가중치에서 시작해서 첫 에폭부터 0.4를 넘어요. 처음부터 학습하면 이 데이터 크기로는 이런 성능이 나오지 않아요.
- 검증 세트가 77장뿐이라 mAP가 에폭마다 조금씩 오르내려요(4 → 6에폭). 한 에폭의 작은 변동에는 의미를 두지 마세요.
- 에폭당 약 52초 (Apple M5 Pro `mps`, 검증 제외)예요.

> ⚠️ **주의**: 이 루프는 **마지막 에폭의 가중치**를 저장해요. 검증 mAP가 가장 높은 에폭을 고르는 방식(조기 종료)도 흔하지만, 그러면 검증 세트를 선택에 한 번 더 쓰는 셈이에요. 세 모델 모두 마지막 에폭을 쓰도록 맞췄어요 (YOLO26도 `last.pt`, 5-4).

**생각해 볼 질문**

1. warm-up 없이 처음부터 학습률 0.005로 시작하면 어떤 일이 생길 수 있을까요?

<details><summary>답</summary>

새로 만든 마지막 층은 처음에 엉뚱한 예측을 해서 손실과 기울기가 커요. 이 큰 기울기가 사전학습된 앞쪽 층까지 큰 학습률로 전달되면, COCO에서 배운 좋은 특징이 망가질 수 있어요(손실이 튀거나 발산). warm-up 동안 마지막 층이 어느 정도 자리를 잡은 뒤 학습률을 올리면 이 위험이 줄어요.

</details>

### 3-6. 두 단계 들여다보기: 제안 영역 → 최종 탐지

> 💻 **노트북**: 3-6의 코드 셀 (`rpn_proposals`, 그림 8)

학습된 모델에서 1단계(RPN)가 내놓은 제안 영역과 2단계를 거친 최종 탐지를 같은 이미지에 그려요.

#### 코드 읽기

```python
@torch.no_grad()
def rpn_proposals(model, img):
    model.eval()
    images, _ = model.transform([img.to(device)])            # 정규화 · 패딩 (크기는 그대로)
    feats = model.backbone(images.tensors)                    # P2 ~ P6
    proposals, _ = model.rpn(images, feats)                   # 점수(objectness) 순으로 정렬된 제안 영역
    sy = img.shape[1] / images.image_sizes[0][0]              # 모델 안의 크기 → 원본 크기 (여기서는 1)
    sx = img.shape[2] / images.image_sizes[0][1]
    return proposals[0].cpu() * torch.tensor([sx, sy, sx, sy])
```

`model(imgs)` 를 통째로 부르면 최종 결과만 나와요. 중간 단계를 보려면 모델의 부품(`transform`, `backbone`, `rpn`)을 차례로 직접 불러요. `torchvision` 의 모델은 이렇게 부품을 꺼내 쓰기 쉽게 만들어져 있어요.

#### 결과

![그림 8. RPN 제안과 최종 탐지](images/detection_wafer/fig08_rpn_proposals.png)

*그림 8. 왼쪽: 정답(particle 3개, stain 5개). 가운데: 1단계 RPN 제안 1,000개 중 상위 100개. 오른쪽: 2단계를 거친 최종 탐지(점수 ≥ 0.5) 8개.*

#### 해석

- **가운데 (1단계)**: RPN은 클래스를 모르고 "물체다움"만 봐요. 점수 상위 100개 제안이 결함 주변에 **여러 겹으로 몰려 있고**, 이미지 대부분을 덮는 큰 제안도 섞여 있어요. 1단계의 역할은 정확한 답이 아니라 **놓치지 않는 후보 목록**이에요.
- **오른쪽 (2단계)**: 제안마다 RoIAlign으로 특징을 다시 뽑아 클래스를 정하고 박스를 다듬은 뒤, 클래스별 NMS로 겹친 박스를 하나로 줄여요. 1,000개였던 후보가 8개가 돼요.
- 왼쪽 정답과 오른쪽 탐지를 하나씩 짝지어 보세요. 최종 탐지 8개 중 7개가 정답과 IoU 0.5 이상으로 짝지어져요(particle 3개 모두, stain 5개 중 4개). 나머지 하나(stain 0.60)는 정답이 없는 곳에 그린 오탐이에요. 이런 오류를 테스트 세트 전체에서 6-5에서 세어 봐요.

**생각해 볼 질문**

1. 1단계 제안에 이미지 대부분을 덮는 큰 박스가 왜 상위권에 있을까요?

<details><summary>답</summary>

RPN은 "물체가 있는가"만 배우는데, 학습 데이터의 `liquid_residual` 정답이 대부분 이미지 전체 박스예요. 그래서 이미지 전체에 가까운 앵커(512px)도 "물체일 수 있다"고 배웠어요. 이 이미지에는 liquid_residual이 없어서, 2단계 분류기가 이 제안들을 배경으로 판정해 걸러 내요. 1단계는 넉넉히, 2단계는 엄격하게 고르는 분업이 잘 드러나는 예예요.

</details>

---

## PART 4. 1-stage 모델: RetinaNet (90분: 13분 · 60분: 8분)

> ⏱ **강의 팁**: 4-4의 학습 셀(체크포인트가 없으면 약 6분)을 4-1에서 바로 실행해 두고, 도는 동안 4-1 ~ 4-3을 설명하세요. 4-2의 셀은 4-3에서 쓰는 변수(`neg`)를 만드니 건너뛰면 안 돼요.

### 4-1. 구조

> 💻 **노트북**: 4-1의 그림 9와 비교 표 (코드 없음)

**1-stage** 모델은 제안 단계 없이, 모든 앵커에 대해 **곧바로 클래스와 박스를 예측**해요.

![그림 9. RetinaNet 구조](images/detection_wafer/fig09_retinanet.png)

*그림 9. RetinaNet 구조. 모든 FPN 층(P3 ~ P7)이 같은 헤드를 공유해요.*

- **FPN**: $P_3$ ~ $P_5$ 는 3-0과 같고, $P_6$ · $P_7$ 은 $P_5$ 에 3×3 합성곱(보폭 2)을 한 번, 두 번 해서 만들어요. 704×704 입력에서 88², 44², 22², 11², 6²예요. Faster R-CNN과 달리 보폭 4인 $P_2$ 를 쓰지 않아요. $P_2$ 의 위치가 다른 층을 모두 합친 것보다 3배 많아서, 그 모든 위치에 무거운 헤드를 돌리면 너무 느려지기 때문이에요.
- **앵커**: 층마다 크기 3개(기본 크기의 $1,\ 2^{1/3},\ 2^{2/3}$ 배) × 비율 3개 = 위치마다 9개. $P_3$ 은 32 · 40 · 50px, …, $P_7$ 은 512 · 645 · 812px예요. 크기 사이를 촘촘하게 메워서 Faster R-CNN(층마다 크기 1개)보다 정답 크기에 잘 맞는 앵커가 있어요.
- **헤드**: 두 개의 작은 FCN이 모든 층에 **같은 가중치로** 적용돼요.
  - 클래스 subnet: (3×3 합성곱 256 + ReLU) × 4 → 3×3 합성곱, 출력 채널 $A\cdot K=9\times5=45$
  - 박스 subnet: (3×3 합성곱 256 + ReLU) × 4 → 3×3 합성곱, 출력 채널 $4A=36$
- **분류**: 클래스마다 **독립 시그모이드**예요. `torchvision` 은 배경을 0번 클래스로 두는 관례를 따라 출력이 $C+1=5$ 개지만, 0번 출력은 늘 0을 목표로 학습될 뿐 쓰이지 않아요. 결함 4개 클래스의 확률이 모두 낮으면 배경이에요.
- **라벨 할당**: 앵커와 정답의 IoU ≥ 0.5면 양성, < 0.4면 음성, 그 사이는 무시예요. 정답마다 IoU가 가장 큰 앵커는 기준 미달이어도 양성이에요 (3-3과 같은 규칙).
- **추론**: 층마다 점수 0.05를 넘는 (앵커, 클래스) 쌍 중 상위 1,000개 → 박스 보정 적용 → 클래스별 NMS(IoU 0.5) → 상위 100개.

| | Faster R-CNN (2-stage) | RetinaNet (1-stage) |
|---|---|---|
| FPN 층 · 앵커 | P2–P6, 위치마다 3개 (크기 1 × 비율 3) | P3–P7, 위치마다 9개 (크기 3 × 비율 3) |
| 분류 대상 | 1단계 제안 영역(최대 1,000개)만 | **모든 앵커** (약 93,000개) |
| 분류 방식 | $C+1$ 클래스 소프트맥스 | 클래스마다 독립 시그모이드 |
| 불균형 대처 | 표본추출 (양성 비율 고정) | **Focal Loss** + 편향 초기화 (4-3) |
| 특징 추출 | 제안마다 RoIAlign 후 FC | 공유된 합성곱 헤드 한 번 |

**생각해 볼 질문**

1. RetinaNet은 왜 소프트맥스 대신 클래스마다 시그모이드를 쓸까요?

<details><summary>답</summary>

소프트맥스는 "배경 + 클래스 4개" 중 하나를 고르는 확률이라, 앵커 9만 개마다 배경 확률이 큰 몫을 차지하고 클래스 점수가 서로 경쟁해요. 시그모이드는 클래스마다 "이 클래스인가?"를 따로 묻는 이진 분류 4개라서, Focal Loss(이진 교차 엔트로피에 가중치를 곱한 것)를 클래스마다 그대로 쓸 수 있고, 배경을 별도 클래스로 학습하지 않아도 돼요. 한 앵커가 두 클래스에 동시에 높은 점수를 낼 수도 있지만, 이 데이터에서는 클래스별 NMS 뒤 문제가 되지 않아요.

</details>

### 4-2. 얼마나 불균형할까?

> 💻 **노트북**: 4-2의 코드 셀 (RetinaNet 생성, 앵커 수, 이미지당 양성 · 음성 수)

#### 코드 읽기

```python
torch.manual_seed(SEED)
retina = build_model("retinanet").to(device)
anchors_retina, sizes_retina = anchors_of(retina, retina.anchor_generator)     # 3-2의 함수 재사용
print(f"RetinaNet 앵커: {len(anchors_retina):,}개  (층별 특징 지도 크기 {sizes_retina}, 위치마다 "
      f"{retina.anchor_generator.num_anchors_per_location()[0]}개)")

pos, neg = [], []
for i in train_idx:
    b = items[i]["boxes"]
    if len(b) == 0:                                        # 정상 이미지: 모든 앵커가 음성
        pos.append(0); neg.append(len(anchors_retina)); continue
    iou = box_iou(b, anchors_retina)                       # (정답 수, 앵커 수)
    best = iou.max(dim=0).values                           # 앵커마다 가장 잘 맞는 정답과의 IoU
    is_pos = best >= 0.5
    is_pos[iou.argmax(dim=1)] = True                       # 각 정답의 최고 앵커는 양성 (low-quality match)
    pos.append(int(is_pos.sum())); neg.append(int((best < 0.4).sum()))
pos, neg = torch.tensor(pos, dtype=torch.float64), torch.tensor(neg, dtype=torch.float64)
print(f"이미지당 평균: 양성 {pos.mean():.1f}개, 음성 {neg.mean():,.0f}개  →  음성 : 양성 ≈ {neg.sum() / pos.sum():,.0f} : 1")
```

- `iou.max(dim=0)` 은 **앵커마다**(열마다) 최고값, `iou.argmax(dim=1)` 은 **정답마다**(행마다) 최고 앵커예요. 축 방향을 헷갈리지 않게 주의하세요.
- 최고 앵커를 `argmax` 하나로만 세서, 동점 앵커를 모두 양성으로 두는 `torchvision` 보다 양성이 조금 적게 셀 수 있어요. 비율의 크기를 보는 데는 문제없어요.

#### 결과

```text
RetinaNet 앵커: 92,889개  (층별 특징 지도 크기 [(88, 88), (44, 44), (22, 22), (11, 11), (6, 6)], 위치마다 9개)
이미지당 평균: 양성 26.7개, 음성 92,817개  →  음성 : 양성 ≈ 3,474 : 1
```

#### 해석

이미지 한 장에서 학습 신호의 **99.97%가 "여기는 배경"** 이에요. Faster R-CNN은 RPN에서 256개만 표본추출해 이 비율을 1 : 1 근처로 맞췄지만(3-4), RetinaNet은 모든 앵커를 손실에 넣어요. 그대로 교차 엔트로피를 쓰면 어떻게 될까요? 4-3에서 계산해요.

### 4-3. Focal Loss

> 💻 **노트북**: 4-3의 코드 셀 (`focal_loss`, `torchvision` 과 비교, 초기 손실 비율 표, 그림 10)

#### 교차 엔트로피의 문제

이진 교차 엔트로피를 정답 쪽 확률 $p_t$ 로 쓰면 ($y=1$ 이면 $p_t=p$, $y=0$ 이면 $p_t=1-p$)

$$
\mathrm{CE}(p_t)=-\log p_t,\qquad \frac{\partial\,\mathrm{CE}}{\partial z}=p-y\quad(p=\sigma(z))
$$

예요. 쉽게 맞힌 음성 앵커($p=0.01$)도 손실 $-\log0.99\approx0.01$, 기울기 0.01을 내요. 하나는 작지만 9만 개를 더하면 약 930이에요. 같은 확률($p=0.01$)의 양성 27개가 내는 손실은 $27\times4.6\approx124$ 라서, **쉬운 음성들의 합이 학습을 끌고 가요.** 모델은 "전부 배경"이라고 답하는 쪽으로 밀려요.

#### Focal Loss

$$
\mathrm{FL}(p_t)=-\alpha_t\,(1-p_t)^{\gamma}\log p_t,\qquad \alpha_t=\begin{cases}\alpha & y=1\\ 1-\alpha & y=0\end{cases}
$$

- **$(1-p_t)^\gamma$ (집중 계수)**: 잘 맞힌 예제($p_t\to1$)의 가중치를 0으로 보내요. $\gamma=2$ 면 $p_t=0.9$ 에서 1/100, $p_t=0.99$ 에서 1/10,000이에요. 틀린 예제($p_t$ 작음)는 가중치가 거의 1이라 CE와 비슷해요.
- **쉬운 예제의 손실이 사라지는 속도**: $p_t\to1$ 에서 $-\log p_t\approx1-p_t$ 라서 $\mathrm{FL}\approx\alpha_t(1-p_t)^{\gamma+1}$ 이에요. CE는 $(1-p_t)$ 에 비례해 1차로 줄지만, $\gamma=2$ 인 FL은 **3차로** 줄어요. 쉬운 음성 9만 개의 합이 의미 없을 만큼 작아져요.
- **$\alpha$ (양성 가중치)**: 양성 · 음성의 기본 비중이에요. RetinaNet은 $\gamma=2$ 와 함께 $\alpha=0.25$ 를 써요. 양성에 **작은** 가중치를 주는 게 이상해 보이지만, $\gamma$ 가 이미 쉬운 음성을 크게 줄여서 남은 음성은 대부분 어려운 음성이고, 그래서 균형점이 0.5보다 아래로 내려가요. 논문의 실험에서 $\gamma=2$ 와 짝을 이루는 최적값이 0.25였어요.
- **정규화**: 전체 FL 합을 **양성 앵커 수**로 나눠요. 앵커 수(9만)로 나누면 손실이 너무 작아지고, 쉬운 음성은 어차피 거의 0을 더하니 "양성 하나당 손실"로 맞추는 게 자연스러워요. 박스 손실(L1)도 양성 수로 나눠요.

#### 편향 초기화

새로 만든 분류 층의 가중치를 작게($\mathcal N(0,0.01^2)$) 두면 출력 로짓은 편향 $b$ 와 거의 같아요. 처음 모든 앵커의 확률을 $\pi$ 로 두고 싶으면

$$
\sigma(b)=\frac1{1+e^{-b}}=\pi\iff e^{-b}=\frac{1-\pi}{\pi}\iff b=-\log\frac{1-\pi}{\pi}
$$

이고, $\pi=0.01$ 이면 $b=-\log99\approx-4.595$ 예요. "처음에는 거의 모든 앵커가 배경"이라는 사전 지식을 넣어서, 첫 반복에서 음성 9만 개가 큰 손실을 쏟아내지 않게 해요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = logits.sigmoid()
    p_t = p * targets + (1 - p) * (1 - targets)                  # 정답 쪽 확률
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")   # = -log p_t (수치적으로 안정)
    return (alpha_t * (1 - p_t) ** gamma * ce).sum()

# 무작위 로짓 1000×4, 양성 5%로 torchvision 구현과 비교
g = torch.Generator().manual_seed(0)
z = torch.randn(1000, 4, generator=g) * 3
y = (torch.rand(1000, 4, generator=g) < 0.05).float()
print("torchvision.ops.sigmoid_focal_loss 와 차이:",
      abs(focal_loss(z, y).item() - sigmoid_focal_loss(z, y, alpha=0.25, gamma=2.0, reduction="sum").item()))

# 왼쪽 그림: γ별 손실 곡선, 오른쪽 그림: 가중치 (1-p_t)^γ (로그 축)
pt = torch.linspace(0.01, 1, 300)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for gm in [0, 0.5, 1, 2, 5]:
    axes[0].plot(pt, -(1 - pt) ** gm * torch.log(pt), label=fr"$\gamma={gm}$" + (" (CE)" if gm == 0 else ""))
# …

# 음성 앵커 N개 + 양성 20개가 모두 '초기 확률 π'일 때, 음성이 전체 손실에서 차지하는 비율
n_pos, n_neg = 20, int(neg.mean())                               # neg: 4-2에서 센 이미지당 음성 수
for prior in [0.5, 0.1, 0.01]:
    p = torch.tensor(prior)
    for gm, ls in [(0, "--"), (2, "-")]:
        l_neg = n_neg * (0.75 * p ** gm * -torch.log(1 - p))     # 음성: α_t = 0.75, p_t = 1 - p
        l_pos = n_pos * (0.25 * (1 - p) ** gm * -torch.log(p))   # 양성: α_t = 0.25, p_t = p
        print(f"초기 확률 π={prior:<5} γ={gm}: 음성 손실 합 {l_neg:10.1f}, 양성 손실 합 {l_pos:7.1f}  → 음성 비율 {l_neg / (l_neg + l_pos):.3f}")
# …
b0 = retina.head.classification_head.cls_logits.bias[0].item()
print(f"\n새 분류 층의 편향 초깃값 b = {b0:.3f}  →  초기 확률 σ(b) = {1 / (1 + math.exp(-b0)):.3f}")
```

</details>

```python
ce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
```

$-\log p_t$ 를 `-torch.log(p_t)` 로 계산하면 $p_t$ 가 0에 아주 가까울 때 `-inf` 가 나와요. `binary_cross_entropy_with_logits` 는 로짓에서 바로 $\log\sigma(z)=-\log(1+e^{-z})$ 를 안정적인 방식(log-sum-exp)으로 계산해요. 손실 함수는 가능하면 **확률이 아니라 로짓을 받는 버전**을 쓰세요.

#### 결과

```text
torchvision.ops.sigmoid_focal_loss 와 차이: 0.0
초기 확률 π=0.5   γ=0: 음성 손실 합    48251.4, 양성 손실 합     3.5  → 음성 비율 1.000
초기 확률 π=0.5   γ=2: 음성 손실 합    12062.8, 양성 손실 합     0.9  → 음성 비율 1.000
초기 확률 π=0.1   γ=0: 음성 손실 합     7334.4, 양성 손실 합    11.5  → 음성 비율 0.998
초기 확률 π=0.1   γ=2: 음성 손실 합       73.3, 양성 손실 합     9.3  → 음성 비율 0.887
초기 확률 π=0.01  γ=0: 음성 손실 합      699.6, 양성 손실 합    23.0  → 음성 비율 0.968
초기 확률 π=0.01  γ=2: 음성 손실 합        0.1, 양성 손실 합    22.6  → 음성 비율 0.003

새 분류 층의 편향 초깃값 b = -4.595  →  초기 확률 σ(b) = 0.010
```

![그림 10. Focal Loss](images/detection_wafer/fig10_focal_loss.png)

*그림 10. 왼쪽: $\gamma$ 별 손실 $-(1-p_t)^\gamma\log p_t$. 오른쪽: 쉬운 예제의 가중치 $(1-p_t)^\gamma$ (로그 축).*

#### 해석

- 편향을 0으로 두고($\pi=0.5$) CE를 쓰면 손실의 **사실상 100%가 음성**에서 나와요. 모델은 "전부 배경"이라고 답하는 법부터 배우게 돼요.
- $\pi=0.01$ 로 초기화해도 CE에서는 음성 비율이 97%예요. 반대로 $\pi=0.5$ 에서 Focal Loss만 써도 여전히 100%예요. $\pi=0.5$ 면 모든 음성이 $p_t=0.5$ 인 "어려운" 예제라서 집중 계수가 1/4밖에 줄여 주지 못해요.
- **$\pi=0.01$ 초기화와 Focal Loss($\gamma=2$)를 함께 쓰면** 음성 손실 합이 0.1 수준으로 줄어 양성 손실이 학습을 이끌어요. 두 장치가 **함께** 있어야 불균형이 풀려요.
- 그림 10 오른쪽: $p_t$ 가 0.5 → 0.99로 가는 동안 $\gamma=2$ 의 가중치는 4자리 수 줄어요.

> 💡 **핵심**: Focal Loss는 "어떤 예제를 셀지"를 표본추출로 정하는 대신, **모든 예제를 세되 쉬운 예제의 몫을 자동으로 줄여요.** 2-stage의 표본추출(3-4)과 같은 문제를 손실 함수로 푼 거예요.

**생각해 볼 질문**

1. $\gamma=0,\ \alpha=0.5$ 이면 FL은 무엇이 될까요? $\gamma$ 를 아주 크게(예: 10) 하면 어떤 문제가 생길까요?

<details><summary>답</summary>

$\gamma=0,\ \alpha=0.5$ 면 $\mathrm{FL}=0.5\cdot\mathrm{CE}$ 로, 상수배를 뺀 교차 엔트로피예요. $\gamma$ 가 아주 크면 $p_t$ 가 조금만 커져도 가중치가 0이 돼서, 어느 정도 맞히기 시작한 예제(예: $p_t=0.6$)에서도 학습 신호가 거의 사라져요. 모델이 점수를 높게 끌어올리지 못하고, 기울기가 소수의 아주 어려운 예제(라벨 오류일 수도 있는)에 몰려 불안정해져요. 과제 5에서 $\gamma\in\lbrace0,1,2,5\rbrace$ 를 비교해 보세요.

</details>

### 4-4. 학습

> 💻 **노트북**: 4-4의 코드 셀 (`fit_or_load("retinanet")`)

3-5와 같은 `fit_or_load` 함수로 학습해요 (학습률만 0.0025). 손실은 두 개예요.

- `classification`: 모든 앵커(무시 앵커 제외)의 Focal Loss 합 ÷ 양성 앵커 수
- `bbox_regression`: 양성 앵커의 L1 손실(박스 변환 $\mathbf t$) 합 ÷ 양성 앵커 수

#### 결과

```text
retinanet 학습: 8에폭 × 87배치, lr 0.0025, device mps, AMP False
epoch  1 |  42.2s | classification 0.804  bbox_regression 0.416 | val mAP50 0.381  mAP 0.185
epoch  2 |  41.8s | classification 0.568  bbox_regression 0.371 | val mAP50 0.382  mAP 0.211
epoch  3 |  41.9s | classification 0.422  bbox_regression 0.329 | val mAP50 0.469  mAP 0.259
epoch  4 |  41.8s | classification 0.353  bbox_regression 0.299 | val mAP50 0.498  mAP 0.286
epoch  5 |  41.8s | classification 0.345  bbox_regression 0.279 | val mAP50 0.519  mAP 0.284
epoch  6 |  41.8s | classification 0.300  bbox_regression 0.262 | val mAP50 0.524  mAP 0.307
epoch  7 |  41.8s | classification 0.283  bbox_regression 0.247 | val mAP50 0.537  mAP 0.309
epoch  8 |  41.8s | classification 0.281  bbox_regression 0.245 | val mAP50 0.534  mAP 0.308
```

#### 해석

- 에폭당 약 42초로 Faster R-CNN(52초)보다 20% 정도 빨라요. 2단계(제안 1,000개마다 RoIAlign + FC)가 없는 대신 조밀한 헤드를 9만 개 앵커 위치에 돌리니, 차이가 아주 크지는 않아요.
- `classification` 손실이 0.80 → 0.28로 줄어요. 손실의 정의(양성 수로 나눈 Focal Loss 합)가 Faster R-CNN과 달라서 **두 모델의 손실 값을 직접 비교하면 안 돼요.** 비교는 같은 기준인 mAP로 해요.
- 검증 mAP@0.5는 0.38 → 0.53으로 올라요. 검증 세트에서는 Faster R-CNN(0.61)보다 낮았어요. 테스트 세트에서는 어떨까요? (PART 6)
- Faster R-CNN보다 시작이 낮고(1에폭 0.38 vs 0.43) 3에폭까지 천천히 올라요. 학습률이 절반(0.0025)이라는 점도 기억해 두세요.

### 4-5. 조밀 예측 들여다보기

> 💻 **노트북**: 4-5의 코드 셀 (`retina_dense_scores`, 그림 11)

RetinaNet은 모든 앵커에 점수를 매겨요. FPN 층별로 위치마다 "가장 높은 클래스 확률"(9개 앵커 × 결함 4클래스 중 최댓값)을 그리면, 어느 층이 어떤 크기의 결함을 맡는지 보여요.

#### 코드 읽기

```python
@torch.no_grad()
def retina_dense_scores(model, img):
    model.eval()
    images, _ = model.transform([img.to(device)])
    feats = list(model.backbone(images.tensors).values())             # P3 ~ P7
    head = model.head(feats)                                          # cls_logits: (1, Σ H·W·A, C+1)
    scores = head["cls_logits"][0].sigmoid().cpu()
    A = model.anchor_generator.num_anchors_per_location()[0]
    maps, s = [], 0
    for f in feats:
        h, w = f.shape[-2:]
        # 층의 구간을 잘라 (h, w, 앵커 9, 클래스 5) 로 펴고, 배경 열(0번)을 빼고 앵커 · 클래스 최댓값
        maps.append(scores[s:s + h * w * A].reshape(h, w, A, -1)[..., 1:].amax(dim=(2, 3)))
        s += h * w * A
    return maps, scores
```

`model.head(feats)` 는 모든 층의 예측을 **한 줄로 이어 붙여** 돌려줘요(층 순서, 층 안에서는 위치 → 앵커 순서). 그래서 층마다 `h·w·A` 개씩 잘라 `reshape` 하면 다시 지도 모양이 돼요. 이 순서는 앵커 생성기가 앵커를 만든 순서와 같아요.

#### 결과

![그림 11. RetinaNet의 층별 점수 지도](images/detection_wafer/fig11_retina_dense.png)

*그림 11. 왼쪽: 최종 탐지(점수 ≥ 0.5). 오른쪽: P3 ~ P6의 위치별 최고 클래스 확률 (P7은 생략).*

```text
앵커 × 클래스 점수 371,556개 중 0.05 초과 1,262개 → NMS 후 최종 93개 (0.5 이상 4개)
```

#### 해석

- P3(보폭 8)에서는 작은 `particle` 위치가 밝은 점으로, P4에서는 길쭉한 `stain` 이 나타나요. 이 이미지에는 큰 결함이 없어서 P5 · P6는 거의 어두워요. FPN의 층마다 **자기 크기에 맞는 결함**을 맡는다는 뜻이에요.
- 앵커 × 클래스 점수 37만여 개 가운데 0.05를 넘는 것은 0.34%(1,262개)예요. 대부분의 앵커를 "확실한 배경"으로 판정하고, 남은 후보를 NMS로 줄여요.
- 3-6의 Faster R-CNN과 비교하면 같은 결함에 대한 **점수가 낮아요** (particle 0.5 안팎, Faster R-CNN은 0.97 이상). Focal Loss는 이미 맞힌 예제의 손실을 거의 0으로 줄이니, 점수를 1 가까이 끌어올리는 압력이 약해요. 그래서 두 모델의 점수 척도가 다르고, **점수 문턱값을 모델마다 따로** 정해야 해요 (6-3).

**생각해 볼 질문**

1. 그림 11의 왼쪽에서 점수 0.5 이상 탐지는 4개뿐이에요. 그럼 이 이미지에서 RetinaNet은 stain 5개 중 4개를 놓친 걸까요?

<details><summary>답</summary>

"0.5 이상"이라는 문턱값에서는 그래요(맞힌 것은 particle 3개와 stain 1개). 하지만 RetinaNet은 점수가 낮게 나오는 모델이라 0.5는 너무 엄격한 문턱값이에요. 6-3에서 검증 세트로 고른 RetinaNet의 문턱값은 $s^\ast=0.35$ 이고, 그 기준으로는 이 이미지에서 stain을 하나 더 찾아요 (그림 19의 1행). AP는 문턱값과 상관없이 점수 순서로 평가하니, 문턱값 하나로 모델을 판단하지 마세요.

</details>

---

## PART 5. 1-stage 모델: YOLO26 (90분: 13분 · 60분: 9분)

> ⏱ **강의 팁**: 5-1의 코드 셀(가중치 내려받기)과 5-3 · 5-4의 셀을 먼저 실행해 두고(학습은 체크포인트가 없으면 약 8분), 도는 동안 5-1 ~ 5-2를 설명하세요. 5-2의 그림 13은 세 모델의 차이를 한 장에 모은 그림이라 시간을 들여 설명할 만해요.

### 5-1. 구조

> 💻 **노트북**: 5-1의 그림 12, 구성 요소 표, 코드 셀 (`ultralytics` 불러오기, COCO 가중치, 구조 확인)

#### YOLO 계열의 흐름

**YOLO**(You Only Look Once)는 이미지를 한 번 통과시켜 바로 박스를 내는 1-stage 모델로 시작했어요. 실시간 탐지를 목표로 구조와 학습 방법이 계속 바뀌어 왔고, 그 흐름이 이 노트북의 세 모델 비교와 겹쳐요.

| 모델 | 바뀐 점 (이 노트북과 관련된 것만) |
|---|---|
| YOLOv1 (2016) | 이미지를 격자로 나누고 칸마다 박스를 직접 예측. 앵커 없음 |
| YOLOv2 (2017) · v3 (2018) | 앵커 도입, 여러 해상도(FPN 비슷한 구조)에서 예측 |
| YOLOv4 (2020) | CSP 백본, PAN 넥, 모자이크 증강 |
| YOLOX (2021) | 다시 **앵커 없음**, 분류 · 박스 가지를 나눈 헤드 |
| YOLOv8 (2023) · YOLO11 (2024) | 앵커 없음 + TAL 할당 + DFL(거리를 확률분포로 예측) |
| YOLOv10 (2024) | one-to-many + one-to-one **이중 할당으로 NMS 없이** 추론 |
| YOLO26 | DFL을 빼고 거리를 값 하나로 예측, one-to-one 헤드로 NMS 생략 가능, 작은 물체용 할당 규칙 |

앵커를 썼다가 다시 버린 흐름이 흥미로워요. 앵커는 RetinaNet처럼 "정답과 비슷한 기준 박스"를 주어 학습을 쉽게 하지만, 3-3에서 봤듯 앵커와 모양이 맞지 않는 물체에 약하고 하이퍼파라미터가 많아요. 예측 품질로 양성을 고르는 할당(5-2)이 발전하면서 앵커 없이도 학습이 잘 되게 됐어요.

#### YOLO26의 구조

![그림 12. YOLO26 구조](images/detection_wafer/fig12_yolo26.png)

*그림 12. YOLO26s 구조. 채널 수와 특징 지도 크기는 672×672 입력의 실제 값이에요. 오른쪽 위는 앵커 없는 박스 표현, 오른쪽 아래는 출력 예시예요.*

| 구성 요소 | 하는 일 |
|---|---|
| Backbone | 보폭 2 합성곱으로 해상도를 줄이면서 **C3k2**(CSP 블록), **SPPF**, **C2PSA** 로 특징을 뽑아요. P3 84²×128, P4 42²×256, P5 21²×512 |
| Neck (PAN) | FPN처럼 위 → 아래로 섞은 뒤 **다시 아래 → 위로** 한 번 더 섞어요. 더하기 대신 채널을 이어 붙여요(concat) |
| Head | P3 · P4 · P5의 **위치마다** 박스 값 4개 $(l,t,r,b)$ 와 클래스 점수 4개. 박스 가지와 클래스 가지가 따로 있어요 |
| 헤드 2벌 | 같은 구조의 **one-to-many** 헤드와 **one-to-one** 헤드 (5-2) |

- **C3k2 (CSP 블록)**: 입력 채널을 둘로 나눠 한쪽만 잔차 블록 여러 개로 깊게 처리하고, 다른 쪽은 그대로 두었다가 이어 붙여요. 계산을 줄이면서 기울기가 지나가는 길을 여러 개 만들어요.
- **SPPF**: 5×5 최대 풀링을 여러 번 겹쳐 쓰고 결과를 이어 붙여요. 풀링을 겹칠수록 보는 영역이 넓어져서, 크기가 다른 영역의 정보를 한꺼번에 모아요. 한 변 680px인 `liquid_residual` 처럼 이미지 전체를 봐야 하는 결함에 필요해요.
- **C2PSA**: 가장 작은 특징 지도(21×21)에서 위치끼리 셀프 어텐션을 해요. 해상도가 낮은 층에서만 해서 계산이 작아요.
- **PAN**: FPN의 위 → 아래 경로는 큰 물체용 층의 의미 정보를 작은 물체용 층으로 보내요. PAN은 아래 → 위 경로를 더해서, 작은 물체용 층의 정밀한 위치 정보가 큰 물체용 층까지 짧은 길로 올라가게 해요.
- **헤드**: 박스 가지는 3×3 합성곱 2개 → 1×1 합성곱(출력 4), 클래스 가지는 (깊이별 3×3 + 1×1) 2개 → 1×1 합성곱(출력 4)이에요. 깊이별(depthwise) 합성곱은 채널마다 따로 3×3을 해서 계산이 적어요.

#### 앵커 없는 박스 표현

보폭이 $s$ 인 특징 지도의 칸 $(i,j)$ 는 이미지의 점 $\mathbf p=\big((j+\tfrac12)s,\ (i+\tfrac12)s\big)$ 에 해당해요. 이 점에서 박스 네 변까지 거리를 $s$ 단위로 예측해요.

$$
\hat x_1=p_x-l\,s,\qquad \hat y_1=p_y-t\,s,\qquad \hat x_2=p_x+r\,s,\qquad \hat y_2=p_y+b\,s
$$

- 앵커가 없으니 "앵커 크기 · 비율"이라는 하이퍼파라미터가 없어요. 2-3의 크기 분포와 맞출 필요도 없어요.
- 거리를 보폭으로 나누는 건 3-2의 "앵커 크기로 나누기"와 같은 생각이에요. 층마다 타깃의 범위가 비슷해져요.
- YOLOv8 · YOLO11은 각 거리를 0 ~ 15의 16개 구간에 대한 확률분포로 예측하고 기댓값을 썼어요(DFL). 경계가 흐릿한 물체에서 "어디쯤일지"의 불확실성을 표현할 수 있지만, 출력이 4 × 16 = 64개로 늘어요. YOLO26은 거리를 **값 하나로 바로** 예측해요(출력 4개).

| | RetinaNet | YOLO26 |
|---|---|---|
| 예측 단위 | 앵커 박스 (위치마다 9개) | 위치 (위치마다 1개) |
| 이 데이터의 예측 개수 | 92,889개 | 9,261개 ($84^2+42^2+21^2$) |
| 박스 표현 | 앵커에서의 변환 $\mathbf t$ | 네 변까지 거리 $(l,t,r,b)$ |
| 양성 고르기 | 앵커와 정답의 IoU ≥ 0.5 | 예측 품질까지 보는 **TAL** (5-2) |
| 분류 손실 | Focal Loss | BCE (타깃 = 정렬 점수로 만든 0 ~ 1 값) |
| 박스 손실 | L1 | CIoU + L1 |
| 후처리 | NMS | NMS, 또는 one-to-one 헤드로 NMS 없이 |
| 크기 | 32.2M 파라미터 | 10.0M 파라미터, 22.8 GFLOPs |

#### 코드 읽기

```python
from ultralytics import YOLO, settings
settings.update({"sync": False})              # ultralytics의 익명 사용 통계 전송을 꺼요 (기본값은 켜짐)

YOLO_IMGSZ = 672                              # YOLO 입력은 32의 배수여야 해서 680에 가장 가까운 672를 써요
YOLO_DEVICE = 0 if device.type == "cuda" else device.type     # ultralytics의 장치 표기: GPU 번호 0, "mps", "cpu"
YOLO_WEIGHTS = CKPT_DIR / "yolo26s.pt"        # COCO 사전학습 가중치 (없으면 이 이름으로 내려받아요)

yolo_coco = YOLO(str(YOLO_WEIGHTS))
head = yolo_coco.model.model[-1]              # 마지막 층이 탐지 헤드(Detect)
strides = head.stride.int().tolist()
print(f"파라미터 {sum(p.numel() for p in yolo_coco.model.parameters()) / 1e6:.1f}M, 클래스 {head.nc}개(COCO), 보폭 {strides}")
print("층별 위치 수:", " + ".join(f"{YOLO_IMGSZ // s}²" for s in strides), f"= {sum((YOLO_IMGSZ // s) ** 2 for s in strides):,}개")
print("박스 가지의 마지막 층:", head.cv2[0][-1], " ← 위치마다 (l, t, r, b)")
print("one-to-one 헤드가 있나요?", hasattr(head, "one2one_cv2"))
```

- `YOLO("…/yolo26s.pt")` 는 파일이 없으면 `ultralytics` 의 GitHub 릴리스에서 **그 이름으로** 내려받아요. 그래서 파일 이름을 바꾸면 안 돼요(학습한 가중치는 `yolo26s_wafer.pt` 로 따로 저장해요).
- `YOLO` 객체는 학습 · 추론 · 내보내기를 감싼 껍데기이고, 실제 `nn.Module` 은 `yolo_coco.model` 이에요. `model.model` 은 층의 `nn.Sequential` 이라 `[-1]` 이 헤드예요. 헤드의 `cv2` 가 one-to-many 박스 가지, `cv3` 가 클래스 가지, `one2one_cv2` · `one2one_cv3` 가 one-to-one 헤드예요.
- `ultralytics` 의 장치는 GPU 번호(`0`), `"mps"`, `"cpu"` 로 줘요. 최근 버전은 `"cuda"` 도 받지만, 번호로 주면 버전과 상관없이 통해요.

#### 결과

```text
파라미터 10.0M, 클래스 80개(COCO), 보폭 [8, 16, 32]
층별 위치 수: 84² + 42² + 21² = 9,261개
박스 가지의 마지막 층: Conv2d(32, 4, kernel_size=(1, 1), stride=(1, 1))  ← 위치마다 (l, t, r, b)
one-to-one 헤드가 있나요? True
```

#### 해석

- 예측의 자리가 9,261개로 RetinaNet(92,889)의 1/10이에요. 앵커 9개 대신 위치마다 1개이고, 보폭 128까지 가지 않고 P5(보폭 32)에서 멈춰요.
- 박스 가지의 마지막 층 출력이 4개예요. DFL을 쓰는 YOLOv8 · YOLO11이었다면 64개였을 거예요.
- 지금은 COCO의 80클래스용이에요. 5-4에서 학습을 시작할 때 `ultralytics` 가 클래스 수에 묶인 층을 4클래스용으로 새로 만들어요.

**생각해 볼 질문**

1. 위치마다 박스를 **하나만** 내면, 한 칸 안에 결함 두 개가 붙어 있을 때 어떻게 될까요?

<details><summary>답</summary>

한 칸은 결함 하나만 맡을 수 있어요. 하지만 칸은 층마다 크기가 다르고(P3 칸은 8px), 박스 안의 여러 칸이 모두 후보가 되니까(5-2), 두 결함의 중심이 아주 가까운 경우가 아니면 서로 다른 칸이 맡아요. TAL은 한 위치가 두 정답의 양성이 되면 IoU가 큰 쪽에 배정해요. 반대로 같은 칸에 중심이 몰린 작은 결함들은 놓칠 수 있어서, 이런 물체가 많은 데이터에는 P2(보폭 4) 층을 더한 모델(`yolo26-p2`)도 있어요.

</details>

### 5-2. 학습 때 양성 고르기 (라벨 할당)

> 💻 **노트북**: 5-2의 그림 13과 TAL 설명 (코드 없음)

학습하려면 예측(앵커 또는 위치) 하나하나를 어느 정답과 짝지을지, 아니면 배경으로 둘지 정해야 해요. 이것을 **라벨 할당(label assignment)** 이라고 해요. 손실 함수가 같아도 할당이 다르면 모델은 전혀 다른 것을 배워요.

![그림 13. 라벨 할당 비교](images/detection_wafer/fig13_label_assignment.png)

*그림 13. 학습 이미지의 `particle` 정답 하나(위)와 `stain` 정답 하나(아래)에 대해 세 모델이 양성으로 고르는 것. 앵커는 `torchvision` 의 실제 앵커 생성기로, YOLO26의 양성은 학습을 마친 모델의 실제 예측으로 계산했어요.*

#### 그림 13 읽기

- **particle 13×13 · RPN**: IoU 0.7을 넘는 앵커가 없어요. 최고 IoU가 0.17인데, 이 IoU를 내는 앵커가 **32개나 동점**이라 모두 양성이 돼요. 46×22 · 22×46 앵커(3-2의 반올림 때문에 넓이 1,012로 32×32의 1,024보다 조금 작아요)가 보폭 4 격자 위에서 13px 박스를 통째로 품는 위치가 그만큼 많아서예요. 넓이가 같은 앵커가 박스를 품으면 IoU가 $169/1012$ 로 모두 같아요. 이 32개는 결함을 "품기만" 할 뿐 모양은 전혀 다르니, 이 앵커들로 박스 회귀를 배우기는 어려워요.
- **particle · RetinaNet**: 마찬가지로 기준(0.5) 미달이고 동점 앵커 8개가 양성이에요.
- **particle · YOLO26**: 13px는 16px보다 작아서 **후보를 고를 때만 16px(점선)로 늘려요.** 그 안에 칸 중심이 5개 있고(P3 4개, P4 1개), one-to-many는 이 5개를 모두, one-to-one은 1개(별)를 양성으로 해요. 늘리지 않았다면 13px 안에 보폭 8 칸 중심이 1 ~ 4개뿐이에요.
- **stain 22×70 · RPN**: 최고 IoU 0.62라 0.7을 넘는 앵커가 없어요. 최고 IoU 앵커 6개만 양성이고, 0.3 ~ 0.7인 앵커 128개는 학습에서 빠져요. 가는 박스는 비율 0.5 · 1 · 2 앵커와 잘 맞지 않아요.
- **stain · RetinaNet**: 크기가 3단계라 IoU 0.5를 넘는 앵커가 15개 있어요.
- **stain · YOLO26**: 박스 안의 칸 중심 31개가 후보이고, 그중 one-to-many 10개, one-to-one 1개가 양성이에요. 양성이 **박스 가운데**에 몰려 있어요. 가장자리 칸은 예측 박스가 정답과 덜 맞아서 정렬 점수가 낮기 때문이에요.

#### YOLO26의 TAL (Task-Aligned Assignment)

1. **후보**: 칸 중심이 정답 박스 안에 있는 위치예요. 한 변이 16픽셀(두 번째 보폭)보다 작은 정답은 후보를 고를 때만 그 변을 16픽셀로 늘려요.
2. **정렬 점수**: 후보마다 지금 모델이 예측한 정답 클래스 점수 $\hat s$ 와, 예측 박스와 정답의 IoU $u$ 로
$$
t=\hat s^{\,\alpha}\,u^{\,\beta}\qquad(\alpha=0.5,\ \beta=6)
$$
   를 계산해요. $\beta=6$ 이 커서 IoU가 0.9인 위치($0.9^6=0.53$)와 0.7인 위치($0.7^6=0.12$)의 차이가 4배를 넘어요. **박스를 정확히 맞히는 위치**가 크게 우대받아요.
3. **선택**: one-to-many 헤드는 정답마다 $t$ 상위 10개, one-to-one 헤드는 상위 7개를 고른 뒤 그중 1개를 양성으로 해요. 한 위치가 두 정답의 양성이 되면 IoU가 큰 정답에 배정해요.
4. **분류 타깃**: 양성의 분류 타깃은 1이 아니라 $\dfrac{t}{t_{\max}}\cdot u_{\max}$ 예요 ($t_{\max},u_{\max}$ 는 그 정답의 양성 중 최대 정렬 점수 · 최대 IoU). 박스를 잘 맞힌 위치일수록 타깃이 1에 가까워서, **점수에 "박스가 얼마나 정확한가"까지** 담기게 학습돼요.

RPN · RetinaNet은 **앵커 모양만 보고** 양성을 미리 정해요. TAL은 **학습 중인 모델의 예측**을 보고 정하기 때문에 학습이 진행되면 양성도 바뀌어요. 학습 초기에는 예측이 엉망이라 양성이 거의 무작위지만, 모델이 나아지면서 "잘 맞히는 위치"가 양성으로 굳어져요.

#### 손실

| 손실 (`ultralytics` 이름) | 식 | 대상 | 가중치 |
|---|---|---|---|
| `cls_loss` | BCE(예측 점수, 4번의 소프트 타깃) | **모든** 위치 × 클래스 (음성은 타깃 0) | 0.5 |
| `box_loss` | $1-\mathrm{CIoU}$ | 양성 위치 | 7.5 |
| `l1_loss` | 이미지 크기로 나눈 $(l,t,r,b)$ 의 L1 | 양성 위치 | 1.5 |

세 손실 모두 양성의 분류 타깃 합으로 나누고, 박스 손실 두 개는 양성마다 분류 타깃만큼 가중해요(잘 맞힌 양성의 박스를 더 중시).

**CIoU**는 IoU에 두 항을 더한 거예요.

$$
\mathrm{CIoU}=\operatorname{IoU}-\frac{\rho^2(\mathbf c,\mathbf c^{gt})}{c^2}-\alpha_v v,\qquad v=\frac4{\pi^2}\Big(\arctan\frac{w^{gt}}{h^{gt}}-\arctan\frac wh\Big)^2,\qquad \alpha_v=\frac{v}{(1-\operatorname{IoU})+v}
$$

$\rho$ 는 두 박스 중심 사이 거리, $c$ 는 두 박스를 함께 감싸는 가장 작은 박스의 대각선 길이예요. 두 박스가 겹치지 않아도 중심 거리 항이 기울기를 줘서 1-3에서 말한 "IoU = 0이면 기울기가 없다" 문제를 피하고, $v$ 가 가로세로비까지 맞추게 해요.

Focal Loss 대신 보통 BCE로도 학습이 되는 이유로는, 예측 자리가 RetinaNet(9만 개)보다 훨씬 적고(9천 개) 분류 타깃이 이미 품질에 따라 0 ~ 1로 조절된다는 점을 들 수 있어요.

#### 왜 NMS 없이 끝낼 수 있을까?

- **one-to-many** 학습은 물체 하나 주변의 여러 위치가 **모두** 높은 점수를 내도록 배워요(정답마다 양성 10개). 학습 신호가 풍부하지만, 추론 때 물체마다 높은 점수의 예측이 여러 개 나와서 NMS가 꼭 필요해요.
- **one-to-one** 학습은 정답마다 양성이 하나뿐이라 **나머지 위치는 점수를 낮추도록** 배워요. 그래서 점수 상위 몇 개를 그대로 내보내도 중복이 적어요. 1-4의 NMS가 후처리로 하던 일을 학습으로 해내는 거예요.
- 대신 양성이 하나뿐이면 학습 신호가 약해요. 그래서 두 헤드를 **함께** 학습해요 (YOLOv10의 이중 할당 아이디어). 전체 손실은
$$
\mathcal L=w_e\,\mathcal L_{\text{o2m}}+(1-w_e)\,\mathcal L_{\text{o2o}},\qquad w_e=0.1+0.7\cdot\max\Big(0,\ 1-\frac{e}{E-1}\Big)
$$
  이고, $e$ 는 끝난 에폭 수, $E$ 는 전체 에폭 수(30)예요. 처음에는 one-to-many에 0.8, 마지막 에폭에는 0.1을 줘서, 풍부한 신호로 먼저 배우고 점점 one-to-one에 맞춰 가요.
- one-to-one 헤드에는 특징을 `detach` 해서 넣어요. Backbone · Neck은 one-to-many 손실로만 학습되고, one-to-one 헤드는 그 특징 위에서 "하나만 고르는 법"만 배워요. 서로 다른 것을 요구하는 두 할당이 공통 특징을 두고 다투지 않게 하려는 설계예요.
- `ultralytics` 가 학습 중에 출력하는 손실은 one-to-one 헤드의 손실이에요.

> 💡 **핵심**: 세 모델의 차이를 한 문장으로 줄이면 "**누가 양성인가**"예요. RPN은 IoU 0.7 앵커 + 표본추출, RetinaNet은 IoU 0.5 앵커 + Focal Loss, YOLO26은 예측 품질 상위 $k$ 개(10개 또는 1개)예요. 마지막 규칙에서 $k=1$ 로 두면 NMS가 필요 없어져요.

**생각해 볼 질문**

1. 그림 13의 stain에서 one-to-many 양성 10개가 박스 위 · 아래 끝이 아니라 가운데에 몰린 이유는 뭘까요?

<details><summary>답</summary>

정렬 점수 $t=\hat s^{0.5}u^6$ 에서 $u$ 는 그 위치가 **예측한** 박스와 정답의 IoU예요. 박스 끝의 칸은 자기 위치에서 먼 반대쪽 변까지의 거리를 크게 예측해야 해서 예측이 덜 정확하고(IoU가 낮고), $u^6$ 이 이 차이를 크게 벌려요. 결과적으로 정답 박스의 가운데, 결함 자체가 보이는 칸이 양성으로 뽑혀요. 앵커 방식에는 이런 "예측을 보고 고르기"가 없어요.

</details>

2. 학습 초기, 모델이 아직 아무것도 못 맞힐 때 TAL은 어떻게 양성을 고를까요?

<details><summary>답</summary>

후보(박스 안의 칸)는 예측과 상관없이 정해지니까, 그 안에서 우연히 $\hat s$ 와 $u$ 가 조금 높은 칸이 뽑혀요. 처음에는 거의 무작위지만, 뽑힌 칸이 학습되면 그 칸의 예측이 좋아져서 다음에도 뽑히기 쉬워져요(자기 강화). 그래서 TAL은 사전학습 가중치에서 시작하거나 warm-up을 두는 것이 중요해요. COCO 사전학습 가중치는 이미 "물체 중심의 칸이 박스를 잘 맞힌다"는 성질을 갖고 있어요.

</details>

### 5-3. 데이터를 YOLO 형식으로 내보내기

> 💻 **노트북**: 5-3의 코드 셀 (`export_yolo`, `data.yaml`)

`ultralytics` 는 폴더 구조와 `data.yaml` 로 데이터를 읽어요. 이미지 경로의 `/images/` 를 `/labels/` 로 바꾸고 확장자를 `.txt` 로 바꾼 곳에서 라벨을 찾아요. 원본 라벨도 YOLO 형식이지만 그대로 쓸 수 없어요.

- 정상(0번) 이미지의 "이미지 전체 박스"를 지워서 **빈 라벨 파일**(배경 이미지)로 만들어요. 2-1에서 `torchvision` 용으로 한 것과 같은 처리예요.
- 클래스 번호를 1 ~ 4에서 0 ~ 3으로 당겨요.
- 2-4와 **같은 학습 · 검증 · 테스트 분할**을 써요. 이미지는 복사하지 않고 바로가기(심볼릭 링크)로 연결해요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
YOLO_DIR = Path("yolo_wafer")              # ultralytics가 읽을 폴더: images/{train,val,test}, labels/{train,val,test}

def export_yolo(splits, out):
    for split, idx in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in idx:
            it = items[i]
            src = (DATA_DIR / "images" / f"{it['name']}.bmp").resolve()     # 절대 경로 (링크가 어디서든 통하도록)
            dst = out / "images" / split / src.name
            if not dst.exists():
                try:
                    dst.symlink_to(src)          # 바로가기 (만들 수 없는 환경이면 복사)
                except OSError:
                    shutil.copy(src, dst)
            H, W = it["image"].shape[1:]
            # 2-1에서 만든 xyxy 박스(0번 제거 · 잘림 처리 끝)를 다시 정규화 cxcywh 로
            cxcywh = torchvision.ops.box_convert(it["boxes"], "xyxy", "cxcywh") / torch.tensor([W, H, W, H])
            lines = [f"{c - 1} " + " ".join(f"{v:.6f}" for v in row) for c, row in zip(it["labels"].tolist(), cxcywh.tolist())]
            (out / "labels" / split / f"{it['name']}.txt").write_text("".join(l + "\n" for l in lines))   # 정상 이미지는 빈 파일
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                    + "".join(f"  {k}: {n}\n" for k, n in enumerate(CLASSES)))
    return yaml

DATA_YAML = export_yolo({"train": train_idx, "val": val_idx, "test": test_idx}, YOLO_DIR)
print(DATA_YAML.read_text())
for split in ["train", "val", "test"]:
    files = list((YOLO_DIR / "labels" / split).glob("*.txt"))
    cnt = Counter(int(l.split()[0]) for p in files for l in p.read_text().splitlines())
    print(f"{split:5s} 라벨 파일 {len(files):3d}개 (빈 파일 {sum(p.stat().st_size == 0 for p in files)}개) | 클래스 0..3 박스 수 {[cnt[k] for k in range(NUM_CLASSES)]}")
```

</details>

- 원본 라벨 파일을 고치지 않고 **새 폴더에 내보내요.** 원본 데이터는 읽기만 하는 습관이 좋아요.
- `data.yaml` 의 `path` 를 **절대 경로**로 써요. 상대 경로면 `ultralytics` 가 자기 설정의 데이터 폴더(`datasets_dir`) 기준으로 찾아서 엉뚱한 곳을 볼 수 있어요.
- Windows처럼 심볼릭 링크를 만들 권한이 없는 환경에서는 `OSError` 가 나서 복사로 넘어가요 (약 690MB).

#### 결과

```text
path: /…/yolo_wafer
train: images/train
val: images/val
test: images/test
names:
  0: particle
  1: scratch
  2: stain
  3: liquid_residual

train 라벨 파일 346개 (빈 파일 5개) | 클래스 0..3 박스 수 [126, 24, 598, 59]
val   라벨 파일  77개 (빈 파일 0개) | 클래스 0..3 박스 수 [30, 5, 134, 13]
test  라벨 파일  77개 (빈 파일 0개) | 클래스 0..3 박스 수 [28, 9, 139, 12]
```

박스 수가 2-4의 표와 정확히 같아요. 같은 분할, 같은 박스를 썼다는 확인이에요. 정상 이미지 5장은 모두 학습 세트에 들어갔어요.

### 5-4. 학습

> 💻 **노트북**: 5-4의 학습 설정 표와 코드 셀 2개 (`fit_or_load_yolo`, 실행)

#### 학습 레시피

YOLO26은 `ultralytics` 의 학습기를 그대로 써요. Faster R-CNN · RetinaNet과 학습 방법이 달라요.

| | Faster R-CNN · RetinaNet (3-5) | YOLO26 (`ultralytics` 기본값) |
|---|---|---|
| 옵티마이저 | SGD (모멘텀 0.9), 배치 4 | AdamW, 배치 16을 4번 모아 64장마다 갱신 |
| 학습률 | 0.005 / 0.0025 | $0.002\cdot5/(4+C)=0.00125$ (자동) |
| 학습률 일정 | warm-up 100회 → 코사인 | warm-up 3에폭 → 선형 감소 (마지막에 1%) |
| 증강 | $D_4$ 대칭 + 밝기 · 대비 | 모자이크 · 크기(±50%) · 위치(±10%) · 색(HSV) · 좌우 뒤집기 + 상하 뒤집기(추가) |
| 에폭 | 8 | 30 (마지막 10에폭은 모자이크 끔) |
| 그 밖에 | CUDA에서 AMP | CUDA에서 AMP, EMA, 기울기 노름 10으로 자르기 |

- **옵티마이저 자동 선택** (`optimizer="auto"`): 전체 갱신 횟수가 10,000번보다 적으면 AdamW에 학습률 $0.002\cdot5/(4+C)$ 를, 많으면 SGD 계열(MuSGD)에 0.01을 써요. 이 데이터는 $\lceil346/64\rceil\times30=180$ 번이라 AdamW예요. 클래스 수 $C$ 가 많을수록 학습률을 낮추는 경험식이에요.
- **명목 배치 64**: 실제 배치 16의 기울기를 4번 모아(누적) 한 번 갱신해요. 메모리는 16장분만 쓰면서 배치 64로 학습하는 효과예요. warm-up 동안에는 모으는 횟수가 1에서 4로 늘어요.
- **학습률 일정**: 에폭 $e$ 의 학습률은 $\eta_0\big[(1-e/E)(1-0.01)+0.01\big]$ 로 선형으로 줄어요. warm-up(3에폭 = 66회) 동안은 0에서 올라가고, 편향만 0.1에서 내려와요.
- **모자이크**: 학습 이미지 4장을 $2S\times2S$ 캔버스의 무작위 중심점 주위 네 칸에 붙이고, 크기 · 위치 변환을 한 뒤 $S\times S$ 로 잘라요. 한 장에 여러 이미지의 결함과 배경이 섞여서 다양한 맥락과 크기를 보여 줘요. 대신 이미지 경계가 생기고, 이미지 전체를 덮는 `liquid_residual` 박스는 잘려요. 그래서 마지막 10에폭은 모자이크를 끄고 실제 분포에 맞춰 마무리해요.
- **EMA (지수이동평균)**: 갱신할 때마다 $\theta_{\text{EMA}}\leftarrow d\,\theta_{\text{EMA}}+(1-d)\,\theta$, $d=0.9999\,(1-e^{-u/2000})$ ($u$ 는 갱신 횟수)로 가중치의 평균을 따로 유지하고, 저장 · 평가에는 EMA 가중치를 써요. 다만 이번 학습은 갱신이 약 170번뿐이라 마지막에도 $d\approx0.08$ 이어서, EMA 가중치가 현재 가중치와 거의 같아요. EMA는 수만 번 갱신하는 긴 학습에서 효과가 커요.
- **에폭 수**: Faster R-CNN과 **비슷한 학습 시간**이 되도록 30에폭으로 정했어요. YOLO26s는 계산이 적어서(22.8 GFLOPs, 파라미터 10M) 같은 시간에 데이터를 여러 번 더 볼 수 있어요.
- **증강 선택**: 검증 세트로 모자이크 사용 / 끔을 비교했어요. 검증 mAP@[.5:.95]가 0.316 / 0.314로 거의 같아서 기본값(사용)을 썼어요.

> ⚠️ **주의**: 이 비교는 "구조만 다른" 비교가 아니에요. YOLO26은 옵티마이저 · 증강 · 에폭이 모두 달라서, 6장의 차이는 **구조 + 학습 레시피**의 차이예요. 학습 시간을 비슷하게 맞춘 것이 이 노트북이 택한 공정성의 기준이에요. "같은 에폭"이나 "같은 갱신 횟수"로 맞추면 결론이 달라질 수 있어요.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
YOLO_EPOCHS = 30
YOLO_BATCH = 16

def fit_or_load_yolo(name="yolo26s_wafer"):
    ckpt, hist_file = CKPT_DIR / f"{name}.pt", CKPT_DIR / f"{name}_history.json"
    if ckpt.exists() and hist_file.exists() and not RETRAIN:
        print(f"저장된 가중치를 불러왔어요: {ckpt}  (다시 학습하려면 RETRAIN = True)")
        return ckpt, json.loads(hist_file.read_text())          # 가중치 '경로'와 기록을 돌려줘요

    epochs, fraction = YOLO_EPOCHS, 1.0
    if device.type == "cpu":                       # CPU는 흐름만 확인해요 (3-5와 같은 40장, 1에폭)
        epochs, fraction = 1, len(train_subset) / len(train_idx)
    model = YOLO(str(YOLO_WEIGHTS))                # COCO 가중치에서 시작
    history = []

    # ── 콜백: ultralytics 학습기가 정해진 시점에 불러 주는 함수. tr 은 학습기(Trainer) 객체 ──
    def on_epoch_start(tr):
        tr.t0_epoch = time.time()

    def on_epoch_end(tr):                          # 학습 반복이 끝난 직후 (검증 전)
        sync()
        tr.sec_epoch, tr.new_epoch = time.time() - tr.t0_epoch, True

    def on_fit_epoch_end(tr):                      # 검증까지 끝난 뒤
        if not getattr(tr, "new_epoch", False):    # 학습을 마친 뒤 최종 검증에서 한 번 더 불릴 때는 건너뛰어요
            return
        tr.new_epoch = False
        tl = tr.tloss if isinstance(tr.tloss, dict) else dict(zip(tr.loss_names, tr.tloss))   # 버전에 따라 dict / 텐서
        history.append({"epoch": tr.epoch + 1, "sec": tr.sec_epoch, **{f"loss_{k.replace('_loss', '')}": float(v) for k, v in tl.items()},
                        "val_mAP50": float(tr.metrics["metrics/mAP50(B)"]), "val_mAP": float(tr.metrics["metrics/mAP50-95(B)"])})

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_epoch_end", on_epoch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    print(f"YOLO26s 학습: {epochs}에폭 × 배치 {YOLO_BATCH}, 입력 {YOLO_IMGSZ}, device {YOLO_DEVICE}")
    model.train(data=str(DATA_YAML), epochs=epochs, fraction=fraction, imgsz=YOLO_IMGSZ, batch=YOLO_BATCH,
                device=YOLO_DEVICE, flipud=0.5, seed=SEED, deterministic=False, plots=False, verbose=False,
                project=str((CKPT_DIR / "yolo_runs").resolve()), name=name, exist_ok=True)
    shutil.copy(Path(model.trainer.save_dir) / "weights" / "last.pt", ckpt)    # 마지막 에폭 가중치
    hist_file.write_text(json.dumps(history))
    return ckpt, history

yolo_ckpt, hist_yolo = fit_or_load_yolo()
```

</details>

```python
model.train(data=..., epochs=..., imgsz=YOLO_IMGSZ, batch=YOLO_BATCH, device=YOLO_DEVICE, flipud=0.5, ...)
```

학습 루프 전체가 이 한 줄이에요. 데이터 읽기 · 증강 · 할당 · 손실 · 옵티마이저 · 검증 · 저장이 모두 안에 있어요. 바꾼 설정은 `flipud=0.5`(상하 뒤집기 추가)뿐이고 나머지는 기본값이에요. `deterministic=False` 는 재현성을 위한 느린 연산 모드를 끄고, `plots=False` 는 학습 그림 저장을 꺼요. `project` 를 절대 경로로 줘야 결과가 `checkpoints/yolo_runs/` 에 생겨요.

**콜백으로 기록 남기기.** 3-5의 `history` 와 같은 형식(에폭, 검증 제외 학습 시간, 손실, 검증 mAP)으로 6-1의 학습 곡선에 넣으려고, 학습기가 불러 주는 콜백 세 개를 썼어요.

| 콜백 | 불리는 시점 | 하는 일 |
|---|---|---|
| `on_train_epoch_start` | 에폭의 첫 배치 전 | 시계 시작 |
| `on_train_epoch_end` | 마지막 배치 후, **검증 전** | 학습 시간 기록 |
| `on_fit_epoch_end` | 검증 후 | 손실 · 검증 mAP와 함께 기록 |

`on_fit_epoch_end` 는 학습을 다 마친 뒤 `best.pt` 를 최종 검증할 때 **한 번 더** 불려요. `new_epoch` 표시로 이 경우를 걸러서 기록이 정확히 30개가 되게 해요.

**왜 `last.pt` 일까?** `ultralytics` 는 검증 성능(0.1 × mAP50 + 0.9 × mAP)이 가장 좋은 에폭의 `best.pt` 와 마지막 에폭의 `last.pt` 를 함께 저장해요. 3-5의 두 모델이 마지막 에폭을 쓰니 같게 맞췄어요.

#### 결과

학습할 때의 출력 일부예요 (이 문서의 실행).

```text
YOLO26s 학습: 30에폭 × 배치 16, 입력 672, device mps
Ultralytics 8.4.226 🚀 Python-3.13.9 torch-2.15.0 MPS (Apple M5 Pro)
Overriding model.yaml nc=80 with nc=4
…
YOLO26s summary: 260 layers, 9,950,960 parameters, 9,950,960 gradients, 22.8 GFLOPs
Transferred 696/708 items from pretrained weights
optimizer: AdamW(lr=0.00125, momentum=0.9) with parameter groups 114 weight(decay=0.0), 126 weight(decay=0.0005), 126 bias(decay=0.0)
Using 346 train, 77 val images for fraction=1.0 at imgsz=672
Starting training for 30 epochs...
      Epoch    GPU_mem   box_loss   cls_loss    l1_loss  Instances       Size
        1/30   …
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)
                   all         77        182      0.322      0.414      0.274      0.143
…
```

에폭마다 학습 진행 막대와 검증 결과 한 줄이 나와요. 학습 기록(`hist_yolo`)에서 몇 에폭을 뽑으면 다음과 같아요.

| 에폭 | 학습 시간(초) | box | cls | l1 | 검증 mAP50 | 검증 mAP |
|---|---|---|---|---|---|---|
| 1 | 14.9 | 2.007 | 19.546 | 0.014 | 0.274 | 0.143 |
| 2 | 14.7 | 1.799 | 6.750 | 0.011 | 0.181 | 0.071 |
| 3 | 14.8 | 1.979 | 3.934 | 0.012 | 0.202 | 0.071 |
| 5 | 14.8 | 2.011 | 2.414 | 0.013 | 0.359 | 0.129 |
| 10 | 15.1 | 1.926 | 1.872 | 0.014 | 0.507 | 0.273 |
| 20 | 14.5 | 1.800 | 1.569 | 0.013 | 0.508 | 0.288 |
| 21 | 14.2 | 1.872 | 1.524 | 0.014 | 0.535 | 0.286 |
| 25 | 14.6 | 1.772 | 1.300 | 0.011 | 0.547 | 0.331 |
| 30 | 14.3 | 1.737 | 1.335 | 0.011 | 0.562 | 0.344 |

(검증 mAP는 `ultralytics` 가 계산한 값이에요. 1-5의 ⚠️ 참고)

#### 해석

- `Transferred 696/708 items` 는 COCO 가중치 708개 텐서 중 696개를 그대로 옮겨 왔다는 뜻이에요. 나머지 12개는 클래스 수(80 → 4)에 묶인 마지막 분류 층(두 헤드 × 3개 층 × 가중치 · 편향)이라 새로 만들어요. 3-2에서 `torchvision` 모델의 마지막 층을 바꾼 것과 같은 일을 `ultralytics` 가 자동으로 해요.
- `parameter groups` 는 weight decay를 BatchNorm 가중치 · 편향에는 0, 합성곱 가중치에만 0.0005로 주려고 나눈 거예요.
- `cls` 손실이 첫 에폭에 19.5로 크고 빠르게 줄어요. 분류 손실을 "양성의 분류 타깃 합"으로 나누는데, 학습 초기에는 예측 박스가 정답과 잘 맞지 않아 타깃 합(IoU에 비례, 5-2의 4번)이 작아서 값이 크게 나오는 것으로 보여요. 손실 값의 크기를 다른 모델과 비교하지 마세요.
- 검증 mAP@0.5는 warm-up 동안(1 ~ 3에폭) 0.27 → 0.18로 오히려 떨어졌다가, 5에폭부터 꾸준히 올라 30에폭에 0.56이 돼요. 새로 만든 분류 층이 자리를 잡는 동안(warm-up 중에는 편향 학습률이 0.1로 커요) 흔들리는 모습으로 보여요.
- 모자이크를 끄는 21에폭부터 한 번 더 올라요(20에폭 0.51 → 30에폭 0.56, mAP 0.29 → 0.34). 실제 분포의 이미지로 마무리하는 효과예요.
- 에폭당 약 15초(검증 제외), 30에폭에 7.4분이에요. Faster R-CNN(8에폭 6.9분)과 비슷한 시간에 에폭 수로는 3.75배를 학습했어요.

**생각해 볼 질문**

1. 30에폭 대신 Faster R-CNN과 같은 8에폭으로 학습하면 어떻게 될까요? 어느 쪽이 "공정한" 비교일까요?

<details><summary>답</summary>

30에폭 학습의 기록에서 6 ~ 8에폭의 검증 mAP50은 0.31 ~ 0.45였어요. 8에폭으로 학습하면 학습률이 8에폭 안에 다 줄어들고, 모자이크도 처음부터 꺼져서(마지막 10에폭은 끄는 규칙) 이 값과 같지는 않지만, 30에폭 결과(0.56)보다는 낮을 가능성이 커요. "같은 에폭"은 데이터를 같은 횟수 보게 하지만 모델의 계산량 차이를 무시하고, "같은 시간"은 실제로 쓸 수 있는 자원을 맞추지만 장치에 따라 달라요. 정답은 없고, **무엇을 맞췄는지 밝히는 것**이 중요해요. 이 노트북은 시간을 맞췄다고 적어 두었어요.

</details>

### 5-5. NMS가 꼭 필요할까?

> 💻 **노트북**: 5-5의 코드 셀 2개 (`YOLODetector` 와 두 헤드의 검증 mAP, 점수 지도 그림 14)

같은 YOLO26 가중치로 두 헤드를 각각 써 봐요. 테스트 세트는 PART 6에서 한 번만 쓰도록 **검증 세트**로 비교해요.

- **one-to-many + NMS** (`predict(..., nms=None)`, 기본값): Faster R-CNN · RetinaNet과 같게 점수 0.05 이상, NMS IoU 0.5, 이미지당 최대 100개.
- **one-to-one, NMS 없음** (`predict(..., nms=False)`): one-to-one 헤드의 점수 상위 예측 중 0.05 이상, 최대 100개.

#### 코드 읽기

<details><summary>📝 셀 전체 코드 (줄별 주석)</summary>

```python
class YOLODetector:
    # ultralytics YOLO를 torchvision 탐지 모델처럼: [이미지 (3, H, W), 0~1] → [{"boxes", "scores", "labels"}]
    def __init__(self, weights, nms=True):
        self.yolo = YOLO(str(weights))            # 모드마다 따로 불러요 (ultralytics는 nms 설정을 예측기에 저장해 두고 재사용해요)
        self.nms = nms

    def eval(self):                               # predict()가 model.eval()을 부르니 형식만 맞춰요
        return self

    def parameters(self):                         # 6-1에서 파라미터 수를 세려고
        return self.yolo.model.parameters()

    def __call__(self, imgs):
        # float (3,H,W) [0,1] → uint8 (H,W,3) BGR numpy: ultralytics는 numpy 배열을 OpenCV처럼 BGR로 봐요
        arrs = [np.ascontiguousarray(im.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()[..., ::-1]) for im in imgs]
        kw = {"nms": None, "iou": 0.5} if self.nms else {"nms": False}       # nms=None: one-to-many 헤드 + NMS (기본값)
        res = self.yolo.predict(arrs, imgsz=YOLO_IMGSZ, conf=0.05, max_det=100, device=YOLO_DEVICE, verbose=False, **kw)
        return [{"boxes": r.boxes.xyxy.float(), "scores": r.boxes.conf.float(), "labels": r.boxes.cls.long() + 1} for r in res]  # 0..3 → 1..4


gts_val = [items[i] for i in val_idx]
yolo_modes = {"one-to-many + NMS": YOLODetector(yolo_ckpt, nms=True), "one-to-one (no NMS)": YOLODetector(yolo_ckpt, nms=False)}
val_map = {}
for name, m in yolo_modes.items():
    P = predict(m, val_idx)                       # 3-5의 predict 그대로
    ap = evaluate_map(P, gts_val, NUM_CLASSES)    # 1-5의 evaluate_map 그대로
    val_map[name] = ap.nanmean().item()
    # … 표 출력 (mAP50, mAP, 클래스별 AP50, 이미지당 예측 수)
YOLO_MODE = max(val_map, key=val_map.get)         # 검증 mAP@[.5:.95]가 높은 쪽을 PART 6의 대표로
```

</details>

**얇은 포장(adapter) 패턴.** `YOLODetector` 는 `ultralytics` 의 `predict` 를 `torchvision` 모델과 **같은 모양**으로 감싸요. `eval()` · `parameters()` · `__call__(이미지 리스트)` 만 있으면 1-5의 `evaluate_map`, 3-5의 `predict`, 6-1의 `latency_ms` 를 한 줄도 고치지 않고 세 모델에 쓸 수 있어요. 평가 코드를 하나로 유지하는 게 공정한 비교의 핵심이에요.

**두 가지 함정.**

- **BGR**: `ultralytics` 는 numpy 배열을 OpenCV 규칙인 **BGR** 순서로 봐요. 우리 이미지는 RGB라서 `[..., ::-1]` 로 채널을 뒤집어요. 빼먹으면 오류 없이 색이 바뀐 이미지로 예측해서 성능만 조용히 떨어져요. `np.ascontiguousarray` 는 뒤집은 뒤 음수 보폭이 된 배열을 연속 메모리로 복사해요.
- **예측기 재사용**: `YOLO` 객체는 처음 `predict` 할 때 예측기를 만들어 두고 재사용해요. `nms` 값이 바뀌면 다시 만들지만, `nms` 를 **아예 안 주면** 직전 설정이 남아요. 그래서 모드마다 `YOLO` 객체를 따로 만들고, NMS 모드에도 `nms=None` 을 명시해요.

#### 결과

```text
                      mAP50    mAP |   particle   scratch     stain liquid_re | 이미지당 예측 수 (점수 ≥ 0.5)
one-to-many + NMS     0.535  0.316 |      0.979     0.052     0.638     0.471 |   5.6개 (1.6개)
one-to-one (no NMS)   0.508  0.297 |      0.973     0.000     0.614     0.446 |   5.7개 (1.5개)

(검증 세트, 클래스별 값은 AP50)  →  PART 6에서 쓸 YOLO26: one-to-many + NMS
```

두 번째 셀은 두 헤드의 클래스 가지를 직접 돌려 층마다 "위치별 최고 클래스 확률" 지도를 그려요. 헤드에 들어가는 P3 · P4 · P5 특징을 `register_forward_pre_hook` 으로 가로챈 뒤, `head.cv3[k]`(one-to-many)와 `head.one2one_cv3[k]`(one-to-one)에 각각 넣어요.

```python
hook = head.register_forward_pre_hook(lambda mod, inp: feats.extend(inp[0]))     # 헤드로 들어가는 P3 · P4 · P5 특징
net(torch.nn.functional.interpolate(img[None].to(device), size=(YOLO_IMGSZ, YOLO_IMGSZ), mode="bilinear", align_corners=False))
hook.remove()
return {name: [cls(f)[0].sigmoid().amax(0).cpu() for cls, f in zip(branch, feats)]
        for name, branch in [("one-to-many", head.cv3), ("one-to-one", head.one2one_cv3)]}
```

**forward pre-hook** 은 어떤 층의 `forward` 가 불리기 직전에 그 층의 입력을 받아 보는 함수예요. 모델 코드를 고치지 않고 중간 값을 꺼낼 때 써요. 꺼낸 뒤에는 `hook.remove()` 로 꼭 떼어 내세요.

![그림 14. YOLO26 두 헤드의 점수 지도](images/detection_wafer/fig14_yolo_heads.png)

*그림 14. 위: one-to-many 헤드(+ NMS), 아래: one-to-one 헤드(NMS 없음). 왼쪽은 점수 0.5 이상 예측, 오른쪽은 층별 위치마다 최고 클래스 확률이에요.*

#### 해석

- **점수 지도**: one-to-many 헤드는 결함 하나에 여러 칸이 함께 켜져요(P3에서 0.05를 넘는 칸 51개). one-to-one 헤드는 결함마다 거의 **한 칸만** 켜지고(7개) 나머지는 꺼져 있어요. 5-2에서 설명한 "정답마다 양성 하나" 학습의 결과가 그대로 보여요.
- **이미지당 예측 수**는 one-to-many + NMS 5.6개, one-to-one 5.7개로 거의 같아요. NMS가 후처리로 하던 중복 제거를 one-to-one 헤드는 학습으로 해냈어요.
- **검증 mAP**는 NMS를 쓰는 쪽이 조금 높았어요(mAP@[.5:.95] 0.316 vs 0.297). AP50 차이는 `scratch` 에서 가장 크고(0.05 → 0.00), `stain` · `liquid_residual` 은 0.02 ~ 0.03 낮아요. 그래서 PART 6에서는 one-to-many + NMS를 YOLO26의 대표로 써요.
- one-to-one은 정확도를 조금 내주는 대신 후처리가 "점수 상위 $k$ 개 고르기"로 단순해져요. NMS는 예측 수에 따라 시간이 달라지고 병렬화가 어려워서, NMS가 느리거나 지원되지 않는 장치(일부 NPU · 모바일 가속기)에 모델을 올릴 때 이 장점이 커요.
- 검증 77장에서 0.02 차이라 우연일 수도 있어요(2-4의 ⚠️). 짧은 학습(30에폭)에서 one-to-one 쪽 손실 비중은 마지막 몇 에폭에서야 커진다(5-2의 $w_e$)는 점도 기억하세요.

**생각해 볼 질문**

1. one-to-one 헤드의 예측에도 NMS(IoU 0.5)를 한 번 더 적용하면 결과가 어떻게 바뀔까요?

<details><summary>답</summary>

one-to-one 헤드가 중복을 거의 내지 않는다면 NMS가 지울 게 별로 없어서 결과가 거의 같아야 해요. 지워지는 예측이 많다면 아직 중복을 충분히 학습하지 못했다는 신호예요. 반대로 붙어 있는 두 결함을 각각 맞힌 예측을 NMS가 하나 지워서 오히려 나빠질 수도 있어요. 과제 3에서 NMS 문턱값과 함께 실험해 보세요.

</details>

---

## PART 6. 비교 실험 (90분: 17분 · 60분: 13분)

> ⏱ **강의 팁**: 60분 진행이면 6-1 · 6-3 · 6-4를 중심으로 하고, 6-2는 그림만 보고 넘어가요. 6-5의 (심화) 두 셀은 90분 진행에서도 건너뛰고 결론 문장만 전해요.

같은 테스트 이미지 77장에서 세 모델을 비교해요. 학습 중에는 테스트 세트를 한 번도 쓰지 않았어요. YOLO26은 5-5에서 검증 세트로 고른 "one-to-many + NMS"를 써요. 세 모델 모두 점수 0.05 이상 · 클래스별 NMS IoU 0.5 · 이미지당 최대 100개라는 같은 후처리 설정이에요.

### 6-1. 정확도 · 크기 · 속도

> 💻 **노트북**: 6-1의 코드 셀 2개 (비교 표 + 학습 곡선 그림 15, IoU 기준별 AP 그림 16)

#### 추론 시간 재기

```python
@torch.no_grad()
def latency_ms(model, n=20):
    model.eval()
    x = [items[test_idx[0]]["image"].float().div(255).to(device)]   # 배치 1
    for _ in range(3):
        model(x)                       # 예열: 첫 몇 번은 메모리 할당 · 커널 선택 때문에 느려요
    sync(); t0 = time.perf_counter()
    for _ in range(n):
        model(x)
    sync()                             # GPU가 다 끝날 때까지 기다린 뒤 시계를 봐요 (0-2)
    return (time.perf_counter() - t0) / n * 1000
```

- **예열(warm-up)**: 첫 호출은 GPU 메모리 할당, 합성곱 알고리즘 선택 같은 일회성 비용이 들어서 빼요.
- **`time.perf_counter`**: 짧은 시간을 재는 데 쓰는 고해상도 시계예요.
- 재는 시간에는 **전처리와 후처리가 모두 들어가요.** `torchvision` 모델은 정규화 · 패딩 · NMS가 `forward` 안에 있고, `YOLODetector` 는 GPU 텐서를 CPU numpy로 옮기는 것부터 레터박스 · NMS까지 포함해요. 실제로 이미지 한 장을 넣고 결과를 받기까지의 시간이에요.

#### 결과

```text
                mAP50  mAP75    mAP |   particle   scratch     stain liquid_re |   params epochs train min  ms/img
Faster R-CNN    0.494  0.250  0.279 |      0.905     0.114     0.623     0.336 |    41.3M      8       6.9    67.0
RetinaNet       0.516  0.282  0.306 |      0.898     0.131     0.548     0.487 |    32.2M      8       5.6    53.5
YOLO26          0.559  0.231  0.312 |      0.952     0.198     0.649     0.438 |    10.0M     30       7.4    13.1

(클래스별 값은 AP50, mAP = mAP@[.5:.95], train min = 검증을 뺀 학습 시간, ms/img = 전처리 · 후처리를 포함한 배치 1 추론 시간, mps )
```

(ms/img는 실행할 때마다 몇 ms씩 달라요. 다시 실행한 결과는 70.6 · 56.5 · 14.6이었어요. 비율은 거의 같아요.)

![그림 15. 학습 중 검증 mAP](images/detection_wafer/fig15_val_curves.png)

*그림 15. 학습 시간(검증 제외, 분)에 따른 검증 mAP@0.5(왼쪽)와 mAP@[.5:.95](오른쪽). YOLO26의 곡선은 `ultralytics` 가 계산한 값이에요.*

#### 해석

- **전체 정확도**: 테스트 mAP@0.5는 Faster R-CNN 0.494, RetinaNet 0.516, YOLO26 0.559이고, mAP@[.5:.95]는 0.279, 0.306, 0.312예요. YOLO26이 둘 다 가장 높지만 **mAP@0.75는 가장 낮아요**(0.231). 결함을 잘 찾지만 박스를 아주 정확히 맞히는 데는 약하다는 뜻이에요 (아래 IoU 곡선).
- **검증 vs 테스트**: 그림 15의 **검증** mAP@0.5에서는 Faster R-CNN이 가장 높았어요(0.61). 77장짜리 세트 두 개에서 순위가 바뀌니, 차이가 의미 있는지는 6-5의 부트스트랩에서 확인해요.
- **클래스별 (AP@0.5)**: `particle` · `stain` · `scratch` 는 YOLO26, `liquid_residual` 은 RetinaNet(0.49)이 가장 높아요. Faster R-CNN은 `liquid_residual` 이 0.34로 낮아요. 한 가지 이유는 앵커 크기로 보여요. RetinaNet은 $P_7$ 에 한 변 645px 앵커가 있어 680×680 박스와 IoU가 0.9 가까이 되지만, Faster R-CNN의 가장 큰 정사각형 앵커(512px)는 IoU가 $(512/680)^2\approx0.57$ 이 최대예요(3-3). 앵커가 없는 YOLO26은 이런 제약이 없어요.
- **속도 · 크기**: YOLO26s는 파라미터가 10.0M으로 Faster R-CNN(41.3M)의 1/4이고, 배치 1 추론이 13 ms로 Faster R-CNN(67 ms)보다 5배, RetinaNet(54 ms)보다 4배 빨라요. 같은 1-stage인 RetinaNet과도 차이가 크니, 빠른 속도는 "1-stage라서"라기보다 **백본 · 헤드 · 입력 처리를 가볍게 설계한 덕분**이 커요. RetinaNet은 ResNet-50 위에 256채널 3×3 합성곱 4층짜리 헤드를 두 개 돌려요.
- **학습 곡선 (그림 15)**: 같은 시간 축에서 보면 YOLO26은 처음 2분 정도(약 8에폭) 낮고 흔들리다가, 그 뒤로 검증 mAP@0.5가 RetinaNet과 비슷해지고, mAP@[.5:.95]는 끝에서 Faster R-CNN과 비슷해져요. Faster R-CNN은 첫 에폭부터 높고 끝까지 검증 mAP@0.5가 가장 높아요. 시간 축으로 그리면 에폭 수가 다른 모델도 "같은 시간을 썼을 때"로 비교할 수 있어요.

> ⚠️ **주의**: 추론 시간은 장치 · 배치 크기 · 입력 크기 · 반정밀도 사용 여부에 따라 크게 달라요. 이 표는 Apple M5 Pro `mps`, 배치 1, `float32` 의 값이에요. "몇 배 빠르다"는 같은 조건에서의 비율로만 읽으세요.

#### IoU 기준을 올리면?

![그림 16. IoU 기준별 클래스 AP](images/detection_wafer/fig16_ap_vs_iou.png)

*그림 16. IoU 기준 0.5 ~ 0.95에서의 클래스별 테스트 AP. mAP@[.5:.95]는 이 곡선들의 평균이에요.*

IoU 0.75에서의 클래스별 AP는 다음과 같아요 (`ap_test[k][5]`).

| | particle | scratch | stain | liquid_residual | mAP@0.75 |
|---|---|---|---|---|---|
| Faster R-CNN | **0.484** | 0.000 | 0.195 | 0.319 | 0.250 |
| RetinaNet | 0.444 | 0.001 | 0.198 | **0.485** | **0.282** |
| YOLO26 | 0.267 | 0.013 | 0.206 | 0.438 | 0.231 |

- `particle`: IoU 0.5에서는 세 모델 모두 AP 0.9 안팎이지만 0.8에서 0.2 안팎, 0.9에서 거의 0으로 떨어져요. 1-3에서 계산한 대로, 한 변 17px 안팎의 결함은 몇 픽셀만 어긋나도 IoU가 크게 떨어져요.
- 특히 YOLO26은 IoU 0.6까지는 가장 높다가 그 뒤로 가장 빨리 떨어져요(IoU 0.75에서 0.27, Faster R-CNN 0.48). 맞힌 particle 박스(점수 $\ge s^\ast$, IoU ≥ 0.5)의 IoU 중앙값도 YOLO26 0.75, Faster R-CNN 0.79, RetinaNet 0.78이었고, IoU 0.75 이상인 비율은 44% · 64% · 65%였어요. Faster R-CNN은 가장 세밀한 $P_2$(보폭 4) 특징과 RoIAlign으로 박스를 한 번 더 다듬는 반면, YOLO26의 가장 세밀한 층은 $P_3$(보폭 8)이고 입력도 672로 조금 줄여요. 이것이 한 가지 이유로 보여요.
- `liquid_residual`: 세 곡선 모두 IoU 0.85 근처까지 거의 평평해요. 이미지 전체를 덮는 박스는 찾기만 하면 IoU가 매우 높아서, 성능이 위치 정확도가 아니라 **결함이 있는지를 맞히는 데** 달려 있어요.
- `stain`: 크기 · 모양이 다양해서 IoU 기준을 올릴수록 꾸준히 떨어지고, 높은 기준에서는 세 모델이 비슷해져요.
- `scratch`: 기준과 상관없이 낮아요. 학습 정답이 24개뿐이고, 결함 자체가 희미한 선이에요.

> 💡 **핵심**: 같은 mAP@0.5라도 **어떤 응용인지**에 따라 봐야 할 지표가 달라요. 결함의 위치 · 크기를 정밀하게 재야 하면 높은 IoU 기준의 AP를, 결함이 있는지만 알면 되면 mAP@0.5나 이미지 단위 정확도를 봐야 해요.

**생각해 볼 질문**

1. 검사 장비에서 "이 다이를 폐기할지"만 정하면 된다면, 세 모델 중 무엇을 고르고 어떤 지표로 다시 평가해야 할까요?

<details><summary>답</summary>

필요한 것은 이미지 단위의 "결함 있음 / 없음"(또는 결함 종류별 있음 / 없음)이라, 박스 위치 정확도(mAP@0.75)는 거의 중요하지 않아요. 이미지마다 "점수 $s^\ast$ 이상 예측이 하나라도 있는가"로 이진 예측을 만들고, 이미지 단위 재현율(불량을 놓치지 않는 비율)과 정밀도(멀쩡한 다이를 버리지 않는 비율)로 평가해야 해요. 처리량이 중요하면 같은 성능일 때 YOLO26의 속도가 큰 장점이에요. 다만 이 데이터는 정상 이미지가 5장뿐이라, 실제로는 정상 다이를 훨씬 많이 모아야 이 평가를 할 수 있어요.

</details>

### 6-2. 클래스별 PR 곡선 (IoU 0.5)

> 💻 **노트북**: 6-2의 코드 셀 (`pr_curve`, 그림 17)

`pr_curve` 는 1-5의 `match_image` 로 매칭한 뒤 점수 순으로 누적 재현율 · 정밀도를 돌려줘요. `average_precision` 과 같은 계산인데 포락선을 씌우지 않은 원래 곡선이에요.

![그림 17. 클래스별 PR 곡선](images/detection_wafer/fig17_pr_curves.png)

*그림 17. 클래스별 PR 곡선 (테스트, IoU 0.5). 범례의 숫자가 AP50이에요.*

#### 해석

- `particle`: 세 곡선 모두 오른쪽 위에 붙어 있어요. YOLO26은 재현율 1.0까지 정밀도 0.6 이상을 유지해요.
- `stain`: 테스트 정답이 139개라 곡선이 가장 매끄러워요. 대부분의 재현율 구간에서 YOLO26의 정밀도가 가장 높아요. 대신 YOLO26은 재현율 0.87 근처에서 곡선이 끝나요. 점수 0.05 이상인 예측을 적게 내서, 끝까지 내려가도 못 찾는 stain이 있다는 뜻이에요. Faster R-CNN · RetinaNet은 0.95 이상까지 가요.
- `liquid_residual` (정답 12개): YOLO26은 정밀도가 높지만 재현율이 0.5에서 멈춰요. 점수 0.05 이상인 liquid_residual 예측이 테스트 전체에 14개뿐이었어요(RetinaNet 688개). 1-5에서 봤듯 도달하지 못한 재현율 지점은 정밀도 0으로 세서, AP가 0.44에 머물러요.
- `scratch` (정답 9개) · `liquid_residual`: 정답이 적어서 하나를 맞힐 때마다 재현율이 한 번에 0.08 ~ 0.11씩 뛰어요. 곡선이 계단 모양이고 AP도 몇 개 예측에 크게 흔들려요. `scratch` 는 세 모델 모두 거의 배우지 못했어요.

> 💡 **핵심**: PR 곡선의 **끝점**(가장 큰 재현율)은 "점수 0.05 이상 예측을 얼마나 넓게 내는가"를 보여 줘요. 예측을 아끼는 모델(YOLO26)은 정밀도가 높지만 재현율 끝이 짧고, 예측을 넉넉히 내는 모델(RetinaNet)은 반대예요.

### 6-3. 점수 문턱값 고르기 (검증 세트) → 테스트 성능

> 💻 **노트북**: 6-3의 코드 셀 (`pooled_tp`, `prf_at`, 그림 18)

#### 왜 문턱값을 따로 고를까?

AP는 모든 문턱값을 훑어 계산한 요약이에요. 실제로 쓸 때는 문턱값 $s^\ast$ **하나**를 정해서 그 이상인 예측만 보고해야 해요. 4-5에서 봤듯 모델마다 점수 척도가 달라서(RetinaNet은 낮고 Faster R-CNN은 높아요), 같은 문턱값(예: 0.5)을 쓰면 공정하지 않아요.

모든 클래스를 합친 정밀도 · 재현율의 **조화평균**

$$
F_1=\frac{2PR}{P+R}=\Big(\frac12\Big(\frac1P+\frac1R\Big)\Big)^{-1}
$$

이 가장 큰 $s^\ast$ 를 **검증 세트**에서 고르고, 그 값을 테스트에 그대로 적용해요. 조화평균은 둘 중 작은 값에 끌려가서, 정밀도와 재현율 중 하나만 높은 문턱값을 피해요. 테스트로 고르면 테스트 성능을 부풀려요.

#### 코드 읽기

```python
def prf_at(preds, gts, thr):
    sc, tp, n_gt = pooled_tp(preds, gts)          # 모든 클래스의 (점수, TP 여부)와 전체 정답 수
    keep = sc >= thr
    TP = int(tp[keep].sum()); FP = int(keep.sum()) - TP
    P = TP / max(TP + FP, 1); R = TP / n_gt       # 예측이 하나도 없으면 P = 0 으로
    return P, R, 2 * P * R / max(P + R, 1e-12)

thr_grid = torch.linspace(0.05, 0.95, 91)          # 0.05, 0.06, …, 0.95
```

매칭(1-5)은 문턱값과 상관없이 점수 순으로 한 번만 하면 돼요. 문턱값을 올리면 점수가 낮은 예측을 빼는 것뿐이고, 남은 예측의 짝은 그대로예요(점수가 높은 예측이 먼저 짝을 골랐으니까요). 그래서 `pooled_tp` 결과를 재사용해 91개 문턱값을 빠르게 계산해요.

#### 결과

![그림 18. 문턱값별 정밀도 · 재현율 · F1](images/detection_wafer/fig18_threshold.png)

*그림 18. 검증 세트에서 문턱값별 정밀도 · 재현율 · $F_1$. 점선이 $F_1$ 이 가장 큰 $s^\ast$ 예요.*

```text
Faster R-CNN  s* = 0.83  →  테스트  precision 0.658  recall 0.543  F1 0.595
RetinaNet     s* = 0.35  →  테스트  precision 0.557  recall 0.596  F1 0.576
YOLO26        s* = 0.41  →  테스트  precision 0.752  recall 0.564  F1 0.644
```

#### 해석

- $s^\ast$ 가 0.83 · 0.35 · 0.41로 모델마다 크게 달라요. 점수 척도가 다르다는 4-5의 관찰과 맞아요.
- YOLO26의 $F_1$ 곡선은 0.25 ~ 0.45에서 거의 평평해요. 문턱값을 조금 잘못 골라도 성능이 크게 변하지 않아서 실제 운영에 유리해요. RetinaNet은 봉우리가 뾰족해요.
- 오른쪽 끝에서 정밀도가 갑자기 0으로 떨어지는 건 그 문턱값 위에 예측이 하나도 없어서예요(`max(TP + FP, 1)` 로 나눠 0이 돼요). 성능이 나빠진 게 아니에요.
- 테스트에서 YOLO26은 정밀도가 가장 높고(0.75) 재현율은 중간이라 $F_1$ 이 가장 높아요(0.644). RetinaNet은 재현율이 가장 높지만 정밀도가 가장 낮아요.

> ⚠️ **주의**: 검증 세트에서 고른 문턱값이 테스트에서도 최선이라는 보장은 없어요. 검증 77장의 $F_1$ 곡선에도 변동이 있어요. 그래도 테스트로 고르는 것보다는 정직한 추정이에요.

**생각해 볼 질문**

1. 불량을 놓치면 비용이 크고, 멀쩡한 다이를 다시 검사하는 비용은 작다면 $F_1$ 대신 무엇으로 문턱값을 골라야 할까요?

<details><summary>답</summary>

재현율에 더 큰 가중치를 주는 $F_\beta=\dfrac{(1+\beta^2)PR}{\beta^2P+R}$ ($\beta>1$, 예: $\beta=2$)를 쓰거나, "재현율 0.95 이상을 만족하는 문턱값 중 정밀도가 가장 높은 것"처럼 제약 조건으로 골라요. 더 일반적으로는 놓침 하나의 비용 $c_{FN}$ 과 오탐 하나의 비용 $c_{FP}$ 를 정해 $c_{FN}\cdot\mathrm{FN}+c_{FP}\cdot\mathrm{FP}$ 를 최소로 하는 문턱값을 검증 세트에서 찾아요.

</details>

### 6-4. 예측 결과 나란히 보기

> 💻 **노트북**: 6-4의 코드 셀 (그림 19)

각 모델의 $s^\ast$ 이상 예측만 그려요. 테스트 이미지 중 클래스가 다양한 세 장을 골랐어요.

![그림 19. 예측 결과 비교](images/detection_wafer/fig19_gallery.png)

*그림 19. 왼쪽부터 정답, Faster R-CNN($s\ge0.83$), RetinaNet($s\ge0.35$), YOLO26($s\ge0.41$).*

#### 해석

- **1행** (`image_0`: particle 3 · stain 5): 세 모델 모두 particle 3개를 찾지만 stain은 절반 넘게 놓쳐요(Faster R-CNN · RetinaNet 2개, YOLO26 1개만 찾음).
- **2행** (`image_390`: scratch 3개가 겹침 + 세로로 긴 stain): 세 모델 모두 scratch 3개와 세로로 긴 stain 2개를 놓쳐요. RetinaNet은 scratch 영역에 큰 `stain` 박스를 그리고(희미한 선 결함을 얼룩으로 봄), 이미지 전체에 가까운 stain 박스도 내서 오탐이 8개예요. 오탐은 Faster R-CNN 2개, YOLO26 1개예요.
- **3행** (`image_224`: liquid_residual + 작은 결함): RetinaNet과 YOLO26은 이미지 전체 박스로 liquid_residual을 찾았지만, Faster R-CNN은 $s^\ast$ 이상으로는 찾지 못했어요. YOLO26만 작은 particle을 찾았고, 대신 작은 stain을 놓쳤어요.
- 숫자(AP)만 보면 놓치기 쉬운 **오류의 성격**이 그림에서 보여요. RetinaNet은 넉넉히 그리고, YOLO26은 아껴 그려요. 6-3의 정밀도 · 재현율 차이가 그대로 드러나요.

### 6-5. 오류 분석: 탐지 혼동 행렬

> 💻 **노트북**: 6-5의 코드 셀 (`detection_confusion`, 그림 20), **(심화)** 크기별 재현율, **(심화)** 부트스트랩

#### 탐지용 혼동 행렬

분류의 혼동 행렬은 "정답 클래스 × 예측 클래스"예요. 탐지에서는 짝이 없는 경우가 두 가지 더 있어요.

- **오탐(FP)**: 어느 정답과도 짝지어지지 않은 예측 → 마지막 행 "배경"
- **놓침(FN)**: 어느 예측과도 짝지어지지 않은 정답 → 마지막 열 "놓침"

$s^\ast$ 이상 예측을 **클래스와 상관없이** IoU 0.5로 정답과 짝지어요(점수 순, 정답 하나에 예측 하나). 그래야 "위치는 맞혔는데 클래스를 틀린" 경우가 대각선 밖 칸으로 드러나요. 1-5의 AP 매칭은 클래스별이라 이런 경우를 FP + FN으로만 셌어요.

![그림 20. 탐지 혼동 행렬](images/detection_wafer/fig20_confusion.png)

*그림 20. 행: 정답 클래스(마지막 행 = 짝 없는 예측 = 오탐), 열: 예측 클래스(마지막 열 = 짝 없는 정답 = 놓침).*

#### 해석

- 오류 대부분은 **클래스 혼동이 아니라 놓침과 오탐**이에요. 정답 행에서 대각선 밖 숫자는 거의 다 마지막 열(놓침)에 있어요. 모델은 "무엇인지"보다 "있는지"를 더 많이 틀려요.
- `stain`: 놓침(Faster R-CNN 63 · RetinaNet 54 · YOLO26 63)과 오탐(배경 행 46 · 77 · 29)이 모두 많아요. YOLO26은 오탐이 가장 적어서 6-3의 테스트 정밀도가 가장 높아요. 오탐을 따로 확인해 보니 대부분(46개 중 41개, 77개 중 71개, 29개 중 26개)이 **정답 박스와 전혀 겹치지 않는 곳**이었어요(IoU < 0.1). 웨이퍼 표면 무늬를 얼룩으로 본 것일 수도 있고, 라벨이 빠진 얼룩일 수도 있어요. 그림 19처럼 직접 확인해 보세요. 실제 현장 데이터에서는 **라벨 품질**도 성능의 상한을 정해요.
- `scratch`: 세 모델 모두 $s^\ast$ 이상에서 scratch로 예측한 것이 하나도 없어요. scratch 예측의 최고 점수가 0.27 · 0.34 · 0.30으로 모두 $s^\ast$ 보다 낮아요. Faster R-CNN과 RetinaNet은 일부를 `stain` 으로 예측해요. 6-1의 AP50(0.11 ~ 0.20)은 낮은 점수의 예측까지 훑어서 나온 값이에요.
- `liquid_residual`: 12개 중 Faster R-CNN 1개, RetinaNet 4개, YOLO26 5개를 찾아요. Faster R-CNN은 AP50이 0.34인데도 이렇게 적은 이유는 이 클래스 예측의 점수가 대부분 $s^\ast=0.83$ 보다 낮기 때문이에요(테스트에서 0.83 이상인 liquid_residual 예측은 2개뿐이었어요). **모든 클래스에 문턱값 하나**를 쓰면 점수가 낮게 나오는 클래스가 손해를 봐요. 클래스마다 문턱값을 따로 고르면 나아질 수 있어요.

#### (심화) 결함 크기별 재현율

정답 박스를 크기 $\sqrt{wh}$ 로 나눠, 클래스가 맞고 IoU ≥ 0.5인 $s^\ast$ 이상 예측과 짝지어진 비율(재현율)을 세요.

```text
size         #GT    Faster R-CNN       RetinaNet          YOLO26
< 24px        87           0.655           0.621           0.632
24–64px       60           0.650           0.783           0.667
64–256px      26           0.192           0.192           0.154
≥ 256px       15           0.067           0.400           0.467
```

- 차이가 가장 큰 곳은 **256px 이상**(대부분 `liquid_residual`)이에요. YOLO26 0.47, RetinaNet 0.40, Faster R-CNN 0.07로, 6-1에서 본 앵커 크기 차이와 맞아요.
- 24px 미만(대부분 `particle`)에서는 세 모델이 비슷하고(0.66 · 0.62 · 0.63), 24 ~ 64px에서는 RetinaNet이 가장 높아요(0.78).
- 64 ~ 256px(큰 stain · scratch)는 세 모델 모두 0.2 아래예요. 수가 적고(26개) 모양이 다양한 구간이에요.
- 6-1의 AP는 모든 점수 문턱값을 훑어 계산하지만, 이 표는 문턱값 $s^\ast$ 하나에서의 재현율이에요. 그래서 두 결과의 순서가 다를 수 있어요.

#### (심화) 차이가 우연일까? 부트스트랩 신뢰구간

테스트 이미지가 77장뿐이라 mAP에도 표본 변동이 있어요. "같은 방식으로 뽑은 다른 77장이었다면 차이가 얼마나 달라졌을까"를 데이터만으로 흉내 내는 방법이 **부트스트랩**이에요.

1. 테스트 이미지 77장에서 77장을 **복원추출**해요(같은 이미지가 여러 번 뽑힐 수 있어요).
2. 그 재표본에서 세 모델의 mAP@0.5를 계산해 차이를 기록해요.
3. 1 ~ 2를 1,000번 반복하고, 차이의 2.5% · 97.5% 분위수를 95% 구간으로 써요(백분위수 부트스트랩).

**짝지은 재표본**: 같은 재표본을 세 모델에 함께 써요. "어려운 이미지가 많이 뽑힌 재표본"에서는 세 모델이 함께 낮아지니, 차이를 볼 때 이미지 난이도의 변동이 상당 부분 상쇄돼요. 모델마다 따로 뽑으면 구간이 불필요하게 넓어져요.

**계산을 줄이는 요령**: 재표본마다 매칭을 다시 하면 느려요. 매칭은 이미지 안에서만 일어나니까, 이미지 · 클래스마다 (TP 여부, 점수, 정답 수)를 한 번 계산해 두고(`per_image_cache`), 재표본에서는 뽑힌 이미지의 결과를 이어 붙여 AP만 다시 계산해요. 같은 이미지가 두 번 뽑히면 그 예측과 정답이 두 번 들어가요.

```text
mAP50 차이 (Faster R-CNN − RetinaNet) = -0.021,  부트스트랩 95% 구간 [-0.079, +0.099]
mAP50 차이 (Faster R-CNN − YOLO26) = -0.065,  부트스트랩 95% 구간 [-0.144, +0.055]
mAP50 차이 (RetinaNet − YOLO26) = -0.044,  부트스트랩 95% 구간 [-0.162, +0.046]
```

![그림 21. 부트스트랩 분포](images/detection_wafer/fig21_bootstrap.png)

*그림 21. 짝지은 부트스트랩 1,000번에서 얻은 mAP@0.5 차이의 분포.*

#### 해석

- **세 구간 모두 0을 포함해요.** YOLO26이 테스트 mAP@0.5가 가장 높았지만, 테스트 77장으로는 세 모델의 전체 성능 차이를 가릴 수 없어요. 검증 세트에서 순위가 달랐던 것(6-1)과도 맞아요.
- 구간의 폭이 0.18 ~ 0.21로 넓어요. 클래스 4개 중 `scratch`(정답 9개) · `liquid_residual`(12개)의 AP가 이미지 몇 장에 크게 흔들리고, mAP는 이 넷의 단순 평균이라 그 변동이 그대로 들어와요.
- 이 구간은 **테스트 표본의 변동**만 반영해요. 학습을 다시 할 때의 변동(초기화 · 데이터 순서 · 장치)은 들어 있지 않아요. "어느 모델이 더 좋다"고 말하려면 테스트 데이터를 늘리거나, 시드와 분할을 바꿔 여러 번 학습해서 비교해야 해요.

> 💡 **핵심**: 이 데이터에서 분명한 차이는 전체 정확도가 아니라 **크기 · 속도**(YOLO26이 4 ~ 5배 빠름)와 **클래스 · 크기별 강약**(큰 결함은 앵커가 큰 RetinaNet · 앵커 없는 YOLO26, 정밀한 작은 박스는 Faster R-CNN)이에요.

**생각해 볼 질문**

1. 부트스트랩 구간이 0을 포함하면 "세 모델의 성능이 같다"고 결론 내려도 될까요?

<details><summary>답</summary>

아니에요. "차이가 없다는 증거"가 아니라 "이 데이터로는 차이를 확인할 수 없다"는 뜻이에요. 구간이 −0.14 ~ +0.06이면 YOLO26이 0.14만큼 좋을 수도, 0.06만큼 나쁠 수도 있어요. 실제 차이가 0.05라도 테스트 77장으로는 감지하기 어려워요. 결론을 내려면 표본을 늘려 구간을 좁혀야 해요.

</details>

---

## PART 7. 정리 (90분: 5분 · 60분: 3분)

### 7-1. 개념 정리

> 💻 **노트북**: PART 7의 정리 표

| | 2-stage (Faster R-CNN) | 1-stage (RetinaNet) | 1-stage (YOLO26) |
|---|---|---|---|
| 아이디어 | 후보를 먼저 줄이고(RPN), 후보마다 정밀하게 분류 · 보정 | 모든 앵커를 한 번에 분류 · 보정 | 위치마다 박스 하나, 물체마다 예측 하나만 남도록 학습 |
| 예측 단위 | 앵커 → 제안 영역 | 앵커 (위치마다 9개) | 위치 (앵커 없음) |
| 박스 표현 | 앵커 변환 $\mathbf t$ | 앵커 변환 $\mathbf t$ | 네 변까지 거리 $(l,t,r,b)$ |
| 라벨 할당 | 앵커 IoU (0.7 / 0.3) + 표본추출 | 앵커 IoU (0.5 / 0.4) + Focal Loss | 예측 품질을 보는 TAL (상위 10개 / 1개) |
| 중복 제거 | NMS | NMS | NMS, 또는 one-to-one 헤드로 생략 |
| 이 문서의 실행 결과 (테스트) | mAP@0.5 0.49 · mAP 0.28 · 학습 6.9분(8에폭) · 67 ms/장 | mAP@0.5 0.52 · mAP 0.31 · 학습 5.6분(8에폭) · 54 ms/장 | mAP@0.5 0.56 · mAP 0.31 · 학습 7.4분(30에폭) · 13 ms/장 |
| 장점 | 작은 · 겹친 물체의 위치를 RoIAlign으로 다시 다듬음 | 구조가 단순하고 후처리 외에 단계가 하나 | 가볍고 빠름, 학습 레시피(증강 · EMA 등)가 잘 갖춰짐 |
| 단점 | 단계가 둘이라 느릴 수 있음, 하이퍼파라미터가 많음 | 수만 개 앵커의 불균형을 손실로만 다룸 | 내부가 라이브러리에 감춰져 있어 바꾸기 어려움 |

**공통 개념**: 박스 회귀(앵커 변환 또는 거리), IoU 매칭과 라벨 할당, NMS, COCO mAP, 사전학습 + 미세조정.

**꼭 가져갈 다섯 가지**

1. **IoU는 척도 불변**이라 작은 물체는 몇 픽셀의 오차로도 못 찾은 것이 돼요 (1-3, 6-1). 평가 기준(IoU 0.5 vs 0.75)이 결론을 바꿔요.
2. 탐지 모델의 차이는 대부분 **"누가 양성인가"(라벨 할당)** 에서 나와요. 앵커 IoU(3-3, 4-2)와 예측 품질(5-2)은 작은 물체와 가는 물체에서 전혀 다른 양성을 골라요 (그림 13).
3. **극단적인 불균형**(음성 : 양성 ≈ 3,500 : 1)은 표본추출(2-stage) 또는 Focal Loss + 편향 초기화(1-stage)로 다뤄요 (3-4, 4-3).
4. **NMS는 학습으로 대신할 수 있어요.** 정답마다 양성 하나만 두는 one-to-one 학습은 물체마다 거의 한 칸만 켜지게 만들어요 (5-5).
5. **비교는 같은 자로, 결론은 불확실성과 함께.** 같은 분할 · 같은 평가 코드로 재고, 문턱값은 검증 세트로 고르고, 차이는 부트스트랩 구간으로 확인해요. 이 데이터에서 분명한 차이는 정확도보다 속도와 클래스 · 크기별 강약이에요 (PART 6).

### 7-2. 이 실험의 한계

- 이미지 500장, 테스트 77장이라 클래스별 AP의 표본 변동이 커요 (6-5 부트스트랩). 검증 세트도 77장이라 설정 선택(5-5의 헤드, 6-3의 문턱값)에도 변동이 있어요.
- 클래스 번호 ↔ 이름 대응은 데이터셋 페이지 순서와 그림으로 추정했어요 (2-1).
- `liquid_residual` 은 대부분 이미지 전체를 덮는 박스라서, 사실상 이미지 단위 분류 문제에 가까워요 (2-3).
- 정상 이미지가 5장뿐이라 "결함이 없는 다이를 멀쩡하다고 판정하는 능력"은 거의 평가하지 못해요.
- 학습을 짧게 했고(8에폭 / 30에폭), 하이퍼파라미터는 각 라이브러리의 참조 설정을 거의 그대로 썼어요. 시드를 바꿔 여러 번 학습하지 않아서, 학습 자체의 변동은 모르는 상태예요.
- YOLO26은 학습 방법(옵티마이저 · 증강 · 에폭)이 다른 두 모델과 달라요. 그래서 YOLO26과의 차이는 **구조 + 학습 방법**을 함께 비교한 결과예요. 학습 시간을 비슷하게 맞췄어요 (5-4).

### 7-3. 과제

> ⚠️ **주의 (모든 과제 공통)**: `fit_or_load` · `fit_or_load_yolo` 는 `checkpoints/` 에 같은 이름의 가중치가 있으면 **학습하지 않고 불러와요.** 설정을 바꿔 실험할 때는 체크포인트 이름을 바꾸거나 `RETRAIN = True` 로 두세요. 특히 앵커 크기 · $\gamma$ 처럼 가중치 모양이 바뀌지 않는 변경은 예전 가중치가 오류 없이 불러와져서, 실험한 줄 알았는데 아무것도 바뀌지 않는 일이 생겨요.

**1. 작은 앵커**

Faster R-CNN의 앵커를 한 단계씩 작게 바꾸고, 3-3의 최고 IoU 분포와 `particle` 의 AP(특히 IoU 0.75)가 어떻게 바뀌는지 보세요.

<details><summary>힌트</summary>

```python
from torchvision.models.detection.anchor_utils import AnchorGenerator
ag = AnchorGenerator(sizes=((16,), (32,), (64,), (128,), (256,)), aspect_ratios=((0.5, 1.0, 2.0),) * 5)
model = detection.fasterrcnn_resnet50_fpn(weights=detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
                                          rpn_anchor_generator=ag, min_size=680, max_size=680)
model.roi_heads.box_predictor = FastRCNNPredictor(1024, NUM_CLASSES + 1)
```

- RPN 헤드의 출력 개수(위치마다 3개)가 그대로라 사전학습 가중치를 그대로 쓸 수 있어요. 다만 RPN은 "32px 앵커 기준의 보정"을 배운 상태라 새 앵커에 다시 적응해야 해요.
- `best_anchor_iou(anchors_of(model, model.rpn.anchor_generator)[0], train_idx)` 로 그림 7을 다시 그려 보세요. `particle` 의 최고 IoU 중앙값이 0.25에서 얼마로 오르나요?
- 가장 큰 앵커가 512 → 256px로 줄어서 `liquid_residual` 과의 최고 IoU는 $(256/680)^2\approx0.14$ 로 떨어져요. 큰 결함의 AP는 어떻게 되나요? 크기를 줄이는 대신 층마다 크기를 2개씩 두는 방법(`sizes=((16, 32), (32, 64), …)`)은 어떨까요? 이 경우 위치마다 앵커가 6개가 되어 RPN 헤드를 새로 만들어야 해요.

</details>

**2. YOLO 크기**

`YOLO_WEIGHTS` 를 `yolo26n.pt` · `yolo26m.pt` 로 바꿔 학습하고, 파라미터 수 · 학습 시간 · 추론 시간 · mAP를 표로 정리하세요. 정확도와 속도의 균형이 어떻게 바뀌나요?

<details><summary>힌트</summary>

```python
YOLO_WEIGHTS = CKPT_DIR / "yolo26n.pt"          # 내려받을 이름 그대로
yolo_ckpt, hist_yolo = fit_or_load_yolo(name="yolo26n_wafer")   # 저장 이름을 바꿔야 s 모델을 불러오지 않아요
```

- 설정 파일 기준 크기(COCO 80클래스): n 2.6M 파라미터 · 6.1 GFLOPs, s 10.0M · 22.8 GFLOPs, m 21.9M · 75.4 GFLOPs.
- 학습 시간을 맞추려면 에폭 수도 함께 바꿔야 할까요? 5-4의 "무엇을 맞췄는지 밝히기"를 기억하세요.
- 5-5의 `YOLODetector` 와 6-1의 표 코드를 그대로 쓰면 돼요 (`models` 에 모델을 하나 더 넣으세요).

</details>

**3. NMS 문턱값**

5-5의 `YOLODetector` 에서 NMS IoU를 0.3 · 0.5 · 0.7로 바꾸고, one-to-one(NMS 없음)과 검증 mAP · 이미지당 예측 수를 비교하세요. 붙어 있는 `stain` 결함에는 어떤 영향이 있나요?

<details><summary>힌트</summary>

`__init__` 에 `iou=0.5` 인자를 더하고 `kw = {"nms": None, "iou": self.iou}` 로 바꾸세요. 모드 · 문턱값마다 `YOLODetector` 를 따로 만들면 돼요. one-to-one 예측에 1-4의 `nms` 를 클래스별로 한 번 더 적용해 보는 것도 좋아요(5-5의 질문). 문턱값은 **검증 세트**에서 비교하세요.

</details>

**4. 입력 해상도**

입력을 1024로 키우면 작은 결함의 AP와 학습 시간이 어떻게 바뀌는지 표로 정리하세요. 1-3의 IoU 식과 연결해 설명해 보세요.

<details><summary>힌트</summary>

- `torchvision`: `fit_or_load` 안의 `build_model(name)` 을 `build_model(name, image_size=1024)` 로 바꾸고 체크포인트 이름도 바꾸세요. 모델이 안에서 680 → 1024로 키워요(박스도 함께 키우고, 예측은 다시 원래 좌표로 돌려줘요).
- `ultralytics`: `YOLO_IMGSZ = 1024` (32의 배수여야 해요).
- 확대하면 17px `particle` 이 약 26px가 돼요. 1-3의 식에서 같은 **원본 픽셀** 오차의 영향은 그대로지만, 특징 지도의 한 칸이 원본에서 더 작은 영역을 맡아 위치를 더 정밀하게 볼 수 있어요. 앵커 기반 모델에서는 32px 앵커와의 IoU도 올라가요. 계산량은 약 $(1024/680)^2\approx2.3$ 배예요.

</details>

**5. Focal Loss의 $\gamma$**

`torchvision` 의 RetinaNet은 `RetinaNetClassificationHead.compute_loss` 안에서 `sigmoid_focal_loss` 를 기본값($\gamma=2,\ \alpha=0.25$)으로 불러서 $\gamma$ 를 바꾸는 인자가 없어요. 이 메서드를 상속해 고쳐 쓰고, $\gamma\in\lbrace0,1,2,5\rbrace$ 로 학습해 mAP를 비교하세요 ($\gamma=0$ 은 $\alpha$ 로 가중한 교차 엔트로피예요).

<details><summary>힌트</summary>

```python
from torchvision.models.detection.retinanet import RetinaNetClassificationHead

class GammaClsHead(RetinaNetClassificationHead):
    gamma = 2.0
    def compute_loss(self, targets, head_outputs, matched_idxs):     # torchvision 코드에서 gamma 만 바꿨어요
        losses = []
        for t, logits, m in zip(targets, head_outputs["cls_logits"], matched_idxs):
            fg = m >= 0                                                # 양성 앵커
            target = torch.zeros_like(logits)
            target[fg, t["labels"][m[fg]]] = 1.0
            valid = m != self.BETWEEN_THRESHOLDS                       # 무시 앵커(IoU 0.4 ~ 0.5) 제외
            loss = sigmoid_focal_loss(logits[valid], target[valid], alpha=0.25, gamma=self.gamma, reduction="sum")
            losses.append(loss / max(1, int(fg.sum())))
        return sum(losses) / len(targets)

model = build_model("retinanet")
model.head.classification_head.__class__ = GammaClsHead    # 이미 만든 헤드 객체의 클래스만 바꿔요 (가중치는 그대로)
model.head.classification_head.gamma = 0.0
```

- `__class__` 를 바꾸면 새 메서드를 쓰면서 가중치 · 초기화(편향 $-4.595$)는 그대로 유지돼요.
- $\gamma=0$ 에서는 4-3의 표처럼 초기 손실의 대부분이 음성에서 나와요. 학습이 시작되긴 하나요? 손실 값의 크기도 $\gamma$ 마다 달라서, 학습률을 그대로 두면 공정한 비교가 아닐 수 있어요.

</details>

### 7-4. 참고 자료

- S. Ren, K. He, R. Girshick, J. Sun, "Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks," *NeurIPS*, 2015.
- T.-Y. Lin, P. Dollár, R. Girshick, K. He, B. Hariharan, S. Belongie, "Feature Pyramid Networks for Object Detection," *CVPR*, 2017.
- T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, "Focal Loss for Dense Object Detection," *ICCV*, 2017. (RetinaNet)
- K. He, G. Gkioxari, P. Dollár, R. Girshick, "Mask R-CNN," *ICCV*, 2017. (RoIAlign)
- J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection," *CVPR*, 2016.
- S. Liu, L. Qi, H. Qin, J. Shi, J. Jia, "Path Aggregation Network for Instance Segmentation," *CVPR*, 2018. (PAN)
- C. Feng, Y. Zhong, Y. Gao, M. R. Scott, W. Huang, "TOOD: Task-aligned One-stage Object Detection," *ICCV*, 2021. (TAL)
- A. Wang, H. Chen, L. Liu, K. Chen, Z. Lin, J. Han, G. Ding, "YOLOv10: Real-Time End-to-End Object Detection," *NeurIPS*, 2024. (one-to-many + one-to-one 이중 할당)
- Z. Zheng, P. Wang, W. Liu, J. Li, R. Ye, D. Ren, "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression," *AAAI*, 2020. (CIoU)
- Ultralytics YOLO26 문서: https://docs.ultralytics.com/models/yolo26/ (코드 · 가중치 AGPL-3.0)
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," *ECCV*, 2014. (mAP@[.5:.95])
- M. Li, "Wafer Surface Defect," IEEE DataPort, 2024. doi: [10.21227/7x9f-zt52](https://doi.org/10.21227/7x9f-zt52) (CC BY 4.0)
- PyTorch 문서: [`torchvision.models.detection`](https://pytorch.org/vision/stable/models.html#object-detection-instance-segmentation-and-person-keypoint-detection), [`torchvision.ops`](https://pytorch.org/vision/stable/ops.html)

---

## 부록. 수업 준비 체크리스트

### 수업 전

- [ ] Google Drive의 **내 드라이브** 맨 위에 `my dataset.zip`(85.6MB)을 올려 두기 (0-3)
- [ ] Colab 배지로 노트북을 열고 **런타임 → 런타임 유형 변경 → T4 GPU** 선택
- [ ] 처음부터 끝까지 한 번 실행해서 학습 시간과 결과 확인 (세 모델 학습에 모두 20 ~ 30분 예상)
- [ ] 수업 중 학습을 건너뛰려면, 3-5의 `CKPT_DIR` 를 Drive 경로(예: `Path("/content/drive/MyDrive/od_checkpoints")`)로 바꿔 실행해 두기. 다음 세션에서 같은 경로를 쓰면 학습 셀이 가중치를 불러와요 (`checkpoints/` 전체 약 360MB)
- [ ] 학생들에게 Colab 링크를 공유하고, 고친 내용을 남기려면 **파일 → Drive에 사본 저장**을 하라고 안내하기. 데이터 압축 파일도 각자 Drive에 올리게 하거나 공유 폴더 경로를 알려 주기

### 수업 시작 직후

- [ ] 0-1 → 0-2 → 0-3 실행 (0-1에서 `ultralytics` 설치, 0-3에서 Drive 권한 창)
- [ ] 0-2의 출력에서 `device cuda` 인지, 경고가 없는지 확인
- [ ] 체크포인트가 없다면 PART 2까지 실행한 뒤 3-5의 학습 셀을 먼저 실행해 두고 설명을 이어가기 (4-4, 5-4도 같은 방식)

### 셀별 진행

건너뛴 셀에서 만든 변수는 뒤에서 쓰지 않아요. 아래 표에 없는 셀은 모두 위에서부터 순서대로 실행해요.

| 위치 | 내용 | 90분 진행 | 60분 진행 |
|---|---|---|---|
| 1-5 | 손 계산 확인 셀 | 실행 | 건너뜀 (AP 식의 의미만) |
| 1-5 (심화) | pycocotools 비교 | 건너뜀 | 건너뜀 |
| 3-3 | 앵커 매칭 분석 (그림 7) | 실행 | 건너뜀 (그림 13에서 설명) |
| 4-2 | 불균형 계산 | 실행 | **실행** (4-3이 `neg` 를 써요) |
| 6-2 | PR 곡선 (그림 17) | 실행 · 설명 | 실행하고 그림만 |
| 6-5 (심화) | 크기별 재현율, 부트스트랩 (그림 21) | 건너뜀 | 건너뜀 |

### 실행 시간과 메모리

- 이 문서의 실행(Apple M5 Pro `mps`)에서 학습 시간(검증 제외): Faster R-CNN 에폭당 52초(8에폭 6.9분), RetinaNet 42초(5.6분), YOLO26 14.8초(30에폭 7.4분). 에폭마다 검증도 해서 실제 셀 시간은 조금 더 걸려요.
- 세 체크포인트가 모두 있으면 노트북 전체가 약 40초에 끝나요.
- Colab T4에서는 이 문서를 만들 때 재 보지 않았어요. 모델마다 5 ~ 10분 정도로 예상해요. 처음 실행에서 꼭 확인하세요.
- CPU만 있으면 학습을 40장 · 1에폭으로 줄여서 흐름만 확인해요 (이 문서를 만들 때 CPU 실행은 노트북 전체 약 5분). 이때 정확도는 의미가 없어요.
- 메모리: 이미지 500장을 `uint8` 로 올려 약 700MB예요. 디스크: `checkpoints/` 약 360MB, `torchvision` COCO 가중치 캐시 약 290MB.

### 자주 나오는 질문

- **"`Note: you may need to restart the kernel ...` 이 떴어요."** `%pip` 이 항상 출력하는 안내예요. 이미 불러온 패키지를 새 버전으로 바꿨을 때만 재시작하세요 (0-1).
- **"0-2에서 `ultralytics 8.4.142 이상이 필요해요` 경고가 나와요."** 0-1 셀이 `ultralytics>=8.4.142` 를 설치해요. 그래도 경고가 나오면 `%pip install -U ultralytics` 후 커널을 다시 시작하세요. 이전 버전은 `predict(nms=False)` 의 뜻이 달라 5-5의 비교가 틀려져요.
- **"Mac에서 Faster R-CNN 학습이 첫 배치에서 멈춰요."** torch 2.15 미만의 `mps` 에서 확인된 문제예요. `torch` 를 최신으로 올리세요 (0-2).
- **"Colab에서 `FileNotFoundError: …/MyDrive/my dataset.zip`."** 압축 파일이 내 드라이브 맨 위에 그 이름으로 있는지 확인하고, 다르면 `DRIVE_ZIP` 경로를 고치세요 (0-3).
- **"설정을 바꿨는데 결과가 똑같아요."** `checkpoints/` 의 예전 가중치를 불러온 거예요. 체크포인트 이름을 바꾸거나 `RETRAIN = True` 로 두세요 (7-3의 ⚠️).
- **"YOLO26 학습이 끝나고 `best.pt` 로 검증 결과가 또 나와요. 어느 걸 쓰나요?"** 이 노트북은 다른 모델과 같게 `last.pt`(마지막 에폭)를 `checkpoints/yolo26s_wafer.pt` 로 복사해 써요 (5-4).
- **"`ultralytics` 가 출력한 mAP와 6-1 표의 YOLO26 mAP가 달라요."** 평가 설정(점수 0.001 이상, NMS IoU 0.7, 최대 300개)과 매칭 구현이 달라요. 모델 비교는 우리 `evaluate_map` 의 값으로 하세요 (1-5).
- **"`Transferred 696/708 items` 는 뭔가요?"** COCO 가중치에서 클래스 수와 상관없는 696개 텐서를 옮겨 왔다는 뜻이에요. 나머지 12개(클래스 수에 묶인 마지막 분류 층)는 새로 만들어요 (5-4).
- **"Windows에서 5-3이 느려요."** 심볼릭 링크를 만들 권한이 없으면 이미지를 복사해요(약 690MB). 개발자 모드를 켜면 링크를 만들 수 있어요.
- **"결과 숫자가 문서와 달라요."** 장치 · 라이브러리 버전 · 난수에 따라 학습 결과가 달라져요. 특히 GPU 학습은 실행할 때마다 조금씩 달라요. 추론 시간은 장치마다 크게 달라요. 결론(특히 6-5의 "차이를 가릴 수 없다")이 바뀌는지를 보세요.
- **"`ultralytics` 를 불러오니 텐서 출력 모양이 바뀌었어요."** `ultralytics` 는 불러올 때 `torch` · `numpy` 의 출력 옵션 같은 전역 설정을 바꿔요. 그래서 PART 5에서야 불러와요 (0-2).
- **"클래스 이름이 맞나요?"** 데이터셋에 이름 파일이 없어서 데이터셋 페이지의 순서와 그림으로 추정했어요 (2-1).
