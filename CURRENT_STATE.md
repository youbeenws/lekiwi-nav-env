# LeKiwi VIVA 프로젝트 — 현재 상태 전체 문서 (2026-12-10 기준)

> **이 문서의 목적**: 이 프로젝트를 이어서 디벨롭하기 위해 다른 대화창(다른 에이전트)과 논의할 때 쓰는 "현재 상태" 단일 문서다. 요약이 아니라 구체값(경로·차원·하이퍼파라미터·체크포인트·명령·불일치)까지 담았다.
>
> **출처와 검증 수준**: Notion 매뉴얼 3개(①「Lekiwi 환경 구축 및 원격조종 물체 스폰 매뉴얼」 ②「Skill wise expert bases data generation」 ③「VIVA : VLM instructed VLA Architecture」)를 전부 읽고, 매뉴얼에 붙은 코드 블록을 이 PC의 실제 파일과 하나씩 diff 했다. 체크포인트는 전부 `torch.load` / safetensors 헤더로 직접 열어 확인했다. 결과 수치는 포스터 PDF와 Notion「한양대 면접」 페이지에서 가져왔다.
> - **[검증]** = 이번 세션에 실제 파일·코드·체크포인트를 열어 확인한 값
> - **[매뉴얼]** = 매뉴얼 기재값 (코드와 대조해 다르면 §19에 기록)
> - **[포스터]/[면접]** = 포스터 PDF / Notion 면접 준비 페이지 기재값 (재현 로그는 레포에 없음)
>
> 레포: `~/IsaacLab/scripts/lekiwi_nav_env` (branch `stage1_server`, 마지막 커밋 `ca4d732` 2026-07-01). 이 PC = 데스크탑(RTX, Isaac Sim 클라이언트). A100 서버는 2026-07-01 반납, 서버 전용 자산은 로컬로 백업 완료.

---

## 목차
1. 한눈에 보는 현재 상태
2. 연구 목표 · 결과 · 해석
3. 전체 시스템 구조 (머신 · 역할 · 포트)
4. 실물 로봇 · 텔레옵 체인 (매뉴얼 ①)
5. Isaac Sim 로봇 USD · 카메라 · 물체 파이프라인 (매뉴얼 ①)
6. 소프트웨어 환경
7. 시뮬레이션 환경 클래스 구조 (공통)
8. 스킬별 상세 (S1 Navigate / S2 Approach&Lift / S3 Carry / S4 Approach&Place)
9. BC — Diffusion Policy 상세
10. RL — Residual PPO (ResiP) 상세
11. VLA 학습 데이터 생성 (record_teleop_scene)
12. 데이터셋 빌드 (lekiwi_viva_v5)
13. VLA 파인튜닝 (Pi0.5: viva / only_vla)
14. VIVA 런타임 (run_full_task · orchestrator · prompts · VLA 서버)
15. 비교군: only_vla · eval_vlm_rl (VLM + RL expert)
16. 평가 채점 방식 (★ 비교 시 반드시 읽을 것)
17. 자산 인벤토리 (경로 · 크기 · 검증 결과)
18. 환경변수 · 레포 파일 맵
19. 확인된 불일치 · 잠재 버그 목록
20. 한계 · 미완료 항목
21. 다음 단계: 기존 계획 (VIVA-Mem 명세 v3.1 등) 과 코드 현실의 간극
22. 지금 이 PC에서 바로 돌리는 법
23. 참고 문서 위치

---

## 1. 한눈에 보는 현재 상태

| 영역 | 상태 |
|---|---|
| 4-skill RL expert (BC + ResiP) | **완료**. S1 Navigate / S2 Approach&Lift / S3 Carry / S4 Approach&Place 모두 배포 체크포인트가 로컬에 있고, 로드 확인 완료 [검증] |
| VLA 학습 데이터 (lekiwi_viva_v5) | **S1·S2·S3만 있음**. 978 ep / 181,259 frames / 13 task. **S4(place) 데이터는 0** [검증] |
| VLA 파인튜닝 (Pi0.5) | viva용 250K step ckpt, only_vla(end-to-end)용 64K step ckpt가 로컬에 있음. 무결성 확인 완료(813 tensors) [검증] |
| VIVA 런타임 | 동작함. Qwen3-VL-8B(vLLM :8000) + Pi0.5(:8002) + Isaac Sim. **기본값 `stop_at_carry=True`라 S4는 실행하지 않고 carry 단계에서 끝낸다** [검증] |
| 결과 (50 trials × 3 난이도) | VIVA 38/28/18%, VLM+RL expert 62/48/44%, Only-VLA 2/6/0% (Easy/Middle/Hard) [포스터] — 단 세 방법의 성공 정의가 코드상 서로 다름(§16) |
| 탐색 메모리 | 코드에서 **비활성/제거**됨 (2026-04-17). `--memory_*` 플래그는 남아 있지만 `--memory_log`를 주면 크래시(§19) |
| 실로봇 Sim2Real | **미검증** |
| 서버 | A100 반납(2026-07-01). 이 PC에는 `vllm`·`lerobotpi0v2` conda env와 `pi05_base`가 **없음** → VIVA 실행·VLA 학습을 하려면 GPU 서버를 다시 확보해야 함 |
| 다음 계획 문서 | `~/Downloads/VIVA_MEM_SPEC_v3.md` (VIVA-Mem 졸업논문 명세 v3.1, 2026-09-23). **구현은 시작되지 않음**(`viva_memory/` 디렉터리 없음, 해당 브랜치 없음) |

---

## 2. 연구 목표 · 결과 · 해석

### 2.1 문제 정의 [포스터]
- 목표 명령 예: "약병을 찾아서 빨간 컵 옆에 놔" / `"find the medicine bottle and place it next to the red cup"`.
- 이 명령은 실제로 4단계 long-horizon task다: Navigate(탐색) → Approach & Lift(접근·파지·들기) → Carry(든 채로 dest 탐색·이동) → Approach & Place(dest 옆에 놓기).
- 단일 VLA의 한계 (포스터 인용):
  - 언어보다 시각 단서에 의존한다. Target을 바꾸면 성공률이 ≈0% [LIBERO-Plus '25].
  - Long-horizon에서 오차가 누적되고 문맥을 잃는다. 복합 skill task 성공률 2~28% [LiLo-VLA '26].
  - 태스크당 텔레옵 데모가 100~300건 필요하다 [OpenVLA '24].
- 제안:
  1. **VIVA (VLM-Instructed VLA)**: "생각은 VLM, 행동은 VLA". VLM(Qwen3-VL-8B)이 명령을 skill 단위로 분해하고, 장면을 해석해 skill 전환과 지시문을 비동기로 갱신한다. VLA(π0.5)는 지시문·이미지·9D state로 action chunk를 동기 생성한다.
  2. **Skill-wise Expert 데이터 생성**: 스킬당 10~20개 텔레옵 → Diffusion Policy BC(성공률 5~20%) → Residual RL(60~80%) → expert를 시뮬레이터에서 rollout해 VLA 학습 데이터를 자동 수집한다.

### 2.2 실험 설정 [포스터]
- Isaac Sim의 LeKiwi, MolmoSpaces(ProcTHOR) **scene 1302**.
- 난이도:
  - **Easy**: target이 장애물 없는 같은 방에 있음.
  - **Middle**: target이 장애물 있는 같은 방에 있음.
  - **Hard**: target이 서로 다른 방에 있음.
  - 코드 help 기준 방 배정 [검증]: easy=room9, middle=room4, hard=room6(로봇)+room3(물체).
- 난이도당 50 trials.
- source 물체 = 약병(Google Scanned Objects `5_HTP`, scale 0.7), dest = 컵(`ACE_Coffee_Mug_Kristen_16_oz_cup`, scale 0.56). 이 스케일은 세 파이프라인(VIVA/only-VLA/VLM+RL)에 공통이다 [검증 run_only_vla.py 주석].

### 2.3 결과 [포스터]

| 방법 | Easy | Middle | Hard |
|---|---|---|---|
| Only VLA (end-to-end 파인튜닝) | 2% | 6% | 0% |
| VLM + RL Expert (`eval_vlm_rl`) | 62% | 48% | 44% |
| **VIVA** (VLM + VLA) | **38%** | **28%** | **18%** |

- (VLM+RL의 62/48/44는 포스터 그래프 텍스트에서 추출해 E/M/H 순으로 해석한 값이다. VIVA 38/28/18과 Only-VLA 2/6/0은 VIVA-Mem 명세에도 같은 값이 적혀 있다.)
- 데이터 수집 시간 [포스터]:

  | 에피소드 수 | Manual Teleop | Expert Rollout |
  |---|---|---|
  | 50 ep | 4.2h | 5.1h |
  | 100 ep | 8.3h | 10.2h |
  | 200 ep | – | 20.2h |

  - Rollout이 약 22% 더 길다. 성공 에피소드만 저장해서 재시도 시간이 붙기 때문이다(expert 성공률 60~80%).
  - 대신 사람 노동 시간이 거의 0이고, 규모가 커질수록 격차가 벌어진다는 주장이다.

### 2.4 결과 해석 (포스터 + 면접 준비 페이지)
- **Only-VLA가 0에 가까운 이유**:
  - target(약병)이 아니라 시야에서 가까운 물체로 가서 집으려 한다.
  - Easy(2%) < Middle(6%) 역전: 공간이 넓어 target이 초기 시야에 없으면, 긴 탐색 중 지시문 context를 잃는다.
- **VLM+RL > VIVA인 이유 (가설, 검증 안 됨)**:
  1. Multi-skill 파인튜닝에서 action 분포가 다른 skill들(이동 위주 vs 팔 정밀)을 하나의 정책으로 학습해 gradient 간섭이 생겼고, Lift/Place 정밀 제어가 덜 수렴했다(포스터의 주장). 실패는 이동보다 집기·놓기 단계에서 주로 났다[면접].
  2. RL expert는 스킬별 20~55D 시뮬레이터 내부 상태(object pose·orientation·contact force 등)를 쓰고, VIVA는 이미지 + 9D state만 쓴다.
  - 면접 페이지의 결론: RL expert 결과는 baseline이라기보다 **VLA가 모방한 teacher의 성능 = 모방으로 도달할 수 있는 상한**으로 읽어야 한다. 정확한 원인은 "아직 검증하지 못했다"(학습 부족인지 skill 간섭인지 미분리).
- **VIVA 자체의 한계** [면접/포스터]:
  - 실패를 알아차리고 되돌리는 기능이 없다(예: 못 집었는데 VLM이 집었다고 판단하면 그대로 진행).
  - VLM이 어디를 탐색했는지 기억하지 못해 같은 영역을 반복 탐색한다.
  - VLM 단계 판단 정확도는 따로 측정하지 않았다(최종 성공만 채점).
  - n=50에서 38%의 95% CI ≈ ±13%p. 다만 Only-VLA와의 차이는 구간이 겹치지 않는다.
- **포스터 Future Work**:
  1. skill별 LoRA adapter 또는 MoE로 multi-skill 간섭 완화
  2. 무엇을 봤는지 저장하는 시맨틱 메모리 + 어디에 무엇이 있는지 저장하는 공간 메모리로 탐색 효율 개선
  3. Sim-to-Real 검증

---

## 3. 전체 시스템 구조

### 3.1 머신 역할 [매뉴얼②§12]

| 머신 | 역할 | 설치 스크립트 | 현재 |
|---|---|---|---|
| 데스크탑 (RTX, **이 PC**) | 텔레옵·데이터 수집·sim eval·로컬 RL expert 추론, Isaac Sim GUI | `bash setup.sh` | 사용 가능 |
| A100 40GB 서버 — 학습 | BC/RL(ResiP) 학습 (`env_rl_train`, Isaac Lab 2.2.0) | `bash setup.sh server` | **반납** |
| A100 40GB 서버 — 추론 | VLM(:8000) + VLA(:8002) 서빙, VLA 파인튜닝 | `bash secondserver/setup_viva.sh` | **반납** |
| H100 80GB (클라우드) | only_vla end-to-end 파인튜닝 1회 | `backup/h100_endtoend/scripts/setup_env.sh` | 종료 |

- 클라이언트 ↔ 서버는 SSH 터널(`ssh -f -N -L 8000:localhost:8000 -L 8002:localhost:8002 A100`)로 연결한다. `~/.ssh/config`에 Host `A100` 별칭이 있는데, port는 pod마다 바뀌었다. 서버는 반납됨.
- VLM: 카메라 이미지 + 유저 명령 → 현재 skill + 자연어 지시문. VLA: 카메라 이미지 + 지시문 + 9D state → 50-step action chunk.

### 3.2 데이터 흐름 전체
```
[실물 리더암+키보드] --TCP JSON :15002--> [수신기→ROS2] --> Isaac Sim (텔레옵 데모)
        │
        ▼ (스킬당 10~20 데모, HDF5)
Diffusion Policy BC ──> Residual PPO (Isaac Lab 병렬 env) ──> Skill Expert ×4
        │
        ▼ vllm/record_teleop_scene.py (ProcTHOR scene 1302, expert rollout, 성공만 저장)
scene_expert_*.hdf5 ──> vllm/dataset_tools (hdf5_to_lerobot → build_v5 → remap_v5_tasks → verify_v5)
        │
        ▼ LeRobot v3 dataset lekiwi_viva_v5
Pi0.5 파인튜닝 (lerobot 0.5.0, train_v5.sh) ──> VLA ckpt 250000
        │
        ▼
VIVA 런타임 (run_full_task.py): Qwen3-VL-8B(async) + Pi0.5(sync) + Isaac Sim
```

---

## 4. 실물 로봇 · 텔레옵 체인 (매뉴얼 ①)

### 4.1 실행환경 [매뉴얼①]
Ubuntu 22.04 / Python 3.10 / Isaac Sim 5.0.0 / LeRobot 0.4.3 / ROS2 Humble / CUDA + PyTorch / Conda.

### 4.2 로봇
- **LeKiwi** 모바일 매니퓰레이터 = **SO-100/101 6-DOF 팔**(관절 5 + 그리퍼 1) + **3-wheel Kiwi 옴니 베이스**.
- 실물은 라즈베리파이에서 LeRobot 0.4.3으로 구동한다. 조립 참고: partabot gitbook.
- 셋업 순서 (모두 LeRobot 표준 절차, 매뉴얼① §2):
  1. Raspberry Pi OS 설치
  2. Raspberry Pi Connect / SSH
  3. miniconda + lerobot 설치
  4. 포트 인식
  5. 모터 ID 설정
  6. 리더/팔로워 캘리브레이션
  7. 텔레옵 확인
- 로봇 카메라:
  - base = **Intel RealSense D455**
  - wrist = 일반 USB 카메라

### 4.3 텔레옵 구조 (실물 리더 → 시뮬)
```
[리더 제어 PC (Windows 노트북)]  리더암 관절 + 키보드 base(vx,vy,wz) → TCP JSON 송신 (port 15002)
[Home/시뮬 PC]  TCP 수신 → ROS2 /leader_joint_states (JointState), /wheel_cmds publish → Isaac Sim action graph
```
- **송신기**: `Leader_to_home_with_wheel.py`.
  - LeRobot `examples/lekiwi/teleoperate.py`를 개조했다: TCP 소켓으로 변경, 라디안 변환, wrist roll 배율 적용.
  - Windows에서 `python .\yourpath\Leader_to_home_with_wheel.py`로 실행한다.
  - 레포에서는 `isaac_teleop.py`가 후신이다. git `58f9ced`(2026-02-20) 버전이 매뉴얼 코드와 같다.
  - 로컬 현재본은 `SIGNS[4]=1.814`(wrist roll 배율)이고 `--mode full/navigate/carry`가 추가됐다.
- **수신기**: `joint_state_reader_with_wheel.py`.
  - LeRobot `robots/lekiwi/lekiwi_host.py` + `config_lekiwi.py`를 개조했다: TCP 수신 → ROS2 publish.
  - 키보드 base 명령은 Kiwi IK로 바퀴 각속도로 변환한다:
    ```python
    def _kiwi_body_to_wheel_radps(self, vx, vy, wz):
        angles = np.radians([-30.0, -150.0, 90.0])
        M = np.array([[cos(a), sin(a), base_radius] for a in angles])
        wheel_radps = M.dot([vx, vy, wz]) / wheel_radius
    ```
  - 실행:
    ```bash
    source /opt/ros/humble/setup.bash
    sudo ufw allow in on tailscale0 to any port 15002 proto tcp
    cd ros2_ws && python3 joint_state_reader_with_wheel.py --listen-port 15002
    ```
  - **이 PC에서는 파일명이 `~/ros2_ws/test.py`다**(내용 동일) [검증].
- **Isaac Sim action graph**:
  - ROS2 Subscriber → Articulation Controller. 팔은 position 제어, 바퀴는 velocity 제어.
  - target prim = 로봇 articulation root. 찾는 스니펫이 매뉴얼에 있다(`UsdPhysics.ArticulationRootAPI` 순회).
- 학습 데모 수집 시에는 이 action graph 대신 `record_teleop.py` / `vllm/record_teleop_scene.py`가 TCP(:15002) 또는 ROS2 토픽을 직접 받는다(`--teleop_source auto|ros2|tcp`, `--arm_topic /leader_joint_states`, `--wheel_topic /wheel_cmds`).

---

## 5. Isaac Sim 로봇 USD · 카메라 · 물체 파이프라인 (매뉴얼 ①)

### 5.1 로봇 USD
- 원본 URDF: `~/lekiwi_isaacsim/urdf`. Isaac Sim에서 File→Import로 불러온다.
- 원본 USD는 롤러가 바퀴와 한 mesh로 묶여 있어 옴니휠이 제대로 안 굴러간다. 그래서 **Isaac Sim 내장 Kaya 로봇의 바퀴(Kaya_WheelAssembly.usd)로 교체**했다.
- **실제 사용 USD (이 PC)**: `~/lekiwi/lekiwi_robot.usd` (7,273,733 B, USDC) [검증].
  - 의존성 `../lekiwi/urdf/lekiwi/lekiwi.usd`, Kaya_WheelAssembly.usd, rsd455.usd(NVIDIA S3 URL)가 모두 resolve된다.
  - `~/lekiwi`는 4.7G이고 내부에 self-symlink(`lekiwi → /home/yubin11/lekiwi`)가 있다.
  - ⚠ 코드 기본값 `~/Downloads/lekiwi_robot.usd`는 **이 PC에 없다** → 반드시 `export LEKIWI_USD_PATH=~/lekiwi/lekiwi_robot.usd`.

### 5.2 카메라 [매뉴얼①]
- **실물 캘리브레이션** (체커보드 10×7 내부 코너, 칸 0.015m):
  - `base_cam.py`(D455), `wrist_cam.py`(USB) 사용. 두 스크립트는 다른 PC(`/home/yubin/`)에서 돌렸고 **이 PC에는 없다**. 결과값만 매뉴얼에 있다.
  - D455 (serial 341522300432, fw 5.17.0.10):
    - color 1280×720 device intrinsics fx=648.38, fy=647.34
    - depth stream 640×480 fx=fy=391.05
    - 체커보드 추정 fx≈606.54
  - wrist USB: 640×480, fx=462.40, cx=330.06, plumb_bob, 60 samples, HFOV≈69.4°.
- **Isaac Sim 카메라 prim**:
  - base: Create→Sensors→Intel RealSense D455 → `/World/LeKiwi/base_plate_layer1_v5/Realsense`
  - wrist: Create→Camera → `/World/LeKiwi/Wrist_Roll_08c_v1/visuals/mesh_002_3/wrist_camera`
  - 측정값은 script editor 스니펫(`calibration_script_editor_ver`, pxr UsdGeom)으로 적용했다.
  - ROS2 퍼블리시는 Tools→ROS2 OmniGraphs→Camera로 설정한다. D455는 Color/Depth를 따로 설정해야 한다.
- **학습·런타임에서 쓰는 해상도** [검증/매뉴얼③]:
  - VLM base RGB 1280×800
  - VLA base/wrist 640×400
  - safety depth 320×200
  - depth annotator = **`distance_to_image_plane`(z-depth)** [검증: run_full_task / run_only_vla / eval_vlm_rl]

### 5.3 물체 파이프라인
1. **Google Scanned Objects 1030종**을 `kevinzakka/mujoco_scanned_objects`로 받는다(MuJoCo xml).
2. **xml→usd 변환** 스크립트로 `model_clean.usd`를 생성한다. 스크립트는 Notion에만 있고 이 PC에는 없다. 결과물은 있다.
3. Isaac Sim script editor용 **스폰 스크립트**로 1030종을 배치한다(Notion에만 있음).
4. **필터링 UI**:
   - `~/object_filter/{object_filter.html, generate_thumbnails.py, object_catalog_all.json}`. `generate_thumbnails.py`는 매뉴얼과 동일하다 [검증].
   - 실행: `pip install trimesh pyglet pillow numpy && python generate_thumbnails.py --catalog object_catalog_all.json --output thumbnails/ && xdg-open object_filter.html`
   - 선별 카탈로그 22종. `build_object_catalog.py`도 레포에 있다.
- 결과 jsonl: `~/isaac-objects/*.jsonl`.
- 필수 2종(이 PC에 있음) [검증]:
  - `~/isaac-objects/mujoco_scanned_objects/models/5_HTP/model_clean.usd` (약병, source)
  - `~/isaac-objects/mujoco_scanned_objects/models/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd` (컵, dest)
- 학습 scene: **ProcTHOR / MolmoSpaces** `~/molmospaces`(24M, `download_few_scenes.py` 포함), scene_idx **1302**, `vllm/procthor_scene.py`가 USD를 resolve한다.

---

## 6. 소프트웨어 환경

| env | 위치 | 구성 | 용도 | 이 PC |
|---|---|---|---|---|
| `env_isaaclab` | 데스크탑 | Python 3.11 / Isaac Sim 5.0.0 / Isaac Lab 0.44.9 / torch 2.7.0+cu128 | sim·텔레옵·수집·eval·VIVA 클라이언트 | ✅ |
| `lerobot050` | 데스크탑 | lerobot 0.5.0 | HDF5→LeRobot 변환, 데이터셋 툴 | ✅ |
| `env_lerobot043` | 데스크탑 | lerobot 0.4.3 | 실물 로봇 쪽 | ✅ |
| `env_rl_train` | 학습 서버 | Isaac Lab 2.2.0 | ResiP 대량 병렬 학습 | ❌ (lockfile만) |
| `vllm` | 추론 서버 | Python 3.11 / vLLM 0.17.0 | Qwen3-VL-8B 서빙 | ❌ |
| `lerobotpi0v2` | 추론 서버 | Python 3.12 / lerobot 0.5.0 [pi] + fastapi/uvicorn, torch 2.10, transformers 5.3 | Pi0.5 서빙·파인튜닝 | ❌ |
| ROS2 Humble | 데스크탑 | `/opt/ros/humble` | 텔레옵 수신기 | ✅ |

- lockfile (git): `export/env_isaaclab.lock.txt`, `export/env_lerobot050.lock.txt`, `secondserver/env_rl_train.lock.txt`, `secondserver/env_vllm.lock.txt`, `secondserver/env_lerobotpi0v2.lock.txt`. 모두 매뉴얼 기재본과 일치한다 [검증] (로컬 env_isaaclab에는 wandb 한 줄이 더 있음).
- `setup.sh` 하나가 Miniconda → Isaac Sim → Isaac Lab → conda env → (데스크탑이면 molmospaces·lerobot050·ROS2) 순서로 설치한다. `setup.sh server`는 학습 서버, `secondserver/setup_viva.sh`는 추론 서버용이다.
- 모델:
  - `Qwen/Qwen3-VL-8B-Instruct`
  - `lerobot/pi05_base` (~14GB). `google/paligemma-3b-pt-224` gated repo에 의존하므로 `huggingface-cli login`이 필요하다.
  - `secondserver/download_models.sh`로 다시 받을 수 있다.
  - **이 PC에는 `~/h100_deploy/base_model`(pi05_base)이 없다** — 파인튜닝할 때만 필요하다.

---

## 7. 시뮬레이션 환경 클래스 구조 (공통)

### 7.1 로봇 정의 `lekiwi_robot_cfg.py` (수정 금지 파일)
- `LEKIWI_CFG = ArticulationCfg(...)`. 각 env는 `LEKIWI_CFG.replace(prim_path=...)`로 가져다 쓴다.
- `usd_path` = `$LEKIWI_USD_PATH`, 없으면 `~/Downloads/lekiwi_robot.usd`.
- 초기 상태: base는 z=0.05에서 드롭하고(안정화 후 ~3cm), 팔·그리퍼·바퀴는 전부 0(rest)이다.
- actuator 3그룹은 모두 `ImplicitActuatorCfg(stiffness=None, damping=None)` → USD drive 값을 그대로 쓴다.
  - **arm**: force drive, USD stiffness ≈0.05~1.8 / damping ≈0.001~0.1. `set_joint_position_target()`으로 제어.
  - **wheels**: acceleration drive, stiffness 0 / damping 174.53. `set_joint_velocity_target()`으로 제어.
  - **rollers**: passive (DriveAPI 없음).
- **Kiwi IK**: 바퀴 반지름 0.049m, base 반지름 0.1085m, 바퀴 각도 [-30°, -150°, 90°] (FL/FR/Back).
- 팔 soft limit: `calibration/arm_limits_measured.json`(실측)을 env 생성 시 PhysX에 적용한다.
- tucked pose: `calibration/tucked_pose.json`. wrist_roll 배율 1.814.

### 7.2 env 파일 (같은 이름 `Skill2Env`가 두 파일에 따로 있음 — 상속 관계 아님)

| 파일 | 클래스 | grasp_ee_max_dist | contact | 용도 |
|---|---|---|---|---|
| `lekiwi_skill2_eval.py` (2061줄) | Skill2Env | **0.10** | jaw+wrist 이중 contact + inside_bbox | **모든 ResiP 학습(train_resip)**, collect_*, eval_resip/eval_carry/eval_s3, VIVA·only_vla·eval_vlm_rl 런타임 |
| `lekiwi_skill2_env.py` (1856줄) | Skill2Env | 0.07 | single | eval_navigate, record_teleop의 approach_and_grasp 브랜치 |
| `lekiwi_skill3_env.py` (657줄) | Skill3Env(**0.07 Skill2Env 상속**) | – | – | `record_teleop.py --skill combined` 텔레옵 데모 수집 전용 (carry_and_place BC eval/replay) |

- sim: physics dt 0.02 (50Hz), decimation 2 → **정책 25Hz**. device 기본값은 cpu이고 RL 학습 시 cuda로 바꾼다.
- **action 9D** (lekiwi_v6 순서): `[0:5]` arm 관절, `[5]` gripper, `[6:8]` base 선속도 (vx, vy), `[8]` base 각속도 wz.
  - body frame 기준이며 **전진 = +Y body**.
  - `_apply_action`에서 body→IK 변환: `ik_vx = body_vy`, `ik_vy = −body_vx`, `ik_wz = body_wz`.
  - action delay 버퍼로 1스텝 지연을 넣는다(실로봇 통신 지연 모사).
- obs: actor/critic 분리(AAC). 학습 중 obs noise.
- `lekiwi_skill2_eval` 주요 상수 [검증]:
  - grasp_gripper_threshold 0.65, contact force 0.55N, grasp_ee_max_dist 0.10, grasp_success_height 0.05
  - max_lin_vel 0.5, max_ang_vel 3.0
  - object_contact_offset 0.005, rest_offset 0.002 (파라미터화됨)
  - `task_success` = lift 성공 (grasp + 0.05m 이상 상승, lift_hold_steps 옵션). task_success면 truncate.
- ground: 0.1m cuboid. 마찰 불일치 이력은 memory `ground_friction_mismatch.md` (Skill1Env 1.0 vs Skill2Eval cuboid 0.5).

---

## 8. 스킬별 상세

### 배포(프로덕션) 4-skill 체크포인트 세트 [검증: 전부 torch.load 성공]

| Skill | BC (obs_dim) | ResiP | ResiP 메타 |
|---|---|---|---|
| S1 Navigate | `checkpoints/dp_bc_nav_skill2_v4/dp_bc_epoch300.pt` (26D) | `checkpoints/resip_nav_tucked_v4/resip_nav_best.pt` | iter 487, 152,586 params |
| S2 Approach&Lift | `checkpoints/dp_bc_small/dp_bc_epoch150.pt` (30D) | `backup/appoachandlift/resip64%.pt` | iter 100, 154,634 params |
| S3 Carry | `checkpoints/dp_bc_carry_v4/dp_bc_epoch300.pt` (39D) | `checkpoints/resip_carry_v6/resip_carry_iter240.pt` | iter 240, 159,242 params |
| S4 Approach&Place | `checkpoints/dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt` (55D) | `checkpoints/resip_s3_v25/resip_iter80.pt` | iter 80, 167,434 params, skill=combined_s2_s3 |

- BC ckpt는 모두 act_dim 9, 각 ~21MB. 추가로 `resip_s3_v25/resip_final.pt`, `backup/resip_server_archive/resip/resip_v6.4b_best.pt`(S2 V1)가 있다.
- `backup/appoachandlift/` 디렉터리 이름 오타(appoach)는 실제 경로 그대로다. `%`가 들어가므로 셸에서는 따옴표로 감싼다.

---

### 8.1 S1 Navigate
- **정의**: 전진/후진/좌·우 strafe/turn 좌·우 6방향. 팔은 카메라를 가리지 않게 든 **tucked pose**를 유지하고 base만 움직인다. BC만으로도 성공률이 높다.
- **env**: Skill2Env(lekiwi_skill2_eval). 단 navigate ResiP는 env의 30D obs가 아니라 **자체 26D obs**를 구성한다.
- **obs 26D**:

  | 구간 | 항목 |
  |---|---|
  | [0:5] | arm 관절 위치 |
  | [5:6] | gripper |
  | [6:9] | base 속도 (vx, vy, wz) |
  | [9:12] | direction_cmd (6방향 명령) |
  | [12:20] | lidar 8D — **dummy(1.0 고정, 미사용)** |
  | [20:26] | init_arm_pose (진입 시 arm5+grip1) |

- **reward** (train_resip main_navigate가 직접 계산; 장애물 보상 없음 — 장애물은 배포 때 VLM이 판단):

  | 항목 | 가중치 | 정의 |
  |---|---|---|
  | lin vel tracking | 1.5 | exp(−lin_err/0.25²) |
  | ang vel tracking | 1.5 | exp(−ang_err/0.25²) |
  | tucked hold | 2.0 / 0.5 | 2.0·exp(−arm_err/0.3²) + 0.5·exp(−grip_err/0.2²) |
  | smoothness | −0.005 / −0.01 | Δbase²(3) / Δarm²(6) |
  | time | −0.01 | |

- 방향 수: BC 데모는 **6방향**(turn 포함), RL residual은 **4방향**만(전·후·좌·우 strafe; turn은 BC로 충분하다는 판단).
- residual: 입력 = normalized obs 26 + base action 9 = 35D. **per_dim scale arm 0.05 / grip 0.05 / base 0.0** (base는 BC 그대로, 팔 drift만 보정) [검증 train_resip.py L3640-3643].
- 데모: `demos/navigate_skill2_120ep_26d.hdf5` (4.3M, 방향당 20 = 120ep) [검증].
- 명령 [매뉴얼②§6]:
  ```bash
  python collect_nav_skill2.py --output demos/navigate_skill2_120ep_26d.hdf5
  python train_diffusion_bc.py --demo_path demos/navigate_skill2_120ep_26d.hdf5 --obs_dim 26 \
      --down_dims 64 128 256 --save_dir checkpoints/dp_bc_nav_skill2_v4 --epochs 300
  python eval_navigate.py --skill navigate --dp_checkpoint checkpoints/dp_bc_nav_skill2_v4/dp_bc_epoch300.pt \
      --num_envs 1 --num_episodes 6 --inference_steps 8
  PYTHONUNBUFFERED=1 nohup python train_resip.py --skill navigate \
      --bc_checkpoint checkpoints/dp_bc_nav_skill2_v4/dp_bc_epoch300.pt --num_envs 512 --num_env_steps 200 \
      --save_dir checkpoints/resip_nav_tucked_v4 --total_timesteps 50000000 --ent_coef 0.001 \
      --target_kl 0.02 --normalize_reward True --headless > /tmp/nav_rl_train.log 2>&1 &
  python eval_navigate.py --skill navigate --dp_checkpoint checkpoints/dp_bc_nav_skill2_v4/dp_bc_epoch300.pt \
      --resip_checkpoint checkpoints/resip_nav_tucked_v4/resip_nav_best.pt --num_envs 1 --num_episodes 6 --inference_steps 8
  ```
- 메모(memory): navigate를 **destination-based로 재설계**하는 계획이 있었다(미착수).

### 8.2 S2 Approach & Lift
- **정의**: Navigate로 물체 근처까지 온 뒤 접근 → 팔 하강 → 파지 → 들어 올려 물체를 떨어뜨리지 않는 lifted(tucked) pose로 마무리한다. fixed joint 없이 **순수 마찰 grasp**다. BC만으로는 파지 성공 ~5%라서 RL로 보정했다.
- **obs actor 30D** (= BC obs):

  | 구간 | 항목 |
  |---|---|
  | [0:5] | arm pos |
  | [5:6] | grip pos |
  | [6:9] | base body vel (vx, vy, wz) |
  | [9:12] | base lin vel |
  | [12:15] | base ang vel |
  | [15:21] | arm+grip joint vel |
  | [21:24] | object rel pos (body) |
  | [24:26] | contact L/R (jaw, wrist) |
  | [26:29] | object bbox |
  | [29:30] | object category |

- critic 37D = actor 30 + [bbox 원본 3, mass 1, object_dist 1, heading 1, vel_toward 1].
- **reward**:

  | 항목 | 가중치 | 정의 |
  |---|---|---|
  | time | −0.01 | |
  | effort | −0.01 | base² |
  | arm_move | −0.02 | arm_vel² |
  | smoothness | −0.005 | Δaction² |
  | approach_progress | 6.0 | clamp(이전거리−거리, ±0.2) |
  | proximity_tanh | 2.0 | 1−tanh(d/0.5) |
  | heading | 0.2 | cos(heading) |
  | vel_toward | 0.5 | |
  | grasp 성공 | +10 | just_grasped |
  | lift 성공 | +5 | task_success |
  | gripper shaping | – | 3-band: 멀면 +0.1×open, 0.35~0.70m +0.3×close, 가까우면 +0.5×close |
  | height penalty | −0.1 | clamp(\|objZ\|−0.10) |

  (collision −1.0은 정의만 있고 비활성.)
- grasp 판정: gripper < 0.65 + contact > 0.55N + EE↔물체 < 0.10m (eval env는 이중 contact + inside_bbox 추가). lift 성공: 0.05m 이상 상승.
- residual scale: arm 0.20 / grip **0.30 (학습·eval_resip)** vs **0.25 (매뉴얼·하위 파이프라인)** → §19 D2.
- 데모: `record_teleop.py --skill combined` 한 번으로 phase1(approach&lift) → `demos_skill2/combined_skill2_20260227_091123.hdf5`(11M), phase3(place) → `combined_skill3_*.hdf5`로 자동 분리 저장된다. lift 성공이 자동 판정되면 dest를 앞에 자동 스폰하고 바로 place 구간으로 넘어간다.
- **RL 2단계** (이 스킬만):
  - **V1**: 집고 위로 뻗기까지.
    - 1024 env, lr_actor 1e-3, target_kl 1.5, normalize_reward False
    - 결과 → `resip_v6.4b_best.pt`
  - **V2**: lifted pose를 취하도록 resume.
    - 512 env, lr_actor 1e-4, lr_critic 1e-3, update_epochs 10, num_minibatches 4, target_kl 0.03, ent 1e-4, normalize_reward True
    - `--resume_resip resip_v6.4b_best.pt --resume_actor_only True --warmup_steps_initial 0 --enable_domain_randomization False --r8_penalty -2.0`
    - 결과 → **`resip64%.pt`** (이름의 64% = 성공률 64%)
  - 매뉴얼은 "V1/V2마다 skill2 env와 train_resip 코드가 다르므로 교체 후 진행"이라고 적었다. 해당 버전은 git 히스토리(`05ae3ae`/`b0123fd` 근방)에 있다.
- 명령 [매뉴얼②§7] (경로는 매뉴얼 원문 그대로; 서버는 /home/jovyan):
  ```bash
  python record_teleop.py --skill combined --num_demos 20 --teleop_source tcp --listen_port 15002 \
      --object_scale_phys 0.7 --object_usd ~/isaac-objects/.../5_HTP/model_clean.usd \
      --dest_object_usd ~/isaac-objects/.../ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd \
      --gripper_contact_prim_path "/World/envs/env_.*/Robot/LeKiwi/Moving_Jaw_08d_v1" \
      --arm_limit_json calibration/arm_limits_measured.json
  python train_diffusion_bc.py --demo_path demos_skill2/combined_skill2_20260227_091123.hdf5 --obs_dim 30 \
      --down_dims 64 128 256 --epochs 300 --save_dir checkpoints/dp_bc_small     # 배포는 epoch150
  python eval_resip.py --skill approach_and_grasp --dp_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt \
      --resip_checkpoint "backup/appoachandlift/resip64%.pt" --num_episodes 5 \
      --object_usd ~/isaac-objects/mujoco_scanned_objects/models/5_HTP/model_clean.usd
  ```

### 8.3 S3 Carry
- **정의**: S2에서 든 tucked pose를 유지한 채 6방향(전/후/좌/우/turn 좌/우)으로 물체를 떨어뜨리지 않고 이동한다.
- **핵심 문제와 해결**:
  - S2에서 넘어올 때 관절값이 매번 달라, 20개 데모 분포를 벗어나면 물체를 떨어뜨리거나 팔이 고장 났다.
  - 해결 1: obs에 **init_arm_pose(시작 관절값)**를 넣어 그 자세를 유지하도록 학습했다.
  - 해결 2: 수집 시 action 노이즈로 데이터를 증폭했다(arm σ0.02 / base σ0.005, oversampling).
- **env**: Skill2Env(lekiwi_skill2_eval) 재사용 (Skill3Env는 carry 학습에 안 씀).
- **obs 39D** = Skill2Env actor 30D + direction_cmd 3 + init_arm_pose 6.
- **reward** (train_resip main_carry):

  | 항목 | 가중치 | 정의 |
  |---|---|---|
  | rew_lin | 1.5 | exp(−lin_err/0.075²), target = direction_cmd×0.15 (ramp) |
  | rew_ang | 1.5 | exp(−ang_err/0.10²), target_wz = direction_cmd×1.0 (ramp) |
  | rew_smooth | −0.005/−0.01 | Δbase² / Δarm² |
  | rew_hold | 0.05 | objZ > 0.05 |
  | rew_arm_hold | 2.0/0.5 | init_arm_pose 유지 |
  | rew_time | −0.01 | |
  | rew_drop | −5.0 | objZ < 0.03 → S2로 강제 리셋 |

- residual scale: arm 0.05 / grip 0.05 / base 0.0 [검증 train_resip ~L3010].
- 데모: `collect_carry.py`가 S2 expert로 들어 올린 상태에서 direction-conditioned 자동 수집 → `demos/carry_120ep_39d.hdf5` (5.6M).
- 명령 [매뉴얼②§8]:
  ```bash
  PYTHONUNBUFFERED=1 nohup python collect_carry.py --s2_bc_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt \
      --s2_resip_checkpoint "backup/appoachandlift/resip64%.pt" --object_usd ~/isaac-objects/.../5_HTP/model_clean.usd \
      --num_envs 1 --num_reps 20 --carry_steps 200 --output demos/carry_120ep_39d.hdf5 --headless > /tmp/carry_collect.log 2>&1 &
  python train_diffusion_bc.py --demo_path demos/carry_120ep_39d.hdf5 --obs_dim 39 --down_dims 64 128 256 \
      --save_dir checkpoints/dp_bc_carry_v4 --epochs 300
  PYTHONUNBUFFERED=1 nohup python train_resip.py --skill carry --bc_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt \
      --s2_resip_checkpoint "backup/appoachandlift/resip64%.pt" --s3_bc_checkpoint checkpoints/dp_bc_carry_v4/dp_bc_epoch300.pt \
      --object_usd ~/isaac-objects/.../5_HTP/model_clean.usd \
      --gripper_contact_prim_path "/World/envs/env_.*/Robot/LeKiwi/Moving_Jaw_08d_v1" \
      --num_envs 512 --num_env_steps 1500 --save_dir checkpoints/resip_carry_v6 --total_timesteps 50000000 \
      --ent_coef 0.001 --target_kl 0.02 --normalize_reward True --headless > /tmp/carry_rl_train.log 2>&1 &
  python eval_carry.py --carry_bc_checkpoint checkpoints/dp_bc_carry_v4/dp_bc_epoch300.pt \
      --carry_resip_checkpoint checkpoints/resip_carry_v6/resip_carry_iter240.pt \
      --s2_bc_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt --s2_resip_checkpoint "backup/appoachandlift/resip64%.pt" \
      --object_usd ~/isaac-objects/.../5_HTP/model_clean.usd --num_episodes 6
  ```

### 8.4 S4 Approach & Place
- **정의**: carry로 dest 근처까지 온 물체를 dest 옆에 정밀하게 놓는다. 4단계 **ABCD**: A 접근 → B 하강 → C 놓기(release) → D 후퇴(retract).
- **env**: Skill2Env (train_resip `--skill combined_s2_s3`, eval_s3 동일). Skill3Env(29D)는 RL에 안 쓴다.
- **데이터 증폭**: carry(수집 시 노이즈)와 다르다. place는 `make_skill3`의 duplication/boost/splice를 쓴다(memory `demo_augmentation.md`).
- **obs 55D** (`skill3_bc_obs.build_s3_bc_obs`, phased55; 텔레옵은 `--s3_obs_mode phased53`으로 저장 후 55D 구성):

  | 구간 | 항목 |
  |---|---|
  | [0:21] | base obs 21D (arm5+grip1+base_vel3+lin3+ang3+armvel6) |
  | [21:24] | dest_rel_body |
  | [24:25] | contact_force |
  | [25:28] | bbox |
  | [28:29] | category |
  | [29:35] | init_pose 6D |
  | [35:36] | phase_a flag |
  | [36:39] | source_rel_body |
  | [39:42] | source_to_dest_body |
  | [42:43] | source_to_dest_xy |
  | [43:44] | source_height |
  | [44:45] | source_upright |
  | [45:46] | source_holding |
  | [46:49] | source_up_body |
  | [49:52] | source_to_gripper_body |
  | [52:53] | place_open flag |
  | [53:54] | release flag |
  | [54:55] | retract flag |

- **ABCD 상태머신** (env가 아니라 `eval_s3.py`/PlaceExpert에 있음) — phase별 residual scale [검증 eval_s3]:

  | phase | arm | grip | base | 의미 |
  |---|---|---|---|---|
  | A 접근 | 0 | 0 | 0.40 | dest로 이동 |
  | B 하강 | 0.05 | 0 (bdxy < 0.40이면 0.50) | 0.20 | 팔 내려 정렬 |
  | C release | 0.05 | 0.50 | 0.05 | 그리퍼 열기 |
  | D retract | 0.10 | 0.30 | 0.05 | 팔 빼고 base 정지 |

- **reward** (train_resip main_combined 커리큘럼 `--s3_curriculum_stage v15_dense`):

  | 항목 | 값 | 조건 |
  |---|---|---|
  | M1 정렬 | +50 | dst_body_dist < 0.12 (1회) |
  | M2 하강 | +100 | near_dest + 팔 하강 + src_h < 0.10, 5step 지속 (tiers +10/30/60/150) |
  | M3 릴리즈 | +150 | 그리퍼 열림 (1회) |
  | M4 복귀 | +150 | rest_dist < 1.0, 3step |
  | M5 그립닫기 | +150 | 복귀 후 닫힘 |
  | 최종 성공 | +500 | 전체 시퀀스 완료 |
  | place 성공 | +200 + 300×arm1_quality | src↔dest XY < 0.18, arm1_quality = clamp((arm1_max−2.5)/0.5, 0, 1) |
  | place 진전 | +20×place_delta | clamp(이전거리−배치오차, ±0.05) |
  | drop/timeout | −5 | |
  | time | −0.01 | |

- place 성공 = XY < 0.18m + 비접촉 + 적정 높이 + upright + 팔 접힘 + 그리퍼 열림, 3스텝 연속. (env의 0.20과 학습 판정 0.18은 별개 값.)
- **v25** (배포):
  - init_logstd −2.0 → `--logstd_anneal_to -3.2 --logstd_anneal_start 0.3`
  - 1024 env, num_env_steps 3000, s2_lift_hold_steps 200, lr_actor 1e-3, lr_critic 5e-3, target_kl 1.5, ent 0.001, seed 82
  - train_resip.py의 v25 구간은 커밋 `1687910`과 정확히 같다. 로컬에는 **v25b 4줄이 추가**됐다(retract latch 이후 S3 base action [6:9]=0).
  - eval_s3.py에도 v25b phase D base zeroing이 추가돼 있다.
- 이력: v19t(iter50, ckpt 없음) → v19u(+50) → v25(iter80 배포). 자세한 건 memory `skill3_resip.md`, `s3_resip_progress.md`.
- 데모: `demos/combined_skill3_55d_final.hdf5` (44M), 원본 `demos/combined_skill3_20260408_101525.hdf5`.
- 명령 [매뉴얼②§9]:
  ```bash
  python train_diffusion_bc.py --demo_path demos/combined_skill3_55d_final.hdf5 --obs_dim 55 --act_dim 9 \
      --pred_horizon 16 --action_horizon 8 --epochs 500 --batch_size 1024 --lr 1e-4 \
      --phase_a_oversample 1 --phase_a_flag_idx 35 --save_dir checkpoints/dp_bc_skill3_55d_fixed_1e-4 \
      --save_name dp_bc.pt --save_every 50
  PYTHONUNBUFFERED=1 python train_resip.py --skill combined_s2_s3 \
      --bc_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt --s2_resip_checkpoint "backup/appoachandlift/resip64%.pt" \
      --s3_bc_checkpoint checkpoints/dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt \
      --object_usd ~/isaac-objects/.../5_HTP/model_clean.usd --dest_object_usd ~/isaac-objects/.../ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd \
      --num_envs 1024 --num_env_steps 3000 --total_timesteps 200000000 --s2_lift_hold_steps 200 \
      --s3_curriculum_stage v15_dense --normalize_reward True --init_logstd -2.0 --logstd_anneal_to -3.2 \
      --logstd_anneal_start 0.3 --lr_actor 1e-3 --lr_critic 5e-3 --target_kl 1.5 --ent_coef 0.001 \
      --save_dir checkpoints/resip_s3_v25 --seed 82 --headless
  PYTHONUNBUFFERED=1 python eval_s3.py --s3_bc_checkpoint checkpoints/dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt \
      --s3_resip_checkpoint checkpoints/resip_s3_v25/resip_iter80.pt \
      --s2_bc_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt --s2_resip_checkpoint "backup/appoachandlift/resip64%.pt" \
      --object_usd ... --object_scale_phys 0.7 --dest_object_usd ... --dest_object_scale 0.56 \
      --inference_steps 4 --num_envs 1 --num_episodes 20
  ```
- ⚠ **사용자 규칙 (LOCAL_AGENT_NOTES.md)**: Skill-3에 workaround식 수정 금지 — Phase A hard-freeze, 출력 masking, eval-time clamp 금지. 구조적 수정만 허용.

---

## 9. BC — Diffusion Policy 상세 (`diffusion_policy.py`, `train_diffusion_bc.py`)
- 왜 diffusion인가: 멀티모달 action(왼쪽/오른쪽 회피)을 MSE 회귀로 학습하면 평균(직진)이 나온다. diffusion은 분포를 학습한다.
- **네트워크**: ConditionalUnet1D.
  - 블록 Conv1d → GroupNorm → Mish, kernel 5
  - `down_dims [64,128,256]`, skip 연결
  - 입력 텐서 (9채널 × 길이 16)
- **조건**: FiLM. timestep k → SinusoidalPosEmb + obs(저차원 그대로, `obs_horizon=1`) → MLP → 층별 γ, β.
- **학습**: DDPM 100 step, `squaredcos_cap_v2`, ε-prediction MSE.
- **추론**: DDIM, 배포 **4 step**(navigate eval은 8) + **warm-start**(직전 결과를 중간 노이즈로 되돌려 재사용).
- **chunk**: pred_horizon 16 → action_horizon 8 실행 → 재예측 (receding horizon).
- 정규화: LinearNormalizer, min-max [-1, 1].
- 학습 기본값: epochs 500 · batch 256 · lr 1e-4 cosine · EMA 0.995 (배포는 EMA 가중치).
- ckpt cfg 키: {obs_dim, act_dim, pred_horizon 16, action_horizon 8, num_diffusion_iters 100, down_dims}.
- ⚠ memory 규칙: **BC noise/augmentation 금지 (53D/23D)** — `feedback_bc_no_aug.md`.

## 10. RL — Residual PPO (ResiP) 상세 (`train_resip.py` 3883줄, `diffusion_policy.py` ResidualPolicy)
- BC는 freeze한다. ResidualPolicy = MLP 2×256, 입력 = normalized obs + base action.
- **최종 action** = base + clamp(res, −1, 1) × per_dim_scale (정규화 공간) → 역정규화.
- PPO 기본값 [검증 argparse]:
  - discount 0.999, gae_lambda 0.95, clip 0.2, target_kl 0.1(조기 중단)
  - lr_actor 3e-4, lr_critic 5e-3, ent 0.001
  - update_epochs 50, num_minibatches 1, num_env_steps 700, warmup_steps_initial 500, normalize_reward False
  - CLI action_scale 기본값: arm 0.20 / gripper 0.30 / base 0.35 (스킬별로 코드에서 덮어씀)
- per_dim scale 요약:

  | 스킬 | arm | grip | base |
  |---|---|---|---|
  | navigate | 0.05 | 0.05 | 0.0 |
  | approach&lift | 0.20 | 0.30(학습) / 0.25(문서·하위) | 0.35 |
  | carry | 0.05 | 0.05 | 0.0 |
  | place | ABCD phase별 (§8.4) | | |

- 서버 실행 규칙 (memory): `--headless`·`--object_usd` 필수, `PYTHONUNBUFFERED=1`, `LEKIWI_USD_PATH` 지정. 로그는 매번 새 파일명(`train_resip_v{버전}_{YYYYMMDD_HHMMSS}.log`)으로 쓰고 덮어쓰지 않는다.
- AAC(actor-critic 비대칭): critic은 학습 전용 privileged obs를 더 본다(`aac_ppo.py`).

---

## 11. VLA 학습 데이터 생성 — `vllm/record_teleop_scene.py` (2361줄)
- RL expert를 **ProcTHOR scene 1302**에서 자동 rollout해서 VLA용 HDF5를 수집한다. 텔레옵 모드(기본; 리더암+키보드, → 저장 / ← 폐기)와 Expert 모드(`--bc_checkpoint` 지정)가 있다.
- `--skill`: `navigate / approach_and_grasp / carry_and_place / combined_s2_s3 / combined_s2_place / full`. `--difficulty easy|middle|hard`(easy·middle=같은 방, hard=다른 방). `full` = end-to-end 텔레옵(`_FULL_ROOM_SCHEDULE`).
- 주요 기본값 [검증]:
  - skill=approach_and_grasp, source_object_name="medicine bottle", num_demos 10
  - max_episode_steps 4000, s3_max_steps 150
  - camera 640×400, scene_idx 1302, scene_scale 1.0, scene_object_rest_z 0.033, scene_settle_steps 60
  - teleop_source auto, listen_port 15002, `--only_success`, `--eval_only`
  - `--vlm_server`(옵션), vlm_model Qwen/Qwen3-VL-8B-Instruct
- HDF5 에피소드 구조:
  - actions (T, 9), robot_state (T, 9)
  - images/base_rgb · wrist_rgb (T, 400, 640, 3) uint8
  - attrs[instruction]
- 수집 명령 [매뉴얼②§10]:

  | 대상 | 명령 요지 |
  |---|---|
  | S1 | `--skill navigate --bc_checkpoint checkpoints/dp_bc_nav_skill2_v4/dp_bc_epoch300.pt --resip_checkpoint checkpoints/resip_nav_tucked_v4/resip_nav_best.pt --scene_idx 1302 --scene_scale 1.0 --num_demos 480 --max_episode_steps 150` |
  | S2 | `--skill approach_and_grasp --bc_checkpoint …dp_bc_small/dp_bc_epoch150.pt --resip_checkpoint "backup/appoachandlift/resip64%.pt" --object_usd …5_HTP… --scene_idx 1302 --scene_scale 1.0 --num_demos 100 --only_success` |
  | S3 | `--skill combined_s2_s3` + S2 ckpt + `--bc_checkpoint_s3 …dp_bc_carry_v4/dp_bc_epoch300.pt --resip_checkpoint_s3 …resip_carry_v6/resip_carry_iter240.pt --num_demos 100 --only_success` |
  | S4 | `--skill combined_s2_place` + S2 ckpt + `--bc_checkpoint_s3 …dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt --resip_checkpoint_s3 …resip_s3_v25/resip_iter80.pt --dest_object_usd …ACE_Mug… --num_demos 200 --only_success` |

- **S4 VLA 데이터는 수집 명령만 있고 학습셋에 포함되지 않았다** (`scene_expert_combined_s2_place` 텔레옵 데이터는 존재하지만 viva_v5에 미포함).
- 로컬 데이터 백업: `backup/vla_finetune_source/viva_merged_with_carry.hdf5` (73G) = viva_v5 원본 hdf5. `demos/` 전체 29G, `demos_skill3/` 413M.

## 12. 데이터셋 빌드 — `lekiwi_viva_v5`
- 파이프라인 `vllm/dataset_tools/` (현재 git에 있음, 커밋 `28553b4`):
  1. `hdf5_to_lerobot.py --hdf5 <scene_expert.hdf5> --out <ds_root>` → LeRobot v3.0.
     - observation.state 9D + action 9D + observation.images.front/wrist (400×640, video, pyav)
     - robot_type=lekiwi_client, fps 25
     - 옵션: `--task <label> --fps 25 [--force]`
  2. `build_v5.py --v4 <v4_root> --new-sources <ds1> <ds2> --out <v5_root> --drop-v4-episodes 0-99`
     - v5 = filtered v4(옛 approach 0..99 제거) + 새 approach(local 50 + server 50).
     - v4 task 순서를 유지한다.
     - finalize 후 **정확한 quantile stats (q01/q10/q50/q90/q99)**를 재계산해 stats.json에 baking한다.
  3. `remap_v5_tasks.py --path <v5_root> --backup`
     - nav → "… with arm tucked", carry → "… holding the object", approach&lift → 그대로.
     - **VLM 출력과 VLA 라벨을 exact-match시키는 핵심 단계.**
  4. `verify_v5.py --path <v5_root>`
     - info/episodes/stats 일관성, NaN/inf, index 연속성, task ↔ tasks.parquet 매칭, stats tolerance, video decode, getitem 확인.
- **결과** [검증 info.json]:
  - `~/lerobot_data/lekiwi_viva_v5` (1.4G), v3.0, robot_type lekiwi_client
  - **978 ep** (navigate 446 + carry 432 + approach 100), **181,259 frames**, 13 tasks, fps 25
  - state 9 / action 9 / images front·wrist 400×640 video
- **13 task** [검증]:
  - 0–5: `navigate {forward, backward, turn left, turn right, strafe left, strafe right} with arm tucked`
  - 6–11: `carry {forward, backward, left, right, turn left, turn right} holding the object`
  - 12: `approach and lift the medicine bottle`
  - **place task 0개.**
- **stats.json**: q01/q99가 **정확한 p1/p99와 같다 — 넓혀지지 않음** [검증]. `train_v5.sh` pre-flight도 q99 == 실제 p99(diff < 1e-3)를 assert한다. 매뉴얼의 "min/max ±5% 확장 필수"와 충돌한다 → §19 D3.
  - 매뉴얼이 적은 확장 이유: navigate·carry 프레임이 많아 approach의 arm 값이 정규화에서 폭주한다(예: arm4 +0.534 → +5.60).
- 보조 데이터셋:
  - `~/lerobot_data/approach_new_100_local` (499M, 100 ep, 49,595 frames, task 1개 "approach and lift the medicine bottle")
  - `~/lerobot_data/combined_aug4x_middle` (519M, only_vla용 — §13)

## 13. VLA 파인튜닝 — Pi0.5 (lerobot 0.5.0 + per-task-loss 패치)
- lerobot 소스는 직접 고치지 않는다. 단 `lerobot/scripts/lerobot_train.py`의 `policy.forward(batch)` 직후에 **task별 loss 로깅 18줄 패치**를 덮었다(원본은 `.bak`).
  - 백업: `backup/lerobot_lerobotpi0v2_modified/` (9.4M)
  - 설치: `pip install "lerobot @ git+https://github.com/huggingface/lerobot.git@v0.5.0"`
- 공통 설정:
  - `rename_map` front → `base_0_rgb`, wrist → `left_wrist_0_rgb` (right_wrist는 −1 패딩)
  - `max_state_dim = max_action_dim = 32`, `chunk_size = n_action_steps = 50`, bf16, `compile=false`, `gradient_checkpointing=true`
- **두 학습 비교** [검증: 각 ckpt의 train_config.json]:

  | | viva (배포) | only_vla (end-to-end 베이스라인) |
  |---|---|---|
  | 스크립트 | `vllm/train_v5.sh` | `backup/h100_endtoend/scripts/train_h100.sh` |
  | dataset repo_id | `local/lekiwi_viva_v5` (978 ep) | `local/lekiwi_full_teleop_combined` = 로컬 `combined_aug4x_middle` (96 ep, 383,584 frames) |
  | 하드웨어 | A100 40G | H100 80G |
  | batch / steps / lr | 8 / 300K (배포 **250K**) / 5e-5 | 16 / 80K (ckpt **64K**) / 7e-5 |
  | warmup / decay | 500 / 1e6 cosine | 1000 / 60K |
  | seed | 1000 | 1000 |
  | ckpt | `vllm/outputs/train/pi05_viva_v5_20260421_071948/checkpoints/250000` | `backup/h100_endtoend/064000` |

- only_vla 데이터:
  - full 텔레옵(`record_teleop_scene --skill full`, easy/middle/hard 각 `--num_demos 12`, scene_scale 0.6, ~4000 frame/ep)
  - per-dim adaptive action noise aug (σ = 0.5×delta_std, arm 0.0005~0.003 / base 0.02~0.05, state noise 0) → 96 ep
  - 매뉴얼② 표현은 "24 anchor + 72 aug"
  - 매뉴얼은 단일 instruction이라 했지만, `combined_aug4x_middle/meta/tasks.parquet`에는 5개 문자열이 있다: "look around to find the target object" / "approach the target object" / "pick up the target object" / "return to the starting position" / "find the medicine bottle and place it next to the red cup". 프레임별 어떤 task가 쓰였는지는 미확인.
- ckpt 구성 [검증]:
  - `pretrained_model/` = config.json, model.safetensors 9,354,050,752 B, pre/postprocessor json+safetensors, train_config.json
  - `training_state/` = optimizer (resume용)
  - safetensors 813 tensors, complete. type pi05, chunk 50, n_action_steps 50, max_action_dim 32
  - 서빙에는 `pretrained_model/`만 있으면 된다.
- 재학습에는 `pi05_base`가 필요하다(이 PC에 없음; `secondserver/download_models.sh`). viva는 git의 `train_v5.sh`가 배포 ckpt 설정을 정확히 재현한다(ckpt 내 train_config.json과 일치).

---

## 14. VIVA 런타임

### 14.1 파일
| 파일 | 줄 | 역할 | 실행 위치 |
|---|---|---|---|
| `vllm/run_full_task.py` | 1498 | 메인 루프: env 로드·카메라·스킬 상태머신 구동·env.step·GT 채점 | 클라이언트 (Isaac Sim) |
| `vllm/vlm_orchestrator.py` | 943 | classify + 4-skill 상태머신 + 비동기 VLM 호출 | 클라이언트 → 서버 HTTP |
| `vllm/vlm_prompts.py` | ~279 | 7개 프롬프트 (CLASSIFY / INSTRUCT / NAVIGATE_LEGACY / VIVA S1~S4) | orchestrator가 import |
| `vllm/vla_inference_server.py` | 318 | FastAPI :8002 `/health`, `/act` | 서버 |
| `launch_servers.sh` | – | `all`(VLM → 60s 대기 → VLA) / `vlm` / `vla --checkpoint` / `stop` | 서버 |

(매뉴얼 코드와 기능적으로 동일하다 [검증]. 주석·구분선 폭만 다르다.)

### 14.2 실행 흐름
- **시작 시 1회**:
  1. 서버 헬스체크 (:8000 `/v1/models`, :8002 `/health`)
  2. `classify_user_request()`: text-only VLM으로 {mode, source, dest}를 추출한다.
     - `_normalize_obj`(소문자, `_`/`-` → 공백) 적용.
     - 실패 시 fallback: relative_placement / medicine bottle / red cup.
  3. env(Skill2Env 단일) + 카메라 3개(VLM RGB 1280×800, VLA wrist 640×400, depth 320×200) 생성
  4. `--mode`에 맞는 orchestrator 생성
- **매 스텝**:
  - (a) 캡처: depth는 매 스텝, 비싼 RGB는 VLM 호출이나 VLA 버퍼가 빌 때만
  - (b) 전방 중앙 1/3 depth_min
  - (c) contact·joint를 orchestrator에 넣고 코드 기반 전환 판정
  - (d) 스킬별 VLM 비동기 호출
  - (e) VLA action
  - (f) depth safety layer
  - (g) 스킬 전환 시 VLA 버퍼 리셋 + BRAKE
  - (h) env.step
- **모드**:

  | mode | 내용 | orchestrator |
  |---|---|---|
  | `viva` | VLM + VLA 4-skill | VIVAOrchestrator |
  | `single_vla` | VLA만; VLM은 자유 instruction(~0.3Hz) | RelativePlacementOrchestrator |
  | `rl_hybrid` | S1·S3 = RL expert, S2·S4 = VLA | VIVAOrchestrator |

### 14.3 4-skill 상태머신 (VIVAOrchestrator)
`NAVIGATE → APPROACH_AND_LIFT → CARRY → APPROACH_AND_PLACE → DONE`
- **VLM 기반 전환 (S1→S2, S3→S4)**:
  - VLM 응답의 **마지막 비어있지 않은 줄이 정확히 `TARGET_FOUND`**일 때만 전환한다.
  - 단 전방 중앙 depth > **1.2m**면 "아직 멀다"고 거부한다(`_target_found_max_depth`). 다음 프롬프트에 거부 사실을 1회 주입한다(`target_reject_hint`).
- **코드 기반 전환**:
  - S2→S3: contact + 팔 관절이 LIFTED_POSE 범위 안
  - S4→DONE: 그리퍼 열림 + 비접촉 **10스텝 연속**(`_place_complete_threshold`)
- **`stop_at_carry=True`(run_full_task 기본값)**: CARRY에서 TARGET_FOUND가 나오면 S4로 가지 않고 **바로 DONE**이다 (코드 주석 "S4 미구현 → carry에서 끝"). `--no_stop_at_carry`로 끌 수 있다.
- **장애물 처리 (`_handle_obstacle`)**:
  - S2 중 OBSTACLE: 이미 들었으면(contact + lifted) CARRY로, 빈손이면 NAVIGATE로 보낸다.
  - S4 중 OBSTACLE: 항상 CARRY로.
  - `_interrupted_skill`로 원래 스킬에 복귀한다.
  - CONTINUE 후 멀어졌다가(> 0.5m) 다시 가까워지면(< 0.3m) 새 장애물로 보고 `obstacle_cleared`를 리셋한다.
- 타임아웃: S2/S4 각 10000 step, 재진입 최대 3회. navigate/carry timeout 20,000,000(사실상 무한). `max_total_steps` 6000.
- `safety_layer_active`는 NAVIGATE/CARRY에서만 True다. depth_min < `safety_dist` 0.3m이면 forward를 차단한다(backward/strafe/turn은 허용). S2/S4에서는 차단하지 않고 VLM 텍스트로만 전달한다.
- **Stuck 감지**: navigate/carry에서 40 step 연속 stuck → fail (`STUCK_GRACE`). 약병 topple(objZ < 0.022 연속) → respawn.

### 14.4 프롬프트 (`vlm_prompts.py`) — VLM 출력 문자열 = VLA instruction이므로 학습 라벨과 exact-match가 핵심
- **CLASSIFY**: JSON {source_object, dest_object, mode ∈ relative_placement | single_pickup}.
- **INSTRUCT** (single_vla): 이미지 → 영어 한 문장 instruction, 완료 시 "done".
- **NAVIGATE_LEGACY**: FORWARD/BACKWARD/TURN_* / STOP. 현재 미사용.
- **VIVA S1 Navigate / S3 Carry** (방향 commander):
  - 입력: target(또는 source·dest), robot_status 텍스트(관절·그리퍼·depth 경고), prev_command, 이미지.
  - 출력: 장면 1~2문장 묘사 + **마지막 줄에 명령 1개 verbatim**.
  - S1 명령: `navigate forward|backward|strafe left|strafe right|turn left|turn right with arm tucked` + `TARGET_FOUND`
  - S3 명령: `carry forward|backward|left|right|turn left|turn right holding the object` + `TARGET_FOUND`
  - 안내 사항:
    - safety layer 안내(forward만 차단됨)
    - self-occlusion 안내(depth 경고가 자기 팔·그리퍼·든 물체일 수 있음)
    - TARGET_FOUND는 보수적으로(가깝고·하단에·중앙에 있을 때만)
  - 파싱: exact match → substring 최장일치 → 실패 시 이전 instruction 유지.
- **VIVA S2 / S4** (obstacle monitor; depth 경고가 떴을 때만 호출):
  - 출력: `CONTINUE` 또는 `OBSTACLE` 한 단어.
  - 규칙(순서대로): ① 자기 팔·그리퍼 → CONTINUE ② 목표가 일부라도 보임 → CONTINUE ③ 벽·가구·엉뚱한 물체가 중앙 → OBSTACLE ④ 애매 → CONTINUE.
  - 무응답이면 CONTINUE.
- **S2/S4 instruction은 코드가 고정**:
  - S2 = `"approach and lift the {canonical}"` (`canonicalize_approach_target`가 "the blue medicine bottle" → "medicine bottle")
  - S4 = `"place the {source} next to the {dest}"`
  - ⚠ S4 문자열은 VLA 학습 라벨에 **존재하지 않는다**(place 데이터 0).

### 14.5 비동기 VLM / 동기 VLA
- `query_async(rgb)`: daemon thread에서 `query_instruction()`을 호출한다. 결과는 lock 아래 `_latest_instruction`에 저장하고, 메인 루프는 매 스텝 최신값만 읽는다.
  - `_pending` 플래그로 동시에 1건만 허용한다.
  - `_generation` 카운터로 trial 리셋 전 stale 응답을 버린다(3곳에서 확인).
  - "done"은 덮어쓰지 않는다.
- 호출 시점:
  - `total_steps % vlm_interval == 0`
  - 또는 depth가 처음 safety_dist 안으로 들어온 edge에서 즉시
  - S2/S4는 `query_obstacle_check_async`(depth warning이 있고 obstacle_cleared가 아닐 때만)
- VLM HTTP: `POST /v1/chat/completions`, timeout 8s, max_tokens 150 (classify 100), temperature 0.0.
- **VLA 클라이언트 버퍼 n_use**: chunk 50을 받아 NAVIGATE/CARRY는 **10개**, APPROACH/PLACE는 **50개** 실행 후 재요청한다. 스킬 전환 시 리셋.
- VLA 서버 `/act`:
  - 요청: base·wrist JPEG base64 + state 9D + instruction
  - Pi0.5: `PI05Policy.from_pretrained` + `make_pre_post_processors` (rename → 정규화 → 토큰화 / 역정규화)
  - 출력 (T, 32) → **앞 9D만 사용**
  - config.json `type`으로 pi05/pi0_fast를 자동 감지한다. pi0_fast 레거시 경로에만 attention_mask `.bool()` / `validate_action_token_prefix=False`.
- 실측 타이밍 [매뉴얼③]:
  - classify ~250ms, instruct ~210ms (평균 ~191ms, 비동기), VLA 27~58ms (동기), **전체 ~6.4Hz** (sim 25Hz 정책 스텝보다 wall-clock이 느림)
  - VLM은 수십 스텝에 한 번 방향을 바꾸고, 지시어는 1~2 스텝 늦게 갱신된다.
- GPU (A100 40GB):
  - vLLM `--dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.75 --trust-remote-code` (0.5면 KV cache OOM)
  - VLM ~29.8GB + VLA ~8GB ≈ 37.9GB (같은 매뉴얼 다른 절에는 19.8 + 7.7 = 27.5GB로 적혀 있음 → §19)
- run_full_task 기본 인자 [검증]:
  - vlm_server localhost:8000, vla_server localhost:8002, vlm_model Qwen/Qwen3-VL-8B-Instruct
  - vlm 1280×800, vla 640×400, jpeg_quality 80
  - safety_dist 0.3, enable_safety True, **vlm_interval 30**, max_total_steps 6000
  - memory_update_interval 0, memory_max_entries 12, memory_log "" (비활성)
  - mode viva
  - navigate/carry timeout 20,000,000, approach_lift/place timeout 10000, s2/s4_max_attempts 3, **stop_at_carry True**
  - arm_limit_json calibration/arm_limits_measured.json, scene_idx 0(!), scene_scale 1.0, difficulty easy
  - frame_save_interval 5, action_log/frame_save_dir 옵션
- 실행 명령 [매뉴얼③§5]:
  ```bash
  # 서버
  bash launch_servers.sh all --checkpoint vllm/outputs/train/pi05_viva_v5_20260421_071948/checkpoints/250000/pretrained_model
  # 클라이언트 (GUI, --headless 금지)
  conda activate env_isaaclab && cd ~/IsaacLab/scripts/lekiwi_nav_env
  export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LEKIWI_USD_PATH=~/lekiwi/lekiwi_robot.usd
  ssh -f -N -L 8000:localhost:8000 -L 8002:localhost:8002 A100
  python vllm/run_full_task.py --mode viva --difficulty easy \
    --user_command "find the blue medicine bottle and place it next to the red cup" \
    --object_usd ~/isaac-objects/mujoco_scanned_objects/models/5_HTP/model_clean.usd \
    --dest_object_usd ~/isaac-objects/mujoco_scanned_objects/models/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd \
    --scene_idx 1302 --scene_scale 0.6 --num_trials 10 --vlm_interval 100
  ```
  - 콘솔 출력: `Trial N → SUCCESS/TIMEOUT` + `Eval Summary`(funnel: S1/S2/S3 conditional·absolute, Full task, avg steps/time).

---

## 15. 비교군

### 15.1 only_vla — `vllm/run_only_vla.py` (619줄)
- end-to-end Pi0.5(064000) 하나에 원문 instruction `"find the medicine bottle and place it next to the red cup"`만 준다("blue" 없음 — 학습 문자열과 exact-match).
- 기본값: vla_server :8002, n_use 50, max_total_steps 6000, vla 640×400, safety_dist 0.3, difficulty easy, episode_length_s 600, object_scale 0.7 / dest 0.56.
- 서버: `launch_servers.sh vla --checkpoint backup/h100_endtoend/064000/pretrained_model`, 터널은 8002만.
- 실행:
  ```bash
  python vllm/run_only_vla.py --difficulty easy --instruction "find the medicine bottle and place it next to the red cup" \
    --object_usd ... --dest_object_usd ... --scene_idx 1302 --scene_scale 0.6 --num_trials 10
  ```

### 15.2 VLM + RL expert — `vllm/eval_vlm_rl.py` (1340줄)
- VLM(:8000)은 스킬 전환과 방향 지시만 맡고, 4개 스킬의 저수준 제어는 로컬 RL expert(BC+ResiP)가 한다. VLA는 쓰지 않는다.
  - S1 navigate: 26D, VLM 방향 → direction_cmd, arm force_tucked
  - S2: 30D
  - S3: 39D
  - S4: 55D (place_inference_steps 4)
- VIVAOrchestrator를 `stop_at_carry` 미지정(=False)으로 생성한다 → **S4까지 수행**한다.
- 기본값:
  - vlm_interval 30, camera 1280×800, safety_dist **0.0**
  - max_total_steps 500000, **attempt_timeout_min 15.0 (wall-clock 분)**
  - `--num_trials`는 "참고용; 연속 실행"
  - env의 lift-success/topple terminate는 monkey-patch로 꺼져 있다.
- 실행:
  ```bash
  python vllm/eval_vlm_rl.py --difficulty easy \
    --nav_dp_checkpoint checkpoints/dp_bc_nav_skill2_v4/dp_bc_epoch300.pt --nav_resip_checkpoint checkpoints/resip_nav_tucked_v4/resip_nav_best.pt \
    --dp_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt --resip_checkpoint "backup/appoachandlift/resip64%.pt" \
    --carry_dp_checkpoint checkpoints/dp_bc_carry_v4/dp_bc_epoch300.pt --carry_resip_checkpoint checkpoints/resip_carry_v6/resip_carry_iter240.pt \
    --place_dp_checkpoint checkpoints/dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt --place_resip_checkpoint checkpoints/resip_s3_v25/resip_iter80.pt \
    --object_usd ... --dest_object_usd ... --scene_idx 1302 --scene_scale 0.6
  ```
  - 이 PC에서 VLM 서버 없이는 돌릴 수 없다(:8000 필요).

---

## 16. 평가 채점 방식 (★ 결과 비교·후속 실험 설계 전에 반드시 확인)

코드에 구현된 "성공" 정의가 세 방법마다 다르다 [검증]:

| 방법 | 자동 채점 | 성공 정의 (코드 기준) |
|---|---|---|
| **VIVA** (`run_full_task --mode viva`) | 있음 (GT funnel) | **Full = S1 ∧ S2 ∧ S3**. S1 = NAVIGATE→S2 전환 발생, S2 = lift를 200 step 유지(또는 CARRY 진입), S3 = carry 중 drop(objZ<0.04)·stuck 없음 + 종료 시점에 여전히 파지(grip<0.65 ∧ contact ∧ objZ>0.04). **`stop_at_carry=True`라 S4(place)는 실행도, 채점도 하지 않는다.** env 자동 task_success는 `grasp_success_height=100`으로 꺼져 있다. |
| **Only-VLA** (`run_only_vla`) | 있음 | env `task_success` = Skill2Env의 **lift 성공**(grasp + 0.05m 상승). 이것이 뜨면 trial을 종료하고 SUCCESS로 센다 → **사실상 "약병을 집어 들었는가"**. |
| **VLM+RL** (`eval_vlm_rl`) | **없음** (로그만) | orchestrator `is_done` = S4 `check_place_complete`(그리퍼 열림 + 비접촉 10스텝) 시 `[DONE] Task complete` 로그. GT 배치 거리 채점 없음, wall-clock 15분 attempt timeout, 연속 실행. |

- 따라서 포스터의 세 수치(38/28/18, 62/48/44, 2/6/0)가 **같은 성공 기준으로 측정됐는지 레포만으로는 확인할 수 없다**. 면접 페이지에는 "채점기는 스킬별 전문가 정책 성공 기준(예: 5cm 이상 들어 올림)을 확인한다"고만 적혀 있다.
- 결과 로그(trial별 jsonl/log)는 레포에 남아 있지 않다. `vllm/eval_viva_actions.tsv`(untracked, 421행)는 VIVA action 로그 1건이다(trial·step·skill·instruction·VLA 9D·실제 base 속도).
- 후속 실험에서 비교하려면, 세 러너에 **공통 GT 채점기**(S1~S4 단계 귀속 포함)를 먼저 통일하는 것을 권한다. VIVA-Mem 명세의 "passive GT 계측, 단계 귀속"도 같은 요구다.

---

## 17. 자산 인벤토리 (이 PC, 2026-12-10 확인)

| 자산 | 경로 | 크기 | 상태 |
|---|---|---|---|
| 로봇 USD | `~/lekiwi/lekiwi_robot.usd` | 7.3M | ✅ (`~/Downloads/` 사본 없음) |
| 로봇 메시 트리 | `~/lekiwi/` | 4.7G | ✅ |
| 원본 URDF | `~/lekiwi_isaacsim/urdf` | – | ✅ |
| 물체 USD | `~/isaac-objects/mujoco_scanned_objects/models/{5_HTP, ACE_Coffee_Mug_Kristen_16_oz_cup}/model_clean.usd` | (카탈로그 3.8G) | ✅ |
| ProcTHOR scene | `~/molmospaces` | 24M | ✅ |
| 캘리브레이션 | `calibration/arm_limits_measured.json`, `calibration/tucked_pose.json` | ~1.1M | ✅ git |
| BC/RL 배포 ckpt 8개 | §8 표 | 각 ~21MB(BC) | ✅ 로드 확인 |
| checkpoints/ 전체 | `checkpoints/` | 137M | ✅ |
| VLA viva ckpt | `vllm/outputs/train/pi05_viva_v5_20260421_071948/checkpoints/250000` | 23G | ✅ 813 tensors |
| VLA only_vla ckpt | `backup/h100_endtoend/064000` | 23G | ✅ 813 tensors |
| viva_v5 dataset | `~/lerobot_data/lekiwi_viva_v5` | 1.4G | ✅ |
| only_vla dataset | `~/lerobot_data/combined_aug4x_middle` | 519M | ✅ |
| approach 100 dataset | `~/lerobot_data/approach_new_100_local` | 499M | ✅ |
| viva 원본 hdf5 | `backup/vla_finetune_source/viva_merged_with_carry.hdf5` | 73G | ✅ |
| 패치된 lerobot | `backup/lerobot_lerobotpi0v2_modified/` | 9.4M | ✅ |
| BC 데모 | `demos/navigate_skill2_120ep_26d.hdf5`(4.3M), `demos_skill2/combined_skill2_20260227_091123.hdf5`(11M), `demos/carry_120ep_39d.hdf5`(5.6M), `demos/combined_skill3_55d_final.hdf5`(44M), `demos/combined_skill3_20260408_101525.hdf5` | demos 29G 전체 | ✅ |
| **pi05_base** | `~/h100_deploy/base_model` | ~14G | ❌ (파인튜닝 시 재다운로드) |
| **vllm / lerobotpi0v2 env** | – | – | ❌ (서버 전용) |
| S4 v19t ckpt | `checkpoints/resip_s3_v19t/resip_iter50.pt` | – | ❌ (이력용, 배포 불필요) |
| 매뉴얼① 보조 스크립트 | base_cam.py, wrist_cam.py, 캘리브 스니펫, xml→usd, 스폰 스크립트 | – | ❌ Notion에만 있음 (결과물은 있음) |

- `backup/` 대용량은 전부 gitignore다. git에는 `backup/h100_endtoend/scripts/`(preflight.sh, README.md, setup_env.sh, train_h100.sh)와 `calibration/*.json`만 추적된다.

## 18. 환경변수 · 레포 파일 맵

### 18.1 환경변수 (하드코딩 경로를 전부 env-var로 바꿈, 기본값은 $HOME 기준)
| 변수 | 기본값 | 쓰이는 곳 |
|---|---|---|
| `LEKIWI_USD_PATH` | `~/Downloads/lekiwi_robot.usd` → **이 PC는 `~/lekiwi/lekiwi_robot.usd`로 지정 필수** | lekiwi_robot_cfg.py |
| `ISAAC_OBJECTS_DIR` | `~/isaac-objects` | lekiwi_skill3_env.py(dest), run_teleop.sh |
| `LEROBOT_DATASET_ROOT` | `~/lerobot_data/lekiwi_viva_v4` | vllm/diagnose_vla.py |
| `ISAAC_PATH` / `ENV_ISAACLAB_DIR` | `~/isaacsim` / `~/miniconda3/envs/env_isaaclab` | run_train_nav.sh, run_eval_scene.sh |
| `VLLM_ENV_BIN` | `~/miniconda3/envs/vllm/bin` | run_vllm_server.sh |
| `CONDA_DIR` / `LEROBOT_CONDA_DIR` | `~/miniconda3` / `~/yes`(표준 설치면 ~/miniconda3) | launch_servers.sh |
| `PI05_BASE_DIR` / `PI05_BASE` | `~/h100_deploy/base_model` | download_models.sh, setup_viva.sh, train_v5.sh |
| `LEROBOT_BIN` / `PYTHON_BIN` | `~/yes/envs/lerobotpi0v2/bin/*` | train_v5.sh, train_pi05.sh |
| `DATASET_ROOT`, `OUTPUT_DIR`, `LOG_FILE` | `~/lerobot_data/lekiwi_viva_v5` 등 | train_v5.sh |
| `OMNI_KIT_ACCEPT_EULA` | YES (수동) | Isaac Sim |

### 18.2 레포 파일 맵 (주요 파일, 줄 수)
- **로봇/env**:
  - `lekiwi_robot_cfg.py` (수정 금지)
  - `lekiwi_skill2_eval.py` 2061
  - `lekiwi_skill2_env.py` 1856
  - `lekiwi_skill3_env.py` 657
  - `skill3_bc_obs.py` 517
  - `calibration_common.py` 312 (수정 금지)
  - `calibrate_arm_limits.py`, `calibrate_real_robot.py` (수정 금지)
- **학습**:
  - `diffusion_policy.py` 720 (DP + ResidualPolicy)
  - `train_diffusion_bc.py` 548
  - `train_resip.py` 3883
  - `aac_ppo.py` 378
- **수집**:
  - `record_teleop.py` 2004 (default `--skill combined`, choices approach_and_grasp/carry/carry_and_place/combined)
  - `collect_nav_skill2.py`, `collect_carry.py` 362
  - `isaac_teleop.py` (송신기 후신)
- **평가**:
  - `eval_navigate.py` 614
  - `eval_resip.py` 673 (navigate choice 제거됨)
  - `eval_carry.py`
  - `eval_s3.py` 1675
- **VLA/VIVA (`vllm/`)**:
  - `run_full_task.py` 1498, `vlm_orchestrator.py` 943, `vlm_prompts.py`, `vla_inference_server.py` 318
  - `run_only_vla.py` 619, `eval_vlm_rl.py` 1340, `record_teleop_scene.py` 2361, `procthor_scene.py` 612
  - `dataset_tools/{hdf5_to_lerobot, build_v5, remap_v5_tasks, verify_v5}.py`
  - `train_v5.sh`, `diagnose_vla.py`, `test_roundtrip.py`
- **서버/셋업**:
  - `setup.sh`, `launch_servers.sh`
  - `secondserver/{setup_viva.sh, download_models.sh, transfer_files.sh, *.lock.txt}`
  - `export/*.lock.txt`
- **기타**: `build_object_catalog.py` 401, `REPRODUCE.md`, `LOCAL_AGENT_NOTES.md`.
- git 미추적: 빈 파일 `0`(2026-04-15, 의미 없음), `vllm/eval_viva_actions.tsv`.
- **수정 금지 (memory 규칙)**: `lekiwi_robot_cfg.py`, `spawn_manager.py`(현재 삭제됨, git 히스토리에만), `calibration_common.py`, 모든 calibration/comparison 스크립트.
- **규칙**: 코드를 수정하면 반드시 git commit + push.

---

## 19. 확인된 불일치 · 잠재 버그 목록

| # | 내용 | 영향 | 비고 |
|---|---|---|---|
| D1 | 로봇 USD 기본 경로 `~/Downloads/lekiwi_robot.usd`가 이 PC에 없음 | env 생성 실패 | `export LEKIWI_USD_PATH=~/lekiwi/lekiwi_robot.usd` |
| D2 | S2 gripper residual scale: `resip64%.pt` 학습 args와 `eval_resip.py`는 **0.30**, 그런데 `collect_carry.py:96`, `eval_carry.py:86`, `eval_s3.py:134`, `train_resip.py` L1043/L2989(carry·combined 내부 S2), `record_teleop_scene.py:434`, `eval_vlm_rl.py:780`과 매뉴얼§5.2는 **0.25** | S2 expert를 하위 파이프라인에서 학습 때와 다른 scale로 실행 → S2 성공률 저하 가능 | 수정 여부는 사용자 결정 필요 |
| D3 | 매뉴얼§11.3·VIVA§3.3은 stats q01/q99를 min/max ±5%로 넓히는 게 "필수"라는데, 실제 viva_v5 stats는 정확한 p1/p99이고 `train_v5.sh`가 이를 assert함 | 문서대로 넓히면 pre-flight 실패. 배포 ckpt는 넓히지 않은 stats로 학습된 것으로 보임 | 어느 쪽이 맞는지 결정 필요 |
| D4 | 매뉴얼 frame 수 209,036 vs 실제 181,259 | 문서 오류 | |
| D5 | 매뉴얼§11.4 "dataset_tools는 서버 전용, 로컬 없음" vs 현재 git에 있음(`28553b4`) | 문서 stale | |
| D6 | 매뉴얼① 송신기 코드 `SIGNS[4]=1.0` vs 본문 "wrist roll 배율 적용", 로컬 `isaac_teleop.py`는 1.814 | 텔레옵 wrist roll 스케일 | |
| D7 | 매뉴얼§11.2 출력 `outputs/lerobot/…` vs §11.3 스니펫 입력 `outputs/lerobot_v3/…` | 스니펫 그대로 돌리면 경로 불일치 | |
| D8 | 수신기 파일명: 매뉴얼 `joint_state_reader_with_wheel.py`, 이 PC `~/ros2_ws/test.py` | | |
| D9 | VLM 호출 주기가 세 가지: 코드 기본값 30 step, 매뉴얼 viva 실행 명령 `--vlm_interval 100`, 포스터 "50 steps (2s)". 면접 페이지는 "약 2초마다" | **포스터 결과가 어느 값으로 나왔는지 불명** | 재실험 시 고정·기록 필요 |
| D10 | GPU 사용량: 같은 매뉴얼에 29.8+8=37.9GB와 19.8+7.7=27.5GB가 함께 있음 | 서버 사양 산정 | 0.75 util 기준 37.9가 맞을 가능성 높음(미검증) |
| D11 | 성공 정의가 러너마다 다름 (§16) | 결과 비교의 공정성 | ★ |
| D12 | only_vla 데이터셋: train_config repo_id `local/lekiwi_full_teleop_combined` = 로컬 `combined_aug4x_middle`. 매뉴얼은 "단일 full-task instruction"이라 했지만 tasks.parquet에 5개 문자열. "24 anchor"(매뉴얼②) vs "easy/middle/hard 각 12"(매뉴얼③), 디렉터리 이름은 "middle" | baseline 데이터 구성이 불명확 | |
| D13 | `run_full_task.py --memory_log <path>`를 주면 L1291 `orch.memory_entries`에서 AttributeError: orchestrator에서 메모리 코드가 제거됨(2026-04-17 `_MEMORY_ENABLED=False` 주석만 남음) | 잠재 크래시 | 플래그는 [DISABLED] 표기 |
| D14 | `run_full_task`의 `--scene_idx` 기본값 0 (record_teleop_scene은 1302) | 명령에 `--scene_idx 1302`를 빠뜨리면 다른 scene | |
| D15 | **scene_scale 불일치**: VLA 학습 데이터 수집(record_teleop_scene S1~S3 명령)은 `--scene_scale 1.0`, VIVA/only_vla/eval_vlm_rl 평가 명령은 `--scene_scale 0.6` | VLA 학습–평가 간 시각/공간 분포 차이 가능 (only_vla 수집은 0.6) | 미검증 — VIVA–only_vla 비교 해석에 영향 가능 |
| D16 | S4 VLA instruction `"place the {source} next to the {dest}"`는 학습 라벨에 없음 (place 0) | `--no_stop_at_carry`로 VIVA를 돌리면 S4는 미학습 instruction | |
| D17 | `record_teleop_scene.py` docstring이 아직 "convert_hdf5_to_lerobot_v3.py 호환"이라고 함(삭제된 파일) | 문서 stale | |
| D18 | 매뉴얼 명령에 `/home/yubin11`, `/home/jovyan`, `~/Downloads/lekiwi_robot.usd` 절대경로가 남아 있음 | 다른 머신에서 그대로 복사하면 실패 | 코드는 env-var화됨 |
| D19 | 매뉴얼 코드와 로컬 코드의 버전 대응: `lekiwi_skill2_eval.py` nav/carry 구간 = `b26bb9a`, place 구간 = 현재 / `record_teleop.py`·`eval_resip.py` 매뉴얼본 = `a358f12`(로컬은 navigate/legacy 분기 제거) / `train_resip.py` nav·carry ≈ `8263f7e`, S2 V1/V2 ≈ `05ae3ae`/`b0123fd`, v19t ≈ `d608386`, v25 = `1687910`(+로컬 v25b 4줄) / `eval_s3.py` BC 구간 ≈ `2954e9d`, v25 = `083a927`(+v25b) | 정확한 재현 시 해당 커밋 사용 | |

---

## 20. 한계 · 미완료 항목
1. **S4 Place의 VLA 학습 데이터 없음** → VIVA는 사실상 S1~S3까지만 수행·평가된다(`stop_at_carry=True`). 4-skill VIVA를 완성하려면 `record_teleop_scene --skill combined_s2_place`로 수집 → build → 재파인튜닝해야 한다.
2. **Multi-skill 간섭 가설 미검증**: skill별 LoRA/MoE 계획만 있다.
3. **실패 인지·복구 없음**: VLM이 잘못 전환해도 되돌리지 못한다. S2/S4 재진입은 장애물 경로뿐이다.
4. **탐색 메모리 없음**: 같은 영역 반복 탐색. 예전 ExplorationMemory(최근 12개 평면 텍스트 로그)는 비활성/제거.
5. **VLM 단계 판단 정확도 미측정**.
6. **평가 비결정성**: VLM이 wall-clock 비동기(daemon thread)라 같은 시드라도 결과가 달라질 수 있다. eval_vlm_rl은 wall-clock 15분 timeout. paired 비교에 불리하다.
7. **통계 검정력**: 난이도당 n=50.
8. **Sim2Real 미검증**: 카메라 intrinsics는 실물 기준으로 맞췄다. DR 설정은 memory `arch-design-decisions.md`.
9. **인프라**: A100 반납. 이 PC만으로는 VIVA/only_vla/eval_vlm_rl 실행 불가(VLM·VLA 서버 필요). RL expert 단독 eval, 데이터 수집, BC 학습은 가능. 대규모 ResiP 학습은 GPU 서버 권장.
10. Navigate destination-based 재설계 계획(미착수).

---

## 21. 다음 단계: 기존 계획과 코드 현실의 간극

### 21.1 기존 계획 문서: `~/Downloads/VIVA_MEM_SPEC_v3.md` (VIVA-Mem 졸업논문 통합 명세서 v3.1, 2026-09-23, 1892줄)
- **목표**: 학습 없이(α) 계층형 VLM→VLA의 **플래너(VLM)에 접지 메모리 + RAG를 주입**해 멀티룸 long-horizon(찾기→집기→옮기기→놓기) 성공률을 올리고, 동일 시드 paired 통제 실험으로 효과를 인과 분해한다.
- 메모리가 개입하는 지점은 S1(source 탐색)과 S3(dest 탐색)이다. 핵심 논거(H3b)는 "S1 중 우연히 본 dest를 S3에서 바로 찾아가는 것"이 메모리 없이는 원리적으로 불가능하다는 점이다.
- **구성요소**:
  - CoverageMap(방문 셀, 셀 진입 시만 +1), SightingTable
  - 탐지기 YOLOE-11s (open-vocab, ultralytics; BGR 변환)
  - 핀홀 atan 투영 + depth 종류(z vs range) 구분
  - RAG: 하이브리드 = 결정적 집계 + 임베딩(Qwen3-Embedding-0.6B), cross-episode는 동결 bank
- **config**:
  - M0(현 VIVA), M0+R(RULES 문장만), M1~M3(접지 메모리 단계), M4(oracle 상한)
  - M5(frontier 탐색, 옵션), M6(접지+RAG), M7(RAG만)
  - Phase F: Qwen3.5-9B에서 재실행
- **가설**:
  - H1: Hard에서 M3−M0 ≥ +10pp, paired sign-flip p<0.05, **n=150**
  - H2: view-redundancy −30%
  - H3: steps-to-first-sighting −25%
  - H3b: S3 steps-to-dest −50%
  - H4: 향상이 S1/S3 실패 감소에서 나옴
  - H5~H9
- **규칙**:
  - α에서는 어떤 모델도 학습하지 않는다.
  - 모든 신규 동작은 feature flag 뒤에 둔다(`memory.enabled=false`면 프롬프트 diff 0).
  - VIVA 코어에는 훅 5지점만 삽입하고 신규 로직은 `viva_memory/`에 격리한다.
  - GT는 평가 전용(M4만 예외).
  - **평가는 step-동기(blocking)로 고정**(`--sync_eval`).
  - 브랜치 `feat/viva-mem-v3`.
- **β-lite (옵션)**: π0.5 LoRA + 메모리 텍스트 주입 위치 실험. 11/15 go/no-go 게이트.
- 일정 가정: 마감 2026-12-11. 실험 합계 930~980 에피소드(에피소드당 3~6분 → 47~98시간 서버 연속 필요).
- **현재 구현 상태: 착수 전** (`viva_memory/`, `INTEGRATION_MAP.md`, 브랜치 모두 없음; 마지막 커밋 2026-07-01).

### 21.2 명세의 "P0 확인 항목"에 대한 코드 기준 답
| 명세 항목 | 실제 코드/환경 |
|---|---|
| VIVA 에피소드 러너 위치 | `vllm/run_full_task.py` (맞음) |
| π0.5 서빙 방식 | 명세는 openpi `serve_policy`(websocket) 가정 → **실제는 lerobot 0.5.0 PyTorch `PI05Policy` + FastAPI HTTP `POST /act` (:8002)** |
| π0.5 학습 프레임워크 | 명세는 openpi JAX LoRA 가정 → **실제는 lerobot 0.5.0 `lerobot-train`** (LoRA를 하려면 lerobot/peft 쪽으로 재설계 필요) |
| Isaac Sim 버전 | **5.0.0 / Isaac Lab 0.44.9** (클라이언트), 학습 서버 Isaac Lab 2.2.0 |
| depth annotator | **`distance_to_image_plane` (z-depth)** → 거리로 쓰려면 핀홀 보정 필요 |
| VLM 갱신 동기/비동기 | **wall-clock 비동기** (daemon thread, step 배수 시점에 발사하지만 응답 도착은 wall-clock 의존). `--sync_eval`은 아직 없음 |
| 제어 주기 / 스텝 예산 | 정책 25Hz (dt 0.02 × decimation 2). run_full_task max_total_steps 6000, eval_vlm_rl 500000 + 15분 wall-clock timeout |
| 오도메트리 | sim 내부 GT pose만 있고, 별도 `get_odometry()` API는 없음. 메모리용 pose 소스를 정해야 함 (GT 사용 시 "평가 전용" 규칙과 충돌 여부 검토) |
| 프롬프트 위치 | `vllm/vlm_prompts.py` (맞음) |
| 기존 ExplorationMemory | 코드에서 제거됨 (명세는 "flat_log 12개 주입 유지"를 전제) → M0 정의를 현재 코드 기준으로 다시 정해야 함 |
| VLM 서버 | 없음(반납). 명세는 "서버 = vLLM + π0.5 서빙", "24GB 머신 = Isaac Sim + 메모리 시스템"을 가정 |
| S4 | 명세는 찾기→집기→옮기기→**놓기**를 전제하지만 VIVA는 S4를 하지 않음(place VLA 데이터 0, stop_at_carry) |

### 21.3 그 밖의 후보 방향 (포스터·면접·memory에서 나온 것)
- skill별 LoRA adapter / MoE로 multi-skill 간섭 완화 → VIVA ↔ VLM+RL 격차 원인 분리 실험(학습량 vs 간섭).
- S4 place VLA 데이터 수집 + 재파인튜닝으로 4-skill VIVA 완성.
- 공통 GT 채점기 + step-동기 평가 모드 + 단계 귀속 로그 (어떤 방향이든 선행 필요).
- VLM 단계 판단 정확도 측정 (전환 시점의 GT 상태와 비교).
- 실패 인지·재시도 (행동 전후 영상 + 그리퍼 상태 확인).
- Navigate destination-based 재설계.
- Sim2Real (소량 실데모로 VLA 추가 학습, VLM의 실영상 단계 판단 검증).
- 연산 효율: VLM 양자화(FP8 공식 ckpt ~10GB, INT8/INT4)에 따른 지연–정확도 트레이드오프.

---

## 22. 지금 이 PC에서 바로 돌리는 법

```bash
conda activate env_isaaclab
cd ~/IsaacLab/scripts/lekiwi_nav_env
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 LEKIWI_USD_PATH=~/lekiwi/lekiwi_robot.usd
OBJ=~/isaac-objects/mujoco_scanned_objects/models

# (가능) RL expert 단독 eval — 서버 불필요
python eval_navigate.py --skill navigate --dp_checkpoint checkpoints/dp_bc_nav_skill2_v4/dp_bc_epoch300.pt \
  --resip_checkpoint checkpoints/resip_nav_tucked_v4/resip_nav_best.pt --num_envs 1 --num_episodes 6 --inference_steps 8
python eval_resip.py --skill approach_and_grasp --dp_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt \
  --resip_checkpoint "backup/appoachandlift/resip64%.pt" --num_episodes 5 --object_usd $OBJ/5_HTP/model_clean.usd
python eval_carry.py --carry_bc_checkpoint checkpoints/dp_bc_carry_v4/dp_bc_epoch300.pt \
  --carry_resip_checkpoint checkpoints/resip_carry_v6/resip_carry_iter240.pt \
  --s2_bc_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt --s2_resip_checkpoint "backup/appoachandlift/resip64%.pt" \
  --object_usd $OBJ/5_HTP/model_clean.usd --num_episodes 6
python eval_s3.py --s3_bc_checkpoint checkpoints/dp_bc_skill3_55d_fixed_1e-4/dp_bc_epoch500.pt \
  --s3_resip_checkpoint checkpoints/resip_s3_v25/resip_iter80.pt \
  --s2_bc_checkpoint checkpoints/dp_bc_small/dp_bc_epoch150.pt --s2_resip_checkpoint "backup/appoachandlift/resip64%.pt" \
  --object_usd $OBJ/5_HTP/model_clean.usd --object_scale_phys 0.7 \
  --dest_object_usd $OBJ/ACE_Coffee_Mug_Kristen_16_oz_cup/model_clean.usd --dest_object_scale 0.56 \
  --inference_steps 4 --num_envs 1 --num_episodes 20

# (불가 → GPU 서버 필요) VIVA / only_vla / eval_vlm_rl
#   서버: bash secondserver/setup_viva.sh → 패치 lerobot overlay → VLA ckpt rsync → launch_servers.sh all --checkpoint <ckpt>/pretrained_model
#   클라: ssh 터널 8000/8002 후 §14.5 / §15 명령
```
- 새 머신 전체 재현 절차: `REPRODUCE.md` + 매뉴얼② §12 + 매뉴얼③ §3.5.

---

## 23. 참고 문서 위치
- **레포**: `REPRODUCE.md`(재현 단일 진입점), `LOCAL_AGENT_NOTES.md`(Skill-3 workaround 금지 규칙), 이 문서 `CURRENT_STATE.md`.
- **Notion 매뉴얼** (부모 페이지 "현장실습/주차별/매뉴얼" `319072c6fe228075afaccafda9970d19`):
  - ① 환경 구축·원격조종·물체 스폰: `319072c6fe22818dab85c46292835f32`
  - ② Skill wise expert bases data generation: `383072c6fe2280689f7edab449094a6d` (코드 포함 ~3M chars)
  - ③ VIVA : VLM instructed VLA Architecture: `383072c6fe228105878aef39f429eac7`
  - 주차별 기록 1~22주차: `2e7072c6fe22801a9391ecc25483cea5`
  - 결과 해석·Q&A: 「한양대 면접」 `409072c6fe228080b463ec4cdea5e317`
- **포스터 PDF**: `~/Documents/이력서/Long-Horizon Task 수행을 위한 VLM-Instructed VLA Architecture(VIVA) 및 Skill-wise Expert 기반 데이터 생성 파이프라인.pdf`
- **다음 단계 명세**: `~/Downloads/VIVA_MEM_SPEC_v3.md`
- **Claude Code memory** (이전 작업 이력, 이 PC 전용): `~/.claude/projects/-home-yubin11-IsaacLab-scripts-lekiwi-nav-env/memory/` — `deployment-cleanup.md`, `server-handoff.md`, `manual-code-discrepancies.md`, `skill3_resip.md`, `resip_versions.md`, `viva_pipeline_status.md`, `demo_augmentation.md`, `arch-design-decisions.md` 등.
